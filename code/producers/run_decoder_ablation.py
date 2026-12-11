#!/usr/bin/env python
"""Decoder ablation on the development genomes: decoding steps added one at a time to the released model's scores.

Steps: 1. best start per stop + one threshold; 2. + cross-strand WIS (shipped budget) + one threshold;
3. + length-dependent thresholds (= benchmark-genome without --rerank); control: step 3 with per-strand WIS.
Exact match vs RefSeq (micro) on the 98 genomes of $DGF_EVAL_DIR, thresholds tuned on the last 32 of $DGF_TUNE_DIR,
rescoring off. Needs an otherwise idle GPU.

    python code/producers/run_decoder_ablation.py      ->  data/species_out/decoder_ablation_dev.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import sys

import numpy as np

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
PAPER_ROOT = os.path.abspath(os.path.join(_HD, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(_HD))  # code/ (dgf_models)
import dgf_models as M  # noqa: E402

from gene_finder.evaluation import genome_eval as G  # noqa: E402
from gene_finder.evaluation.metrics import len_bin  # noqa: E402
from gene_finder.evaluation.protocol import (build_pipeline, genome_files, iter_annotated_genomes,  # noqa: E402
                                             iter_scored_contigs, wis_survivors)
from gene_finder.inference.checkpoint_loader import load_model  # noqa: E402
from gene_finder.inference.post_processing.wis import DEFAULT_WIS_OVERLAP_BUDGET, apply_wis  # noqa: E402
from gene_finder.utils import default_paths  # noqa: E402
from gene_finder.utils.runtime import torch_device  # noqa: E402

OUT = os.path.join(PAPER_ROOT, "data", "species_out", "decoder_ablation_dev.json")
N_EVAL, N_TUNE = 98, 32
GRID = np.linspace(0.05, 0.98, 40)  # tune_length_cond's grid
log = logging.getLogger("decoder_ablation")


def wis_per_strand(rows, budget):
    """wis_survivors with each strand scheduled on its own (cross_strand=False), else identical."""
    keep = apply_wis(np.array([r["start"] for r in rows], np.int64), np.array([r["stop"] for r in rows], np.int64),
                     np.array([r["score"] for r in rows], np.float64), np.zeros(len(rows), np.int64),
                     np.array([r["strand"] for r in rows], np.int64), overlap_budget=budget,
                     weight_fn="score_x_length", cross_strand=False)
    return [r for r, k in zip(rows, keep) if k]


def collect(pipeline, files, budget):
    """Score every contig; return ({argmax, wis, wis_ps}: arrays (g, len, score, tp), n_gt, tuning survivors, gt)."""
    cols = {"argmax": [], "wis": [], "wis_ps": []}
    n_gt, tune_sv, tune_gt = 0, {"wis": [], "wis_ps": []}, set()
    for gi, fa, gt_rec in iter_annotated_genomes(files, log=log):
        gt = {(rid, *c) for rid, g in gt_rec.items() for c in g}
        n_gt += len(gt)
        tune_gt |= {((gi, g[0]), *g[1:]) for g in gt}
        for ci, rid, _seq, rows in iter_scored_contigs(pipeline, fa):
            surv = {"wis": wis_survivors(rows, ci, budget), "wis_ps": wis_per_strand(rows, budget)}
            for kind, rr in (("argmax", rows), ("wis", surv["wis"]), ("wis_ps", surv["wis_ps"])):
                cols[kind] += [(gi, r["length"], r["score"], (rid, r["start"], r["stop"], r["strand"]) in gt)
                               for r in rr]
            for kind, rr in surv.items():
                tune_sv[kind] += [((gi, rid), r["start"], r["stop"], r["strand"], r["length"], r["score"]) for r in rr]
        print(f"  {os.path.basename(fa)}: {len(gt):,} genes", flush=True)
    arr = {k: np.array(v, dtype=[("g", "i4"), ("len", "i8"), ("score", "f8"), ("tp", "?")]) for k, v in cols.items()}
    return arr, n_gt, tune_sv, tune_gt


def prf(called, n_gt):
    tp, n = int(called["tp"].sum()), len(called)
    p, r = (tp / n if n else 0.0), (tp / n_gt if n_gt else 0.0)
    return {"tp": tp, "n_pred": n, "n_gt": n_gt, "P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0}


def best_scalar(rows, n_gt):
    """The one threshold of GRID maximizing pooled F1 (first maximum, as tune_length_cond)."""
    best_t, best_f = 0.5, -1.0
    for t in GRID:
        f = prf(rows[rows["score"] >= t], n_gt)["F1"]
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def per_genome(called, n_gt_by_genome):
    return {int(g): [int(called["tp"][called["g"] == g].sum()), int((called["g"] == g).sum()), int(n)]
            for g, n in n_gt_by_genome.items()}


def main():
    logging.basicConfig(level=logging.WARNING)
    ckpt = M.ckpt("cl1")
    dev = torch_device("cuda")
    model = load_model(ckpt, device=dev)
    pipeline = build_pipeline(model, dev, precision="fp16")
    budget = DEFAULT_WIS_OVERLAP_BUDGET
    eval_list = genome_files(default_paths.EVAL_DIR)[:N_EVAL]
    tune_list = genome_files(default_paths.TUNE_DIR)[-N_TUNE:]
    if len(eval_list) != N_EVAL or len(tune_list) != N_TUNE:
        raise SystemExit(f"{len(eval_list)} eval / {len(tune_list)} tune genomes, expected {N_EVAL} / {N_TUNE}")

    print(f"tuning genomes ({N_TUNE})", flush=True)
    tune, tune_ngt, tune_sv, tune_gt = collect(pipeline, list(enumerate(tune_list, start=10_000)), budget)
    print(f"development genomes ({N_EVAL})", flush=True)
    ev, ev_ngt, _, ev_gt = collect(pipeline, list(enumerate(eval_list)), budget)
    ngt_by_g = {}
    for key in ev_gt:
        ngt_by_g[key[0][0]] = ngt_by_g.get(key[0][0], 0) + 1

    t1 = best_scalar(tune["argmax"], tune_ngt)
    t2 = best_scalar(tune["wis"], tune_ngt)
    def by_bins(kind):  # length-bin thresholds tuned on the tuning genomes' survivors of `kind`, applied to ev[kind]
        bins = G.tune_length_cond(tune_sv[kind], tune_gt)  # identical to benchmark-genome's tuning
        rows = ev[kind]
        thr = np.array([bins[len_bin(int(x))] for x in rows["len"]])
        return rows[rows["score"] >= thr], {"thresholds_by_bin": {str(k): float(v) for k, v in bins.items()}}

    steps = [("best start per stop", ev["argmax"][ev["argmax"]["score"] >= t1], {"threshold": t1}),
             ("+ overlap resolution", ev["wis"][ev["wis"]["score"] >= t2], {"threshold": t2}),
             ("+ length-dependent thresholds", *by_bins("wis")),
             ("step 3, each strand scheduled separately", *by_bins("wis_ps"))]
    res = []
    for name, called, extra in steps:
        m = prf(called, ev_ngt)
        res.append({"step": name, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()}, **extra,
                    "per_genome_tp_npred_ngt": per_genome(called, ngt_by_g)})
        print(f"{name:32s} P {m['P']:.4f} R {m['R']:.4f} F1 {m['F1']:.4f}  ({m['n_pred']:,} calls / {m['n_gt']:,})")

    sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    json.dump({"what": "decoder ablation, development genomes (not the test panel); exact match vs RefSeq, micro",
               "model": os.path.relpath(ckpt, REPO), "model_sha256": sha, "precision": "fp16", "rescoring": False,
               "wis_overlap_budget": budget, "wis": "cross-strand, score x length",
               "eval": {"dir": "$DGF_EVAL_DIR", "n": N_EVAL, "genomes": [os.path.basename(f) for f in eval_list]},
               "tune": {"dir": "$DGF_TUNE_DIR (last 32)", "n": N_TUNE,
                        "genomes": [os.path.basename(f) for f in tune_list]},
               "grid": [float(x) for x in GRID], "steps": res,
               "producer": "code/producers/run_decoder_ablation.py",
               "date": datetime.date.today().isoformat()}, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
