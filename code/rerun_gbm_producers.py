#!/usr/bin/env python
"""Re-report the paper's own DGF rows with and without the coding-potential GBM re-ranker.

Scores each model once and writes both arms: "no" (must reproduce the committed value) and "gb" (re-ranker on).
Thresholds come from the shipped <ckpt>.thresholds.json (--thresholds sidecar, default) or are re-tuned on
sorted(TUNE_DIR)[:32] (--thresholds producer, Python only). Models from code/dgf_models.py; DGF_BACKEND=cpp (default)
uses the deployed C++/TensorRT engines, DGF_BACKEND=python PyTorch bf16; both re-rank contigs >= auto_gbm_min_len.

    python code/rerun_gbm_producers.py --stage ecocyc     # data/species_out/ecocyc.json
    python code/rerun_gbm_producers.py --stage roc        # data/heldout_g100/out/roc.json RefSeq block
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # code/ (dgf_models, dgf_cpp)
import dgf_cpp  # noqa: E402  (MIN_CONTIG: the contig rule shared by both backends)
import dgf_models as M  # noqa: E402

CODE_REPO = M.REPO
PAPER_ROOT = M.PAPER_ROOT
DATA_EXT = os.path.join(PAPER_ROOT, "data", "external")
sys.path.insert(0, CODE_REPO)

import torch  # noqa: E402

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from gene_finder.evaluation import genome_eval as G  # noqa: E402
import gene_finder.inference.checkpoint_loader as CKL  # noqa: E402
import gene_finder.evaluation.metrics as METRICS  # noqa: E402
import gene_finder.evaluation.protocol as PROTO  # noqa: E402
import gene_finder.inference.thresholds_sidecar as THR  # noqa: E402
from gene_finder.evaluation.metrics import prf  # noqa: E402
from gene_finder.inference import reranker as RR  # noqa: E402
from gene_finder.preprocess.fasta import read_fasta  # noqa: E402

# code/producers (stage_roc imports make_roc.roc from it), added AFTER gene_finder is imported
sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "producers"))

BUD = G.DEFAULT_WIS_OVERLAP_BUDGET
TUNE_DIR = os.environ.get("DGF_TUNE_DIR", os.path.join(os.environ.get("DGF_WORK", os.path.join(CODE_REPO, "work")), "ncbi_train_v3"))
HG_OUT = os.path.join(PAPER_ROOT, "data", "heldout_g100", "out")
OUT = os.environ.get("DGF_OUTDIR", os.path.join(PAPER_ROOT, "data", "species_out"))
ALL_MODELS = dict(M.MODELS)  # role name -> stem of the active set (code/dgf_models.py)


def _available(stage):
    """The models to score: cl1 (required), plus the speed presets that are present (ecocyc stage only)."""
    keys = ["cl1"] if stage == "roc" else list(ALL_MODELS)
    ok, missing = {}, []
    for k in keys:
        stem = ALL_MODELS[k]
        pt, rr = M.ckpt(stem), M.reranker(stem)  # the released model dir
        (ok.__setitem__(k, stem) if (os.path.exists(pt) and os.path.exists(rr)) else missing.append(k))
    if "cl1" in missing:
        raise SystemExit(f"the default model's checkpoint or .reranker.bin is absent ({M.describe()})")
    if missing:
        print(f"  [note] speed presets not found: {', '.join(missing)} ({M.describe()}).\n"
              f"  [note] scoring the default model only; the presets' committed rows are kept unchanged. To rerun\n"
              f"  [note] them too, put the lean_cl1_edge_fast_* files of the models archive (DATA.md) in $DGF_MODELS.",
              flush=True)
    return ok


MODELS = {}  # set in main() from _available(stage)
ARMS = ("no", "gb")
THRESHOLD_MODE = "sidecar"  # set from --thresholds


def ckpt_for(name):
    return M.ckpt(MODELS[name])


def backup(path):
    """Preserve the pre-GBM artifact once (never overwrite an existing .nogbm_bak)."""
    bak = path + ".nogbm_bak"
    if os.path.exists(path) and not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  backed up {os.path.basename(path)} -> {os.path.basename(bak)}", flush=True)


def rescored(rk, rows, seq, dev):
    coords = np.array([(r["start"], r["stop"], r["strand"]) for r in rows], np.int64)
    cl1 = np.array([r["score"] for r in rows], np.float32)
    return rk.rescore(coords, cl1, seq, dev)


GBM_MIN_LEN = 0  # set per model from <ckpt>.thresholds.json gbm_tuning.auto_gbm_min_len (load_model)


def _both_arms(pipe, rk, seq, dev):
    """Score a contig once; return (rows, {'no': raw scores, 'gb': rescored scores}, gated).

    gated: the contig is below GBM_MIN_LEN, so its 'gb' arm keeps the raw scores and the base thresholds (as dgf_infer).
    """
    rows = PROTO.score_contig(pipe, seq)
    if not rows:
        return None, None, False
    raw = [float(r["score"]) for r in rows]
    if len(seq) < GBM_MIN_LEN:
        return rows, {"no": raw, "gb": list(raw)}, True
    return rows, {"no": raw, "gb": [float(s) for s in rescored(rk, rows, seq, dev)]}, False


def sidecar_thresholds(ckpt):
    """Deployed thresholds: both bin sets straight from <ckpt>.thresholds.json (no scoring needed)."""
    side = G.thresholds_sidecar_path(ckpt)
    return {arm: {i: float(t) for i, (_u, t) in
                  enumerate(THR.load_length_threshold_bins(side, gbm=(arm == "gb")))}
            for arm in ARMS}


def tune_thresholds(pipe, rk, dev, n_tune=32):
    """Per-arm length-conditional thresholds on the producers' own slice: sorted(TUNE_DIR)[:n_tune]."""
    files = list(enumerate(sorted(glob.glob(f"{TUNE_DIR}/*.fasta"))[:n_tune]))
    sv = {a: [] for a in ARMS}
    gt = set()
    for gi, fa in files:
        gff = fa.replace(".fasta", ".gff")
        if not os.path.exists(gff):
            continue
        gt |= {(gi, *c) for c in load_ground_truth_gff(gff)}
        for ci, seq in enumerate(read_fasta(fa).values()):
            if len(seq) < G.MIN_CONTIG:
                continue
            rows, sc, _gated = _both_arms(pipe, rk, seq, dev)
            if rows is None:
                continue
            for r in rows:
                r["contig"] = ci
            for arm in ARMS:
                for r, s in zip(rows, sc[arm]):
                    r["score"] = s
                keep = PROTO.wis_keep(rows, BUD)
                sv[arm] += [(gi, r["start"], r["stop"], r["strand"], r["length"], r["score"])
                            for r, k in zip(rows, keep) if k]
    print(f"  thresholds tuned on {len(files)} genomes "
          f"({len(sv['no']):,} / {len(sv['gb']):,} survivors no/gb)", flush=True)
    return {a: G.tune_length_cond(sv[a], gt) for a in ARMS}


def predict_panel(pipe, rk, dev, panel, thr, collect_ap=False):
    """Per-arm list of (gt_set, preds[(s,e,strand,score)]) - score_method's input shape.

    With ``collect_ap`` also returns (score, is_true_positive) over every per-stop survivor (pre-WIS, pre-threshold)
    and the total ground-truth count: the ROC population.
    """
    per = {a: [] for a in ARMS}
    apd = {a: [] for a in ARMS}
    total_gt = 0
    for name, fa, gff in panel:
        gt = set(load_ground_truth_gff(gff))
        total_gt += len(gt)
        acc = {a: [] for a in ARMS}
        for ci, seq in enumerate(read_fasta(fa).values()):
            if len(seq) < dgf_cpp.MIN_CONTIG:  # same rule as the engine path
                continue
            rows, sc, gated = _both_arms(pipe, rk, seq, dev)
            if rows is None:
                continue
            for r in rows:
                r["contig"] = ci
            for arm in ARMS:
                for r, s in zip(rows, sc[arm]):
                    r["score"] = s
                if collect_ap:
                    apd[arm] += [(r["score"], (r["start"], r["stop"], r["strand"]) in gt) for r in rows]
                keep = PROTO.wis_keep(rows, BUD)
                t = thr["no" if gated else arm]
                acc[arm] += [(r["start"], r["stop"], r["strand"], r["score"])
                             for r, k in zip(rows, keep)
                             if k and r["score"] >= t[METRICS.len_bin(r["length"])]]
        for arm in ARMS:
            per[arm].append((gt, acc[arm]))
    return (per, apd, total_gt) if collect_ap else per


def load_model(name, dev):
    global GBM_MIN_LEN
    ck = ckpt_for(name)
    GBM_MIN_LEN = M.gbm_min_len(MODELS[name], "python")  # a sidecar without a gbm_tuning record: 0 = every contig
    model = CKL.load_model(ck, dev)
    pipe = G.build_pipeline(model, dev, precision="bf16")
    rk = RR.Reranker.load(RR.reranker_sidecar_path(ck))
    return model, pipe, rk, ck


def thresholds_for(name, pipe, rk, dev, ck):
    """Dispatch on the --thresholds mode set in main()."""
    if THRESHOLD_MODE == "sidecar":
        thr = sidecar_thresholds(ck)
        print(f"  thresholds: shipped sidecar ({os.path.basename(G.thresholds_sidecar_path(ck))})",
              flush=True)
        return thr
    return tune_thresholds(pipe, rk, dev)


def predict_panel_cpp(name, panel, collect_ap=False):
    """predict_panel through the deployed engine (code/dgf_cpp.py), same return shapes."""
    import dgf_cpp

    fastas = [fa for _n, fa, _g in panel]
    gts = [set(load_ground_truth_gff(gff)) for _n, _fa, gff in panel]
    per = {a: [] for a in ARMS}
    for i, arms in dgf_cpp.run_both(name, fastas):
        for arm in ARMS:
            per[arm].append((gts[i], arms[arm]))
    if not collect_ap:
        return per
    apd = {a: [] for a in ARMS}
    for arm in ARMS:
        for i, rows in dgf_cpp.run(name, fastas, arm, all_orfs=True):
            apd[arm] += [(sc, (s, e, st) in gts[i]) for (s, e, st, sc) in rows]
    return per, apd, sum(len(g) for g in gts)


def panel_arms(name, panel, dev, collect_ap=False):
    """Score ``panel`` with variant ``name`` on the active backend. Returns (predict_panel result, provenance)."""
    prov = {"stem": MODELS[name], "model_set": M.MODEL_SET, "backend": M.BACKEND}
    if M.BACKEND == "cpp":
        import dgf_cpp

        if THRESHOLD_MODE != "sidecar":
            raise SystemExit("--thresholds producer needs DGF_BACKEND=python (the engine uses its sidecar bins)")
        rec = dgf_cpp.check_engine(name)
        prov.update(precision="fp16", engine=rec["engine"], thresholds="engine sidecar",
                    gbm_rule=f">= {M.gbm_min_len(MODELS[name], 'cpp')} bp")
        return predict_panel_cpp(name, panel, collect_ap), prov
    model, pipe, rk, ck = load_model(name, dev)
    thr = thresholds_for(name, pipe, rk, dev, ck)
    prov.update(precision="bf16", thresholds=THRESHOLD_MODE, gbm_rule=f">= {GBM_MIN_LEN} bp")
    got = predict_panel(pipe, rk, dev, panel, thr, collect_ap=collect_ap)
    del model, pipe
    torch.cuda.empty_cache()
    return got, prov


# ------------------------------------------------------------------ stages
def stage_ecocyc(dev):
    """data/species_out/ecocyc.json DGF rows (1 genome, cl1..c004w16)."""
    import tempfile

    gff = os.path.join(DATA_EXT, "eval_swissprot", "ecoli_k12_mg1655.gff")
    # GCF_000005845.2 from the data archive; override with DGF_ECOLI_FASTA
    fasta = os.environ.get("DGF_ECOLI_FASTA", os.path.join(DATA_EXT, "eval_swissprot", "ecoli_k12_mg1655.fasta"))
    gt = set(load_ground_truth_gff(gff))
    print(f"E. coli K-12: {len(gt)} annotated CDS", flush=True)
    path = os.path.join(OUT, "ecocyc.json")
    backup(path)
    res = json.load(open(path))
    both = {}
    with tempfile.TemporaryDirectory() as td:
        shutil.copy(fasta, os.path.join(td, "ecoli.fasta"))
        shutil.copy(gff, os.path.join(td, "ecoli.gff"))
        panel = [("ecoli", os.path.join(td, "ecoli.fasta"), os.path.join(td, "ecoli.gff"))]
        for name in MODELS:
            per, prov = panel_arms(name, panel, dev)
            both[name] = {}
            for arm in ARMS:
                gtset, preds = per[arm][0]
                p, r, f1 = prf({(s, e, st) for (s, e, st, _) in preds}, gtset)
                both[name][arm] = {"P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4)}
            both[name]["provenance"] = prov
            res[f"DGF {name}"] = both[name]["gb"]
            print(f"  DGF {name}: no F1 {both[name]['no']['F1']}  ->  gb F1 {both[name]['gb']['F1']}",
                  flush=True)
    json.dump(res, open(path, "w"), indent=2)
    bpath = os.path.join(OUT, "ecocyc_botharms.json")
    prev = json.load(open(bpath)) if os.path.exists(bpath) else {}
    json.dump({**prev, **both}, open(bpath, "w"), indent=2)  # models not scored this run keep their entries
    print(f"saved -> {path} (gb arm) + ecocyc_botharms.json", flush=True)


def stage_roc(dev):
    """data/heldout_g100/out/roc.json RefSeq block (others kept): make_roc.roc() over every per-stop survivor."""
    from make_roc import roc  # the paper's own curve + AUC definition

    eval_dir = os.environ.get("DGF_EVAL_DIR",
                              os.path.join(PAPER_ROOT, "data", "heldout_g100", "panel100"))
    # panel100 holds the ground-truth GFFs only; a genome's FASTA is next to its GFF or in heldout_g100/genomes
    gen_dir = os.path.join(PAPER_ROOT, "data", "heldout_g100", "genomes")
    panel = [(os.path.basename(g)[:-4], g[:-4] + ".fasta" if os.path.exists(g[:-4] + ".fasta")
              else os.path.join(gen_dir, os.path.basename(g)[:-4] + ".fasta"), g)
             for g in sorted(glob.glob(f"{eval_dir}/*.gff"))]
    print(f"ROC basis: {eval_dir} ({len(panel)} genomes)", flush=True)
    (_per, apd, total_gt), prov = panel_arms("cl1", panel, dev, collect_ap=True)
    both = {}
    for arm in ARMS:
        r = roc(apd[arm], total_gt)
        r["provenance"] = prov
        both[arm] = r
        print(f"  [{arm}] AUC {r['auc']}  n_pos {r['n_pos']:,}  n_neg {r['n_neg']:,}", flush=True)
    path = os.path.join(HG_OUT, "roc.json")
    backup(path)
    doc = json.load(open(path)) if os.path.exists(path) else {}
    doc["RefSeq"] = both["gb"]
    json.dump(doc, open(path, "w"), indent=2)
    json.dump(both, open(os.path.join(HG_OUT, "roc_refseq_botharms.json"), "w"), indent=2)
    print(f"saved -> {path} (RefSeq = gb arm) + roc_refseq_botharms.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["ecocyc", "roc"])
    ap.add_argument("--thresholds", default="sidecar", choices=["sidecar", "producer"],
                    help="sidecar = shipped deployed bins (default); producer = re-tune on TUNE_DIR[:32]")
    ap.add_argument("--dry-run", action="store_true", help="resolve models / engines and exit (no scoring)")
    a = ap.parse_args()
    global THRESHOLD_MODE, MODELS
    THRESHOLD_MODE = a.thresholds
    MODELS = _available(a.stage)
    print(f"threshold source: {THRESHOLD_MODE}", flush=True)
    print(M.describe(), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT, exist_ok=True)
    if a.dry_run:
        print("models:", {k: ckpt_for(k) for k in MODELS})
        if M.BACKEND == "cpp":
            import dgf_cpp

            for k in MODELS:
                print(f"  {k}: {dgf_cpp.check_engine(k)['engine']}")
        return
    {"ecocyc": stage_ecocyc, "roc": stage_roc}[a.stage](dev)


if __name__ == "__main__":
    main()
