"""Measure every DGF variant on the genus-disjoint 100-genome panel, baseline vs GBM re-ranker.

Protocol of benchmark-genome (best start per stop, WIS, length thresholds; every record scored): exact-match micro /
macro F1 against RefSeq and verified-start F1, both arms from each checkpoint's tuned sidecars. Contigs shorter than
the sidecar's auto_gbm_min_len keep the base score and thresholds. DGF_BACKEND=cpp (default; engines, fp16) or python
(bf16). Rows are merged into OUTJSON (RR_FRESH=1 starts empty; RR_VARIANTS=a,b restricts the run); GBM prediction
caches go to out/preds_cache/DGF_<stem>_gbm/.

    python code/heldout_g100/measure_reranker_all.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/ (dgf_models, dgf_cpp)
import dgf_cpp  # noqa: E402  (MIN_CONTIG: the contig rule shared by both backends)
import dgf_models as M  # noqa: E402

REPO = M.REPO
sys.path.insert(0, REPO)
from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from gene_finder.evaluation import genome_eval as G  # noqa: E402
import gene_finder.inference.checkpoint_loader as CKL  # noqa: E402
import gene_finder.evaluation.metrics as METRICS  # noqa: E402
import gene_finder.evaluation.protocol as PROTO  # noqa: E402
import gene_finder.inference.thresholds_sidecar as THR  # noqa: E402
from gene_finder.inference import reranker as RR  # noqa: E402

PAPER_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# a panel dir may hold only the GFFs; the FASTAs then come from RR_GENOMES
DATA = os.environ.get("DGF_DATA_G100", os.path.join(PAPER_ROOT, "data", "heldout_g100"))
PANEL = os.environ.get("RR_PANEL", os.path.join(DATA, "panel100"))
GENOMES = os.environ.get("RR_GENOMES", os.path.join(DATA, "genomes"))
SPGFF = os.environ.get("RR_SPGFF", os.path.join(DATA, "sp_gff"))
PREDS = os.path.join(os.environ.get("RR_OUTDIR", os.path.join(DATA, "out")), "preds_cache")
OUTJSON = os.environ.get("RR_OUTJSON", os.path.join(DATA, "out", "reranker_all_g100.json"))
BUD = G.DEFAULT_WIS_OVERLAP_BUDGET
MIN_VERIFIED = 20
LE = G.LEN_EDGES
VARIANTS = M.STEMS                     # the released model set


def prf(pred, gt):
    tp = len(pred & gt); p = tp / len(pred) if pred else 0.0; r = tp / len(gt) if gt else 0.0
    return p, r, (2 * p * r / (p + r) if (p + r) else 0.0)


def bins_to_thr(bins):
    return {i: float(t) for i, (_u, t) in enumerate(bins)}


def verified_metrics(pset, verified):
    stops = {(b if st == 1 else a, st) for (a, b, st) in pset}
    det = ex = 0
    for (a, b, st) in verified:
        if (b if st == 1 else a, st) in stops:
            det += 1
        if (a, b, st) in pset:
            ex += 1
    return det, ex, len(verified)


def predict_genome(pipe, rk, seq, thr, use_gbm, dev, thr_base=None, gbm_min_len=0):
    """Python path; the GBM arm re-ranks only contigs >= gbm_min_len, shorter ones keep the score and ``thr_base``."""
    if use_gbm and len(seq) < gbm_min_len:
        use_gbm, thr = False, thr_base
    rows = PROTO.score_contig(pipe, seq)
    if not rows:
        return set()
    if use_gbm:
        coords = np.array([(r["start"], r["stop"], r["strand"]) for r in rows], np.int64)
        cl1 = np.array([r["score"] for r in rows], np.float32)
        g = rk.rescore(coords, cl1, seq, dev)
        for r, s in zip(rows, g):
            r["score"] = float(s)
    for r in rows:
        r["contig"] = 0  # one contig per call; WIS de-overlaps within it
    keep = PROTO.wis_keep(rows, BUD)
    return {(r["start"], r["stop"], r["strand"]) for r, k in zip(rows, keep)
            if k and r["score"] >= thr[METRICS.len_bin(r["length"])]}


def genome_preds_python(tag, panel):
    """Yield (gi, {"no": set, "gb": set}) per genome through the PyTorch pipeline (bf16)."""
    import torch
    from gene_finder.preprocess.fasta import read_fasta

    dev = torch.device("cuda")
    ck = M.ckpt(tag)
    thr_side = G.thresholds_sidecar_path(ck)
    model = CKL.load_model(ck, dev)
    pipe = G.build_pipeline(model, dev, precision="bf16")
    rk = RR.Reranker.load(RR.reranker_sidecar_path(ck))
    thr_no = bins_to_thr(THR.load_length_threshold_bins(thr_side, gbm=False))
    thr_gb = bins_to_thr(THR.load_length_threshold_bins(thr_side, gbm=True))
    gml = M.gbm_min_len(tag, "python")
    for gi, (name, fa, gff) in enumerate(panel):
        gp = {"no": set(), "gb": set()}
        for seq in read_fasta(fa).values():
            if len(seq) < dgf_cpp.MIN_CONTIG:  # same rule as the engine path
                continue
            gp["no"] |= predict_genome(pipe, rk, seq, thr_no, False, dev)
            gp["gb"] |= predict_genome(pipe, rk, seq, thr_gb, True, dev, thr_base=thr_no, gbm_min_len=gml)
        yield gi, gp
    del model, pipe
    torch.cuda.empty_cache()


def genome_preds_cpp(tag, panel):
    """Yield (gi, {"no": set, "gb": set}) per genome through the deployed engine (code/dgf_cpp.py)."""
    import dgf_cpp

    for gi, arms in dgf_cpp.run_both(tag, [fa for _n, fa, _g in panel]):
        yield gi, {k: {(a, b, st) for (a, b, st, _sc) in v} for k, v in arms.items()}


def main():
    panel = [(os.path.basename(g)[:-4], g[:-4] + ".fasta" if os.path.exists(g[:-4] + ".fasta")
              else os.path.join(GENOMES, os.path.basename(g)[:-4] + ".fasta"), g)
             for g in sorted(glob.glob(f"{PANEL}/*.gff"))]
    # an empty panel would silently overwrite a good results JSON
    if not panel:
        raise SystemExit(f"No .gff found under {PANEL}. Set DGF_DATA_G100 or RR_PANEL.")
    missing = [f for _n, f, _g in panel if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"{len(missing)} panel genomes have no FASTA (panel dir or RR_GENOMES), e.g. {missing[0]}")
    print(f"panel: {len(panel)} genomes from {PANEL}", flush=True)
    print(M.describe(), flush=True)
    sp = {os.path.basename(g)[:-4]: set(load_ground_truth_gff(g)) for g in glob.glob(f"{SPGFF}/*.gff")}
    sp = {k: v for k, v in sp.items() if len(v) >= MIN_VERIFIED}
    only = [M.stem(v) for v in os.environ.get("RR_VARIANTS", "").split(",") if v]
    fresh = os.environ.get("RR_FRESH") == "1"
    results = json.load(open(OUTJSON)) if os.path.exists(OUTJSON) and not fresh else {}
    todo = [t for t in VARIANTS if not only or t in only]
    absent = [t for t in todo if not (os.path.exists(G.thresholds_sidecar_path(M.ckpt(t)))
                                      and os.path.exists(RR.reranker_sidecar_path(M.ckpt(t))))]
    if absent and os.environ.get("DGF_ALLOW_MISSING") != "1":
        raise SystemExit(f"sidecars missing for {absent} (set DGF_ALLOW_MISSING=1 to skip them)")
    if os.environ.get("RR_DRY_RUN") == "1":  # resolve models / engines / outputs and exit
        print(f"would score {todo} -> {OUTJSON} (merge={not fresh}), caches under {PREDS}")
        if M.BACKEND == "cpp":
            import dgf_cpp
            for t in todo:
                print(f"  {t}: {dgf_cpp.check_engine(t)['engine']}")
        return
    gt_by = {name: set(load_ground_truth_gff(gff)) for name, _fa, gff in panel}
    for tag in todo:
        if tag in absent:
            print(f"[{tag}] SKIP (sidecars missing)", flush=True)
            continue
        acc = {"no": {"pred": set(), "gt": set(), "perg": [], "ver": []},
               "gb": {"pred": set(), "gt": set(), "perg": [], "ver": []}}
        cache_dir = os.path.join(PREDS, tag.replace("lean_", "DGF_") + "_gbm")
        os.makedirs(cache_dir, exist_ok=True)
        gen = genome_preds_cpp if M.BACKEND == "cpp" else genome_preds_python
        prov = {"backend": M.BACKEND, "model_set": M.MODEL_SET, "stem": tag}
        if M.BACKEND == "cpp":
            import dgf_cpp
            prov.update(engine=dgf_cpp.check_engine(tag)["engine"], precision="fp16",
                        gbm_rule=f">= {M.gbm_min_len(tag, 'cpp')} bp")
        else:
            prov.update(precision="bf16", gbm_rule=f">= {M.gbm_min_len(tag, 'python')} bp")
        for gi, gp in gen(tag, panel):
            name = panel[gi][0]
            gt = gt_by[name]
            with open(os.path.join(cache_dir, name + ".tsv"), "w") as w:
                for (a, b, st) in sorted(gp["gb"]):
                    w.write(f"{a}\t{b}\t{st}\t\n")
            for key in ("no", "gb"):
                acc[key]["pred"] |= {(gi, *p) for p in gp[key]}
                acc[key]["gt"] |= {(gi, *c) for c in gt}
                acc[key]["perg"].append(prf(gp[key], gt)[2])
                if name in sp:
                    acc[key]["ver"].append(verified_metrics(gp[key], sp[name]))
        out = {}
        for key in ("no", "gb"):
            A = acc[key]
            micro = prf(A["pred"], A["gt"]); macro = float(np.mean(A["perg"]))
            bins = {}
            for bi in range(len(LE) - 1):
                lo, hi = LE[bi], LE[bi + 1]
                pb = {p for p in A["pred"] if lo <= (p[2] - p[1]) < hi}
                gb = {g for g in A["gt"] if lo <= (g[2] - g[1]) < hi}
                bins[f"{lo}-{hi}" if hi < 10**9 else f">={lo}"] = round(prf(pb, gb)[2], 4)
            D = sum(d for d, e, n in A["ver"]); E = sum(e for d, e, n in A["ver"]); N = sum(n for d, e, n in A["ver"])
            mp = E / D if D else 0; mr = E / N if N else 0
            out[key] = {"micro": round(micro[2], 4), "macro": round(macro, 4), "bins": bins,
                        "verified_F1": round(2 * mp * mr / (mp + mr) if (mp + mr) else 0, 4)}
        out["provenance"] = prov
        results[tag] = out
        print(f"\n=== {tag} ===", flush=True)
        print(f"  no-GBM: micro {out['no']['micro']} macro {out['no']['macro']} ver {out['no']['verified_F1']} bins {out['no']['bins']}", flush=True)
        print(f"  +GBM  : micro {out['gb']['micro']} macro {out['gb']['macro']} ver {out['gb']['verified_F1']} bins {out['gb']['bins']}", flush=True)
        os.makedirs(os.path.dirname(OUTJSON), exist_ok=True)
        json.dump(results, open(OUTJSON, "w"), indent=2)   # after every variant: a crash keeps the finished rows
    os.makedirs(os.path.dirname(OUTJSON), exist_ok=True)
    json.dump(results, open(OUTJSON, "w"), indent=2)
    print(f"\nsaved -> {OUTJSON}")


if __name__ == "__main__":
    main()
