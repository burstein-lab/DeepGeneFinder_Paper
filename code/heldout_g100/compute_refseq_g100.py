#!/usr/bin/env python
"""RefSeq exact-match table for the 100-genome genus-disjoint panel (all 9 callers), from the cached predictions.

Same panel as compute_g100.py (>= 20 verified starts and a table-11 RefSeq annotation); the ground truth is every
RefSeq CDS, exact (start, stop, strand) match. Env: DGF_EVAL_DIR (RefSeq GFFs), DGF_SPGFF (verified-start GFFs),
DGF_OUTDIR (reads preds_cache/ and genelm_cache/, writes refseq_g100.json).
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402

GEN = os.environ["DGF_EVAL_DIR"]
SPGFF = os.environ["DGF_SPGFF"]
OUT = os.environ["DGF_OUTDIR"]
PREDS = os.path.join(OUT, "preds_cache")
GENELM = os.path.join(OUT, "genelm_cache")
MIN_VERIFIED = 20

CACHE_KEY = {"DGF cl1": "DGF_cl1", "GeneMarkS2": "GeneMarkS2", "Prodigal single": "Prodigal_single",
             "Prodigal meta": "Prodigal_meta", "MetaGeneMark2": "MetaGeneMark2",
             "FragGeneScan": "FragGeneScan", "Glimmer3": "Glimmer3", "Balrog": "Balrog"}
METHODS = ["DGF cl1", "GeneMarkS2", "Prodigal single", "Prodigal meta", "MetaGeneMark2",
           "GeneLM", "FragGeneScan", "Glimmer3", "Balrog"]


def dominant_table(gff):
    c = {}
    for ln in open(gff):
        if "\tCDS\t" in ln:
            m = re.search(r"transl_table=(\d+)", ln)
            t = m.group(1) if m else "11"
            c[t] = c.get(t, 0) + 1
    return max(c, key=c.get) if c else "11"


def load_preds(path):
    out = set()
    if not os.path.exists(path):
        return out
    for ln in open(path):
        a, b, st, _ = ln.rstrip("\n").split("\t")
        out.add((int(a), int(b), int(st)))
    return out


def caller_preds(method, name):
    if method == "GeneLM":
        return load_preds(os.path.join(GENELM, name + ".tsv"))
    return load_preds(os.path.join(PREDS, CACHE_KEY[method], name + ".tsv"))


def prf(pred, gt):
    tp = len(pred & gt)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt) if gt else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def main():
    # same panel as compute_g100.py
    panel = {}
    for g in sorted(glob.glob(f"{SPGFF}/*.gff")):
        name = os.path.basename(g)[:-4]
        if len(load_ground_truth_gff(g)) < MIN_VERIFIED:
            continue
        rg = os.path.join(GEN, name + ".gff")
        if not os.path.exists(rg) or dominant_table(rg) != "11":
            continue
        panel[name] = {(s, e, st) for (s, e, st) in load_ground_truth_gff(rg)}  # RefSeq all-CDS
    print(f"panel: {len(panel)} code-11 genomes ({sum(len(v) for v in panel.values()):,} RefSeq CDS)", flush=True)

    res = {}
    for method in METHODS:
        tp = fp = fn = 0
        per = []
        cov = 0
        for name, gt in panel.items():
            pset = caller_preds(method, name)
            if not pset:
                continue  # no cached calls for this genome
            cov += 1
            inter = len(pset & gt)
            tp += inter
            fp += len(pset) - inter
            fn += len(gt) - inter
            per.append(prf(pset, gt))
        if not per:
            continue
        micro_p = tp / (tp + fp) if (tp + fp) else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) else 0.0
        micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
        macro_f = sum(f for _, _, f in per) / len(per)
        macro_p = sum(p for p, _, _ in per) / len(per)
        macro_r = sum(r for _, r, _ in per) / len(per)
        res[method] = {"micro_P": round(micro_p, 4), "micro_R": round(micro_r, 4), "micro_F1": round(micro_f, 4),
                       "macro_P": round(macro_p, 4), "macro_R": round(macro_r, 4), "macro_F1": round(macro_f, 4),
                       "n_genomes": cov}

    json.dump({"n_genomes": len(panel), "panel_genomes": sorted(panel), "refseq_metrics": res},
              open(os.path.join(OUT, "refseq_g100.json"), "w"), indent=2)

    print("\n=== RefSeq exact-match F1 (100-genome genus-disjoint panel) ===")
    print(f"  {'method':16s} {'micF1':>7s} {'micP':>7s} {'micR':>7s} {'macF1':>7s} {'n':>4s}")
    for m in METHODS:
        if m in res:
            v = res[m]
            print(f"  {m:16s} {v['micro_F1']:>7} {v['micro_P']:>7} {v['micro_R']:>7} {v['macro_F1']:>7} {v['n_genomes']:>4}")
    print(f"\nsaved -> {OUT}/refseq_g100.json")


if __name__ == "__main__":
    main()
