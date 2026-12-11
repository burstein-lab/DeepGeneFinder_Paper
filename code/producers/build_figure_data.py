#!/usr/bin/env python
"""Build out/figure_data.json, the per-organism cache of the genus-disjoint panel, from the prediction caches.

Reads out/preds_cache/<method>/<organism>.tsv, the RefSeq GFFs ($DGF_EVAL_DIR) and the Swiss-Prot verified starts
($DGF_SPGFF); out = $DGF_OUTDIR (defaults under data/heldout_g100/). Output: {method: {organism: {"refseq_f1",
"refseq": [tp, fp, fn], "sp": [detected, exact, n_verified] or None}}}; RefSeq F1 is exact-match.
"""
from __future__ import annotations

def _require_inputs(paths, what, envvar):
    """Exit on an empty glob instead of writing a zero-genome result."""
    if not paths:
        raise SystemExit(f"no {what} found - set {envvar} to a directory that has them")
    return paths


import glob
import json
import os
import sys

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
sys.path.insert(0, _HD)
sys.path.insert(0, os.path.dirname(_HD))  # code/ (paths)
import paths  # noqa: E402
from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from gene_finder.evaluation.metrics import prf  # noqa: E402

OUT = os.environ.get("DGF_OUTDIR", paths.G100_OUT)
CACHE = os.path.join(OUT, "preds_cache")
GEN = os.environ.get("DGF_EVAL_DIR", os.path.join(paths.G100, "genomes"))
SPGFF = os.environ.get("DGF_SPGFF", os.path.join(paths.G100, "sp_gff"))
MIN_VERIFIED = 20

DISPLAY = {"Prodigal_single": "Prodigal single", "Prodigal_meta": "Prodigal meta",
           "GeneMarkS2": "GeneMarkS2", "MetaGeneMark2": "MetaGeneMark2", "Glimmer3": "Glimmer3",
           "FragGeneScan": "FragGeneScan", "DGF_cl1": "DGF cl1", "Balrog": "Balrog", "GeneLM": "GeneLM"}


def load_preds(path):
    out = set()
    for line in open(path):
        a, b, st, _sc = line.rstrip("\n").split("\t")
        out.add((int(a), int(b), int(st)))
    return out


def sp_metrics(pset, verified):
    pred_stops = {(b if st == 1 else a, st) for (a, b, st) in pset}
    detected = sum(1 for (a, b, st) in verified if (b if st == 1 else a, st) in pred_stops)
    exact = sum(1 for g in verified if g in pset)
    return [detected, exact, len(verified)]


def main():
    # SwissProt verified sets per organism (>= MIN_VERIFIED)
    sp = {}
    for g in glob.glob(f"{SPGFF}/*.gff"):
        v = load_ground_truth_gff(g)
        if len(v) >= MIN_VERIFIED:
            sp[os.path.basename(g)[:-4]] = v
    _require_inputs(glob.glob(f"{GEN}/*.gff"), "ground-truth .gff", "DGF_EVAL_DIR")
    refseq = {os.path.basename(f)[:-4]: load_ground_truth_gff(f) for f in glob.glob(f"{GEN}/*.gff")}

    per = {}
    # every subdirectory of preds_cache/ becomes a method key
    for mdir in sorted(glob.glob(f"{CACHE}/*/")):
        cache_name = os.path.basename(mdir.rstrip("/"))
        method = DISPLAY.get(cache_name, cache_name)
        rows = {}
        for tsv in glob.glob(f"{mdir}/*.tsv"):
            org = os.path.basename(tsv)[:-4]
            if org not in refseq:
                continue
            pset = load_preds(tsv)
            gt = refseq[org]
            tp = len(pset & gt)
            rec = {"refseq_f1": round(prf(pset, gt)[2], 4),
                   "refseq": [tp, len(pset) - tp, len(gt) - tp]}  # [tp, fp, fn] for micro bootstrap
            rec["sp"] = sp_metrics(pset, sp[org]) if org in sp else None
            rows[org] = rec
        per[method] = rows
        print(f"  {method:16s}: {len(rows)} organisms")
    json.dump(per, open(os.path.join(OUT, "figure_data.json"), "w"), indent=2)
    print(f"wrote figure_data.json ({len(per)} methods x ~{len(refseq)} organisms; {len(sp)} SwissProt)")


if __name__ == "__main__":
    main()
