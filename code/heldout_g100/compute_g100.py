#!/usr/bin/env python
"""Start-site metrics of every caller on the Swiss-Prot panel of the 100-genome held-out set, plus the adjudication.

Panel: code-11 genomes with >= 20 verified starts; metrics as in run_heldout_all.py. Adjudication: same-stop,
different-start disagreements between DGF and each rival, scored against the verified start. Env: DGF_EVAL_DIR,
DGF_SPGFF (verified-start GFFs), DGF_PRODUCERS, DGF_OUTDIR (reads preds_cache/ and genelm_cache/, writes
sp_panel_g100.json and adjudication_g100.json).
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
sys.path.insert(0, os.environ["DGF_PRODUCERS"])

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from run_heldout_all import add_verified, verified_metrics  # noqa: E402

GEN = os.environ["DGF_EVAL_DIR"]
SPGFF = os.environ["DGF_SPGFF"]
OUT = os.environ["DGF_OUTDIR"]
PREDS = os.path.join(OUT, "preds_cache")
GENELM = os.path.join(OUT, "genelm_cache")
MIN_VERIFIED = 20

# preds_cache dir name per display method (+ GeneLM from its own cache)
CACHE_KEY = {"DGF cl1": "DGF_cl1", "GeneMarkS2": "GeneMarkS2", "Prodigal single": "Prodigal_single",
             "Prodigal meta": "Prodigal_meta", "MetaGeneMark2": "MetaGeneMark2",
             "FragGeneScan": "FragGeneScan", "Glimmer3": "Glimmer3", "Balrog": "Balrog"}
RIVALS = ["GeneMarkS2", "Prodigal single", "Prodigal meta", "MetaGeneMark2", "GeneLM",
          "FragGeneScan", "Glimmer3", "Balrog"]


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


def stopkey(t):
    a, b, st = t
    return (b if st == 1 else a, st)


def adjudicate(dgf, rival, verified):
    """Same-stop, different-start disagreements on the verified genes: (n, DGF right, rival right)."""
    dgf_by = {stopkey(p): p for p in dgf}
    riv_by = {stopkey(p): p for p in rival}
    disagr = dr = rr = 0
    for v in verified:
        sk = stopkey(v)
        pd, pr = dgf_by.get(sk), riv_by.get(sk)
        if pd is not None and pr is not None and pd != pr:
            disagr += 1
            dr += (pd == v)
            rr += (pr == v)
    return disagr, dr, rr


def binom_p(k, n):
    if n == 0:
        return 1.0
    try:
        from scipy import stats
        return float(stats.binomtest(k, n, 0.5).pvalue)
    except Exception:
        return None


def main():
    # panel genomes: >= MIN_VERIFIED verified starts AND code-11 RefSeq annotation
    panel = {}
    excluded = []
    for g in sorted(glob.glob(f"{SPGFF}/*.gff")):
        name = os.path.basename(g)[:-4]
        v = load_ground_truth_gff(g)
        if len(v) < MIN_VERIFIED:
            continue
        rg = os.path.join(GEN, name + ".gff")
        if os.path.exists(rg) and dominant_table(rg) != "11":
            excluded.append(name)
            continue
        panel[name] = {(s, e, st) for (s, e, st) in v}
    print(f"panel: {len(panel)} code-11 genomes >= {MIN_VERIFIED} verified "
          f"({sum(len(v) for v in panel.values()):,} starts); excluded non-code-11: {len(excluded)}", flush=True)

    # start metrics per caller (as in run_heldout_all)
    sp = {}
    for method in ["DGF cl1"] + RIVALS:
        per = []
        for name, verified in panel.items():
            pset = caller_preds(method, name)
            if not pset:
                continue
            per.append((name, *verified_metrics(pset, verified)))
        if per:
            add_verified(sp, method, per)

    # adjudication: DGF vs each rival
    dgf_all = {n: caller_preds("DGF cl1", n) for n in panel}
    adj = {}
    for rv in RIVALS:
        disagr = dr = rr = 0
        for name, verified in panel.items():
            a, b, c = adjudicate(dgf_all[name], caller_preds(rv, name), verified)
            disagr += a; dr += b; rr += c
        if disagr:
            adj[rv] = {"disagr": disagr, "dgf_pct": round(100 * dr / disagr, 1),
                       "rival_pct": round(100 * rr / disagr, 1),
                       "ratio": round(dr / rr, 2) if rr else None,
                       "p": binom_p(dr, dr + rr)}

    json.dump({"panel_genomes": sorted(panel), "n_genomes": len(panel), "excluded_non_c11": excluded,
               "start_metrics": sp}, open(os.path.join(OUT, "sp_panel_g100.json"), "w"), indent=2)
    json.dump(adj, open(os.path.join(OUT, "adjudication_g100.json"), "w"), indent=2)

    print("\n=== Start-site F1 (panel) ===")
    for m in ["DGF cl1"] + RIVALS:
        if m in sp:
            v = sp[m]
            print(f"  {m:16s} P {v['start_acc_micro']} R {v['exact_recall_micro']} "
                  f"F1 {v['start_F1_micro']} macro {v['start_F1_macro']} (n={v['n_genomes']})")
    print("\n=== Adjudication vs DeepGeneFinder ===")
    print(f"  {'rival':16s} {'disagr':>7s} {'DGF%':>6s} {'rival%':>7s} {'ratio':>6s} {'p':>10s}")
    for rv in RIVALS:
        if rv in adj:
            a = adj[rv]
            print(f"  {rv:16s} {a['disagr']:>7d} {a['dgf_pct']:>6} {a['rival_pct']:>7} "
                  f"{str(a['ratio'])+'x':>6} {a['p']:>10.2e}")
    print(f"\nsaved -> {OUT}/sp_panel_g100.json + adjudication_g100.json")


if __name__ == "__main__":
    main()
