#!/usr/bin/env python
"""Bootstrap standard deviation of the micro (pooled) F1, P and R per caller on the genus-100 panel.

Resamples genomes with replacement, for RefSeq exact match and for SwissProt and PE=1 verified starts
(P = exact/detected, R = exact/verified). Reads figure_data.json, pe_stratification_g100*.json and
sp_panel_g100.json from $DGF_OUTDIR; writes micro_sd_g100.json there.
"""
from __future__ import annotations

import json
import os

import numpy as np

OUT = os.environ["DGF_OUTDIR"]
N_BOOT = 10_000
SEED = 0
CALLERS = ["DGF cl1", "GeneMarkS2", "Prodigal single", "Prodigal meta", "MetaGeneMark2", "GeneLM",
           "FragGeneScan", "Glimmer3", "Balrog"]
# the released model and its six speed variants, re-ranker on (boot_sd reseeds per call, so order is irrelevant)
VARIANTS = ["DGF_cl1_edge_gbm"] + [f"DGF_cl1_edge_fast_{v}_gbm" for v in
                                  ("c048", "c032", "c008w24", "c016w24", "c008w12", "c004w16")]


def boot_sd(counts, kind, prf=False):
    """Point micro F1 and its bootstrap s.d. (+ P and R s.d. if prf) from (G, 3) per-genome counts.

    refseq rows are [tp, fp, fn]; verified / pe1 rows are [detected, exact, n].
    """
    c = np.asarray(counts, float)
    if len(c) == 0:
        return (None,) * (4 if prf else 2)

    def f1(rows, parts=False):
        s = rows.sum(0)
        if kind == "refseq":
            tp, fp, fn = s
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
        else:  # detected, exact, n
            det, exa, n = s
            p = exa / det if det else 0.0
            r = exa / n if n else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return (f, p, r) if parts else f

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(c), size=(N_BOOT, len(c)))
    samples = np.array([f1(c[i], parts=True) for i in idx])
    if not prf:
        return float(f1(c)), float(samples[:, 0].std(ddof=1))
    sd = samples.std(0, ddof=1)
    return float(f1(c)), float(sd[0]), float(sd[1]), float(sd[2])


def rec(f1, sd, psd, rsd):
    return {"micro_F1": round(f1, 4), "sd": round(sd, 4), "P_sd": round(psd, 4), "R_sd": round(rsd, 4)}


def main():
    fd = json.load(open(os.path.join(OUT, "figure_data.json")))
    pe = json.load(open(os.path.join(OUT, "pe_stratification_g100.json")))["results"]
    panel = json.load(open(os.path.join(OUT, "sp_panel_g100.json")))["panel_genomes"]

    res = {"refseq": {}, "verified": {}, "pe1": {}}
    for m in CALLERS:
        fm = fd.get(m, {})
        rs = [fm[g]["refseq"] for g in panel if g in fm and "refseq" in fm[g]]
        sp = [fm[g]["sp"] for g in panel if g in fm and fm[g].get("sp")]
        b = boot_sd(rs, "refseq", prf=True)
        if b[0] is not None:
            res["refseq"][m] = rec(*b)
        b = boot_sd(sp, "verified", prf=True)
        if b[0] is not None:
            res["verified"][m] = rec(*b)
        if m in pe:
            b = boot_sd(list(pe[m]["PE=1"]["per_genome"].values()), "pe1", prf=True)
            if b[0] is not None:
                res["pe1"][m] = rec(*b)

    # speed variants' PE=1 rows ("DGF <v>"), stored under their figure_data keys
    pev = json.load(open(os.path.join(OUT, "pe_stratification_g100_allvariants.json")))["results"]
    for m in VARIANTS:
        fm = fd.get(m, {})
        for auth, key in (("refseq", "refseq"), ("verified", "sp")):
            rows = [fm[g][key] for g in panel if g in fm and fm[g].get(key)]
            b = boot_sd(rows, "refseq" if key == "refseq" else "verified", prf=True)
            if b[0] is not None:
                res[auth][m] = rec(*b)
        pk = "DGF cl1" if m == "DGF_cl1_edge_gbm" else "DGF " + m[len("DGF_cl1_edge_fast_"):-len("_gbm")]
        if pk in pev:
            b = boot_sd(list(pev[pk]["PE=1"]["per_genome"].values()), "pe1", prf=True)
            if b[0] is not None:
                res["pe1"][m] = rec(*b)

    json.dump({"n_boot": N_BOOT, "seed": SEED, "n_genomes": len(panel), "micro_sd": res},
              open(os.path.join(OUT, "micro_sd_g100.json"), "w"), indent=2)
    print(f"wrote micro_sd_g100.json ({len(panel)} genomes, {N_BOOT} resamples)")
    for auth in res:
        d = res[auth].get("DGF cl1", {})
        print(f"  {auth:9s} DGF micro-F1 {d.get('micro_F1')} +/- {d.get('sd')}")


if __name__ == "__main__":
    main()
