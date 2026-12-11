#!/usr/bin/env python
"""Bootstrap CIs, paired tests and Holm correction for the 100-genome genus-disjoint panel.

Reads $DGF_OUTDIR/figure_data.json, restricted to the code-11 panel of sp_panel_g100.json; writes
$DGF_OUTDIR/bootstrap_ci_g100.json. Deterministic: rng(0), 10k resamples.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import stats

OUT = os.environ["DGF_OUTDIR"]
N_BOOT = 10_000
SEED = 0
DGF = "DGF cl1"
# rivals by RefSeq micro-F1, descending (output order only)
_RF = json.load(open(os.path.join(OUT, "refseq_g100.json")))["refseq_metrics"]
ORDER = sorted(["GeneMarkS2", "Prodigal single", "MetaGeneMark2", "Prodigal meta", "GeneLM", "FragGeneScan", "Balrog",
                "Glimmer3"], key=lambda m: -(_RF.get(m, {}).get("micro_F1") or 0.0))


def _ci(s, lo=2.5, hi=97.5):
    return [float(np.percentile(s, lo)), float(np.percentile(s, hi))]


def boot_mean(x, rng):
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    return float(np.mean(x)), _ci(np.mean(x[idx], axis=1))


def boot_paired(a, b, rng):
    d = a - b
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    return float(np.mean(d)), _ci(np.mean(d[idx], axis=1))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running, n = 0.0, len(p)
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def refseq_vectors(fd, genomes):
    return {m: np.array([fd[m][g]["refseq_f1"] for g in genomes]) for m in fd}


def start_f1_vectors(fd, genomes):
    out = {}
    for m in fd:
        v = []
        for g in genomes:
            sp = fd[m][g].get("sp")
            if not sp or not sp[0] or not sp[2]:
                v.append(np.nan); continue
            p, r = sp[1] / sp[0], sp[1] / sp[2]
            v.append(2 * p * r / (p + r) if (p + r) else 0.0)
        out[m] = np.array(v)
    return out


def start_micro(fd, genomes):
    out = {}
    for m in fd:
        det = np.array([fd[m][g]["sp"][0] for g in genomes], dtype=float)
        exa = np.array([fd[m][g]["sp"][1] for g in genomes], dtype=float)
        ver = np.array([fd[m][g]["sp"][2] for g in genomes], dtype=float)
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(genomes), size=(N_BOOT, len(genomes)))

        def f1(d, e, v):
            p = e.sum() / max(d.sum(), 1); r = e.sum() / max(v.sum(), 1)
            return 2 * p * r / (p + r) if (p + r) else 0.0
        samples = np.array([f1(det[i], exa[i], ver[i]) for i in idx])
        out[m] = {"micro_start_F1": f1(det, exa, ver), "ci95": _ci(samples)}
    return out


def compare(vec, label, rng):
    rows, pw, pb = [], [], []
    a = vec[DGF]
    for m in ORDER:
        if m not in vec:
            continue
        b = vec[m]
        ok = ~(np.isnan(a) | np.isnan(b))
        x, y = a[ok], b[ok]
        if len(x) < 2:
            continue
        diff, ci = boot_paired(x, y, rng)
        try:
            w = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox").pvalue
        except ValueError:
            w = 1.0
        wins = int((x > y).sum()); decided = int((x != y).sum())
        binom = stats.binomtest(wins, decided, 0.5, alternative="two-sided").pvalue if decided else 1.0
        rows.append({"rival": m, "n": int(ok.sum()), "mean_diff": diff, "diff_ci95": ci,
                     "wilcoxon_p": float(w), "wins": wins, "decided": decided, "binom_p": float(binom)})
        pw.append(float(w)); pb.append(float(binom))
    for r, aw, ab in zip(rows, holm(pw), holm(pb)):
        r["wilcoxon_p_holm"], r["binom_p_holm"] = aw, ab
    return {"authority": label, "comparisons": rows}


def main():
    fd = json.load(open(os.path.join(OUT, "figure_data.json")))
    panel = json.load(open(os.path.join(OUT, "sp_panel_g100.json")))["panel_genomes"]
    panel = set(panel)
    # genomes all callers cover, restricted to the code-11 panel
    covered = set.intersection(*[set(fd[m]) for m in fd])
    genomes = sorted(panel & covered)
    print(f"bootstrap: {len(genomes)} panel genomes covered by all {len(fd)} callers "
          f"(panel {len(panel)})", flush=True)

    rng = np.random.default_rng(SEED)
    data = {"provenance": {"per_genome_source": "heldout_g100/out/figure_data.json (100-genome "
                           "genus-disjoint held-out panel)", "n_boot": N_BOOT, "seed": SEED,
                           "ci": "95% percentile bootstrap, resampling genomes with replacement",
                           "wilcoxon": "two-sided signed-rank, paired on genome",
                           "binomial": "exact two-sided binomial on decided per-genome comparisons",
                           "holm": "Holm-Bonferroni within each authority's caller family"},
            "n_genomes": len(genomes), "macro": {}, "start_micro": {}, "paired": {}}

    rs = refseq_vectors(fd, genomes)
    sf = start_f1_vectors(fd, genomes)
    for m in [DGF] + ORDER:
        if m in rs:
            mean, ci = boot_mean(rs[m], np.random.default_rng(SEED))
            data["macro"].setdefault("RefSeq", {})[m] = {"macro_F1": mean, "ci95": ci}
        if m in sf:
            v = sf[m][~np.isnan(sf[m])]
            mean, ci = boot_mean(v, np.random.default_rng(SEED))
            data["macro"].setdefault("Verified starts", {})[m] = {"macro_F1": mean, "ci95": ci, "n": int(len(v))}
    data["start_micro"]["Verified starts"] = start_micro(fd, genomes)
    data["paired"]["RefSeq"] = compare(rs, "RefSeq exact-match gene F1", rng)
    data["paired"]["Verified starts"] = compare(sf, "verified exact-start F1", rng)

    allp, keys = [], []
    for auth in data["paired"]:
        for r in data["paired"][auth]["comparisons"]:
            allp.append(r["binom_p"]); keys.append((auth, r["rival"]))
    for (auth, rival), adj in zip(keys, holm(allp)):
        for r in data["paired"][auth]["comparisons"]:
            if r["rival"] == rival:
                r["binom_p_holm_family"] = adj

    json.dump(data, open(os.path.join(OUT, "bootstrap_ci_g100.json"), "w"), indent=1)
    print(f"wrote {OUT}/bootstrap_ci_g100.json ({len(genomes)} genomes)")
    for auth in data["paired"]:
        d = data["macro"][auth][DGF]
        print(f"\n  {auth}: DGF macro-F1 {d['macro_F1']:.4f} CI [{d['ci95'][0]:.4f},{d['ci95'][1]:.4f}]")
        for r in data["paired"][auth]["comparisons"][:3]:
            print(f"    vs {r['rival']:16s} diff {r['mean_diff']:+.4f} "
                  f"wins {r['wins']}/{r['decided']} binom_p={r['binom_p']:.2e} (Holm {r['binom_p_holm']:.2e})")


if __name__ == "__main__":
    main()
