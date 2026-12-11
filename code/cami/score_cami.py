"""Score every cached caller on one CAMI contig set under P0 / P1 / P2, by contig length (CPU only).

Protocols: gene_finder.evaluation.fragment_scoring. 95% CIs resample source genomes within each stratum (seed 0; the
resamples depend only on the contig set), plus paired dF1 of each DGF row against each baseline. novel_genus keeps the
genomes whose species and genus are both absent from training (manifests/training_genera.csv).

    python code/cami/score_cami.py <gsa|megahit> [--subset all|novel_genus] [--boot 1000]
Reads data/cami/<set>/frags.npz, data/cami/calls/<set>/<key>.npz and data/cami/annotation/training_overlap.json;
writes data/cami/results/<set>[_<subset>].json.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402
import callsio  # noqa: E402
import dgf_rows  # noqa: E402  (code/dgf_partial, path set by cami_common)
import repo  # noqa: E402,F401  (puts the code repo's gene_finder on sys.path)
from gene_finder.evaluation import fragment_scoring as S  # noqa: E402

# (display name, calls key) in JSON row order; 'DGF ...' rows are paired against every baseline.
CURRENT = [("DGF {tag} + v3 bundle", f"{dgf_rows.FINAL}_v3"), ("DGF {tag} v0 (partial off)", f"{dgf_rows.FINAL}_v0")]
BASELINES = [("Prodigal meta", "prodigal_meta"), ("MetaGeneMark2", "metagenemark2"), ("FragGeneScan", "fraggenescan")]
# further callers (code/cami/run_callers.py)
ADDED = [("GeneMarkS-2", "genemarks2"), ("Balrog", "balrog"), ("GeneLM", "genelm"),
         ("Prodigal single", "prodigal_single"),  # one model trained on the whole set
         # iterated protocol (code/producers/glimmer3_iterated.py), one model trained on the whole set
         ("Glimmer3", "glimmer3")]


def callers(cset):
    """[(display, key)] of the callers with a calls file; DGF names get the model tag from the metadata."""
    d = CC.calls_dir(cset)
    out = []
    for disp, key in CURRENT + BASELINES + ADDED:
        p = os.path.join(d, f"{key}.npz")
        if os.path.exists(p):
            if "{tag}" in disp:
                disp = disp.format(tag=callsio.load_calls(p)[1].get("model", "?"))
            out.append((disp, key))
    return out


def prf(c):
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


_W = {}


def _one_caller(c):
    """Score one caller on the current stratum (module globals in _W are inherited by forked workers)."""
    fr, gi, fg, bs_g, bs_c = _W["fr"], _W["gi"], _W["fg"], _W["bs_g"], _W["bs_c"]
    cc = _W["calls"][c]
    cl = [cc.get(f["name"], []) for f in fr]
    full = S.score(fr, cl, gi)
    per = np.zeros((len(fr), 3, 3))
    for i, (f, x) in enumerate(zip(fr, cl)):
        r = S.score_one(f, x, gi)
        for j, p in enumerate(("P0", "P1", "P2")):
            per[i, j] = r[p]
    pg = np.zeros((_W["ng"], 3, 3))
    np.add.at(pg, fg, per)
    ci = {}
    for j, p in enumerate(("P0", "P1", "P2")):
        bg = np.array([prf(pg[ix, j].sum(0)) for ix in bs_g])
        bc = np.array([prf(per[ix, j].sum(0))[2] for ix in bs_c])
        ci[p] = dict(P=list(np.percentile(bg[:, 0], [2.5, 97.5])), R=list(np.percentile(bg[:, 1], [2.5, 97.5])),
                     F1=list(np.percentile(bg[:, 2], [2.5, 97.5])), F1_se=float(np.std(bg[:, 2], ddof=1)),
                     F1_contig_boot=list(np.percentile(bc, [2.5, 97.5])))
    return full, per, pg, ci


NO_GENUS = {"bacterium", "archaeon", "proteobacterium", "endosymbiont", "symbiont"}


def genus_of(species):
    """Genus from an NCBI species name, or None when the name carries none."""
    t = species.replace("[", "").replace("]", "").split()
    if t and t[0] == "Candidatus":
        t = t[1:]
    if len(t) < 2 or not t[0][:1].isupper() or t[1] in NO_GENUS or t[0].lower() in ("uncultured", "unclassified"):
        return None
    return t[0]


def genus_novel(rec, _tg=[]):
    """True if the genome's species and genus are both absent from training (genus resolvable)."""
    if not _tg:
        import csv
        _tg.append({r["genus"].lower() for r in csv.DictReader(open(os.path.join(
            os.path.dirname(os.path.dirname(HERE)), "manifests", "training_genera.csv")))})
    g = genus_of(rec["species"])
    return (not rec["species_same"]) and g is not None and g.lower() not in _tg[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=list(CC.SETS))
    ap.add_argument("--subset", default="all", choices=["all", "novel_genus"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("DGF_SCORE_JOBS", "2")),
                    help="worker processes (one caller each); results do not depend on it")
    a = ap.parse_args()
    B = a.boot
    frags = CC.load_frags(a.set)
    names = [f["name"] for f in frags]
    if a.subset == "novel_genus":
        ov = CC.training_overlap()
        keep = [i for i, f in enumerate(frags) if genus_novel(ov[f["genome"]])]
    else:
        keep = list(range(len(frags)))
    frags = [frags[i] for i in keep]
    gi = {f["name"]: S.GeneIndex({f["name"]: f["genes"]}) for f in frags}
    calls, metas = {}, {}
    for disp, key in callers(a.set):
        cl, meta = callsio.load_calls(os.path.join(CC.calls_dir(a.set), f"{key}.npz"))
        assert len(cl) == len(names), key
        calls[disp] = {names[i]: cl[i] for i in keep}
        metas[disp] = dict(meta, key=key)
    by_st = defaultdict(list)
    for f in frags:
        by_st[CC.stratum(f["f1"])].append(f)
    by_st["all"] = list(frags)
    rng = np.random.default_rng(0)
    res = {}
    for st in CC.STRATA + ["all"]:
        fr = by_st.get(st, [])
        if not fr:
            continue
        genomes = sorted({f["genome"] for f in fr})
        gid = {g: i for i, g in enumerate(genomes)}
        fg = np.array([gid[f["genome"]] for f in fr])
        bs_g = [rng.integers(0, len(genomes), len(genomes)) for _ in range(B)]
        bs_c = [rng.integers(0, len(fr), len(fr)) for _ in range(B)]
        out = dict(n_contigs=len(fr), n_genomes=len(genomes), bp=int(sum(f["f1"] for f in fr)),
                   n_ign_genes=int(sum(len(f["ign"]) for f in fr)), callers={})
        counts = {}
        _W.update(fr=fr, gi=gi, fg=fg, ng=len(genomes), bs_g=bs_g, bs_c=bs_c, calls=calls)
        cn = list(calls)
        if a.jobs > 1:
            with mp.get_context("fork").Pool(min(a.jobs, len(cn))) as pool:
                rs = pool.map(_one_caller, cn)
        else:
            rs = [_one_caller(c) for c in cn]
        for c, (full, per, pg, ci) in zip(cn, rs):
            counts[c] = (per, pg)
            out["callers"][c] = dict(full={k: v for k, v in full.items()}, ci_genome_boot=ci)
        diffs = {}
        for dv in [c for c in calls if c.startswith("DGF")]:
            for bl in [c for c in calls if not c.startswith("DGF")]:
                dd = {}
                for j, p in enumerate(("P0", "P1", "P2")):
                    x = np.array([prf(counts[dv][1][ix, j].sum(0))[2] - prf(counts[bl][1][ix, j].sum(0))[2]
                                  for ix in bs_g])
                    pt = prf(counts[dv][1][:, j].sum(0))[2] - prf(counts[bl][1][:, j].sum(0))[2]
                    dd[p] = dict(dF1=pt, ci=list(np.percentile(x, [2.5, 97.5])), frac_le0=float((x <= 0).mean()))
                diffs[f"{dv} - {bl}"] = dd
        out["paired_dF1_genome_boot"] = diffs
        res[st] = out
        print(st, len(fr), {c: [round(out["callers"][c]["full"][p]["F1"], 4) for p in ("P0", "P1", "P2")]
                            for c in out["callers"]}, flush=True)
    tag = a.set + ("" if a.subset == "all" else "_" + a.subset)
    os.makedirs(CC.RES, exist_ok=True)
    json.dump(dict(set=a.set, subset=a.subset, bootstrap=f"{B} resamples of source genomes within stratum",
                   calls_meta=metas, strata=res), open(os.path.join(CC.RES, f"{tag}.json"), "w"), indent=1,
              default=float)


if __name__ == "__main__":
    main()
