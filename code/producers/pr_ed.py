#!/usr/bin/env python
"""Precision-recall curves of the Extended Data figure that collects them for the benchmarks without one. The RefSeq curve of the genus panel (Extended Data Fig. 2, code/figures/fig_pr_supp.py) is the
model: every caller with a per-call score is ranked by its own score; FragGeneScan and Balrog emit no usable score
and are left out. A baseline's curve therefore ends at its own operating point; DGF's is its full pre-threshold
ranking, the deployed engine's best start per stop (--all-orfs --no-wis --no-length-threshold, re-ranker arm "gb":
rescoring on contigs >= 100 kb), as the RefSeq curve -- on CAMI II the stored full ranking of the table's DGF run
(Python path, best start per stop, complete candidates).

Benchmarks, each scored by its table's rule (every curve must end at the table's value): sp (Swiss-Prot starts,
P = exact / detected, R = exact / verified), pe1 (its PE=1 subset), ecocyc (exact matches), riboret (Ribo-RET start
sites; the callers are re-run to get scores, with call sets checked equal to the stored ones) and cami_gsa_p1 /
cami_megahit_p1 (CAMI II P1, genus-disjoint subset).
Stages:
    python code/producers/pr_ed.py dgf                  # GPU: DGF candidates (genomes)
    python code/producers/pr_ed.py riboret [caller ...] # CPU (GeneLM: GPU)
    python code/producers/pr_ed.py curves               # CPU: all curves + checks
Writes data/pr_ed/ (dgf_candidates_*.npz, riboret/<caller>.tsv.gz, pr_ed.json).
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PAPER_ROOT, "code"))
import paths  # noqa: E402
OUT = os.path.join(PAPER_ROOT, "data", "pr_ed")
PANEL = os.path.join(PAPER_ROOT, "data", "heldout_g100", "panel100")  # the 100 panel genomes' GFFs
GENOMES = os.path.join(PAPER_ROOT, "data", "heldout_g100", "genomes")  # their FASTAs
RIBO_FNA = os.path.join(paths.RIBORET, "ref", "genomic.fna")  # DGF_RIBORET_DIR (code/paths.py)
CALLERS = ["Prodigal_single", "Prodigal_meta", "GeneMarkS2", "MetaGeneMark2", "Glimmer3", "GeneLM"]


def panel_fastas():
    return [(os.path.basename(g)[:-4], os.path.join(GENOMES, os.path.basename(g)[:-4] + ".fasta"))
            for g in sorted(glob.glob(f"{PANEL}/*.gff"))]


def stage_dgf():
    """DGF's full ranking, rows (start0, end, strand, score), on the panel genomes and on the Ribo-RET genome."""
    import dgf_cpp

    os.makedirs(OUT, exist_ok=True)
    for tag, items in (("panel100", panel_fastas()), ("riboret", [("bw25113", RIBO_FNA)])):
        names, fastas = [n for n, _ in items], [f for _, f in items]
        rows = {}
        for i, calls in dgf_cpp.run("cl1", fastas, "gb", all_orfs=True):
            rows[names[i]] = np.asarray(calls, np.float64).reshape(-1, 4)
        np.savez_compressed(os.path.join(OUT, f"dgf_candidates_{tag}.npz"), **rows,
                            __meta__=json.dumps(dict(model="cl1", arm="gb", all_orfs=True, log=dgf_cpp.LOG[-1])))
        print(f"{tag}: {len(rows)} genomes, {sum(len(v) for v in rows.values()):,} candidates", flush=True)


def read_stored_riboret(caller):
    with gzip.open(os.path.join(PAPER_ROOT, "data", "ribo_ret", "calls", f"{caller}.tsv.gz"), "rt") as f:
        next(f)
        return {(st, int(a), int(b)) for st, a, b in (l.split() for l in f)}


def stage_riboret(callers):
    """Re-run the Ribo-RET baselines keeping each call's score; exits unless the call sets equal the stored ones."""
    sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "ribo_ret"))
    import run_callers as RC
    import run_benchmark as B

    runners = {"Prodigal_single": lambda: B.run_prodigal(RC.FNA, meta=False),
               "Prodigal_meta": lambda: B.run_prodigal(RC.FNA, meta=True),
               "GeneMarkS2": lambda: B.run_gms2(RC.FNA), "MetaGeneMark2": lambda: B.run_metagenemark2(RC.FNA),
               "Glimmer3": lambda: B.run_glimmer3(RC.FNA), "GeneLM": lambda: RC.run_genelm(B.norm)}
    os.makedirs(os.path.join(OUT, "riboret"), exist_ok=True)
    for c in callers or [k for k in runners if k != "GeneLM"]:
        preds = runners[c]()
        rows = {}
        for (s0, e, st, sc), key in zip(preds, RC.from_norm(preds)):
            if sc is not None:
                rows[key] = max(rows.get(key, -np.inf), sc)
        got = set(RC.from_norm(preds))
        want = read_stored_riboret(c)
        if got != want:
            raise SystemExit(f"{c}: re-run differs from the stored calls ({len(got - want)} new, {len(want - got)} "
                             f"missing): the curve would not describe the table's calls")
        with gzip.open(os.path.join(OUT, "riboret", f"{c}.tsv.gz"), "wt") as f:
            f.write("strand\tstart\tstop\tscore\n")
            for (st, a_, b_), sc in sorted(rows.items(), key=lambda kv: (min(kv[0][1], kv[0][2]), kv[0][0])):
                f.write(f"{st}\t{a_}\t{b_}\t{sc!r}\n")
        print(f"{c}: {len(got):,} calls = stored; {len(rows):,} with a score", flush=True)


# ------------------------------------------------------------------------------------------------- curve helpers
def _thin(r, p, n=400):
    """At most ~n points, evenly in rank, keeping the last (the operating point) exactly."""
    if len(r) <= n:
        return [round(float(x), 5) for x in r], [round(float(x), 5) for x in p]
    ix = np.unique(np.r_[np.linspace(0, len(r) - 1, n).round().astype(int), len(r) - 1])
    return [round(float(r[i]), 5) for i in ix], [round(float(p[i]), 5) for i in ix]


def curve_start(det, exa, n):
    """Start metric swept over the score threshold t. det / exa: per truth unit, the best score of a call at its stop
    (detected) and of a call with its exact start (-inf if none). P(t) = exact/detected, R(t) = exact/n."""
    det, exa = np.asarray(det, float), np.asarray(exa, float)
    ts = np.unique(det[np.isfinite(det)])[::-1]
    sd, se = np.sort(det), np.sort(exa)
    D = len(sd) - np.searchsorted(sd, ts, side="left")
    E = len(se) - np.searchsorted(se, ts, side="left")
    P, R = E / np.maximum(D, 1), E / n
    ap = float(np.sum(P * np.diff(np.r_[0.0, R])))
    r, pp = _thin(R, P)
    return dict(R=r, P=pp, AP=round(ap, 4), end=dict(detected=int(D[-1]), exact=int(E[-1]), n=int(n),
                                                       P=round(float(P[-1]), 4), R=round(float(R[-1]), 4)))


def curve_detect(scores, labels, n_pos):
    """Detection swept over the score threshold: labels 1 = TP, 0 = FP (neutral calls left out). P = TP/(TP+FP),
    R = TP/n_pos; ties form one step."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    fin = np.isfinite(s)
    if not fin.all():  # unscored calls (ranked last) share one value below every score
        s = np.where(fin, s, (s[fin].min() if fin.any() else 0.0) - 1.0)
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    P, R = tp / np.maximum(tp + fp, 1), tp / n_pos
    ap = float(np.sum(P * np.diff(np.r_[0.0, R])))
    r, pp = _thin(R, P)
    return dict(R=r, P=pp, AP=round(ap, 4), end=dict(tp=int(tp[-1]), fp=int(fp[-1]), n_pos=int(n_pos),
                                                       P=round(float(P[-1]), 4), R=round(float(R[-1]), 4)))


def _f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def op_point(**kw):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}


def read_cache(caller, genome):
    """preds_cache rows (start0, end, strand, score|None) -> {(start0, end, strand): best score (None if none)}."""
    out = {}
    path = os.path.join(PAPER_ROOT, "data", "heldout_g100", "out", "preds_cache", caller, genome + ".tsv")
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 3 or not p[0]:
            continue
        k = (int(p[0]), int(p[1]), int(p[2]))
        sc = float(p[3]) if len(p) > 3 and p[3] != "" else None
        if k not in out or (sc is not None and (out[k] is None or sc > out[k])):
            out[k] = sc
    return out


def start_units(calls, truth):
    """calls {(a, b, st): score}; truth set of (a, b, st) -> (det, exa) score lists (scoreless calls: none)."""
    by_stop = {}
    for (a, b, st), sc in calls.items():
        if sc is None:
            continue
        k = (b if st == 1 else a, st)
        by_stop[k] = max(by_stop.get(k, -np.inf), sc)
    det = [by_stop.get((b if st == 1 else a, st), -np.inf) for (a, b, st) in truth]
    exa = [calls.get(t) if calls.get(t) is not None else -np.inf for t in truth]
    return det, exa


# ------------------------------------------------------------------------------------------------- benchmarks
SP_KEY = {"Prodigal_single": "Prodigal single", "Prodigal_meta": "Prodigal meta", "GeneMarkS2": "GeneMarkS2",
          "MetaGeneMark2": "MetaGeneMark2", "Glimmer3": "Glimmer3", "GeneLM": "GeneLM"}


def bench_sp_pe1():
    """Swiss-Prot curated starts and their PE=1 subset (the genus panel's 100 genomes)."""
    os.environ.setdefault("DGF_OUTDIR", os.path.join(PAPER_ROOT, "data", "heldout_g100", "out"))
    os.environ.setdefault("DGF_SPGFF", os.path.join(PAPER_ROOT, "data", "heldout_g100", "sp_gff"))
    sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "heldout_g100"))
    import pe_stratify_g100 as PE

    sm = json.load(open(os.path.join(os.environ["DGF_OUTDIR"], "sp_panel_g100.json")))
    pes = json.load(open(os.path.join(os.environ["DGF_OUTDIR"], "pe_stratification_g100.json")))["results"]
    genomes = sm["panel_genomes"]
    verified = {g: PE.parse_gff(os.path.join(os.environ["DGF_SPGFF"], g + ".gff")) for g in genomes}
    pe1 = {}
    for g in genomes:
        orf2accs = PE.parse_tblastn_map(PE.cache_file("sp_tblastn", g + ".tsv"))
        acc2pe = PE.parse_pe(PE.cache_file("sp_faa", g + ".faa"))
        pe1[g] = {v for v in verified[g] if (accs := orf2accs.get(v)) and
                  (pp := [acc2pe[a] for a in accs if a in acc2pe]) and min(pp) == 1}
    dgf = np.load(os.path.join(OUT, "dgf_candidates_panel100.npz"))
    out = {"sp": {}, "pe1": {}}
    for tag, truth in (("sp", verified), ("pe1", pe1)):
        n = sum(len(truth[g]) for g in genomes)
        for c in ["DGF", *CALLERS]:
            det, exa = [], []
            for g in genomes:
                calls = ({(int(a), int(b), int(st)): float(sc) for a, b, st, sc in dgf[g]} if c == "DGF"
                         else read_cache(c, g))
                d, e = start_units(calls, sorted(truth[g]))
                det += d
                exa += e
            cv = curve_start(det, exa, n)
            if c != "DGF":  # the curve ends at the table's operating point
                ref = (sm["start_metrics"][SP_KEY[c]] if tag == "sp" else pes[SP_KEY[c]]["PE=1"])
                got = (cv["end"]["detected"], cv["end"]["exact"])
                want = (ref["n_detected"], ref["n_exact"]) if tag == "sp" else (ref["detected"], ref["exact"])
                if got != want:
                    raise SystemExit(f"{tag} {c}: curve end {got} != table {want}")
            out[tag][c] = cv
        # DGF's released operating point (final calls) on the same metric
        D = E = 0
        for g in genomes:
            fin = set(read_cache("DGF_cl1_edge_gbm", g))
            d, e, _ = PE.score(fin, truth[g])
            D, E = D + d, E + e
        ref = sm["start_metrics"]["DGF cl1"] if tag == "sp" else pes["DGF cl1"]["PE=1"]
        want = (ref["n_detected"], ref["n_exact"]) if tag == "sp" else (ref["detected"], ref["exact"])
        if (D, E) != want:
            raise SystemExit(f"{tag} DGF operating point {(D, E)} != table {want}")
        out[tag]["DGF"]["operating_point"] = op_point(P=E / D, R=E / n, F1=_f1(E / D, E / n), detected=D, exact=E)
        out[tag]["_n"] = n
        print(f"{tag}: n = {n:,}; " + ", ".join(f"{c} AP {v['AP']}" for c, v in out[tag].items() if c != "_n"),
              flush=True)
    return out


def bench_ecocyc():
    """E. coli K-12 MG1655 vs the EcoCyc-linked annotation (exact matches; the panel genome escherichia_coli_k_12)."""
    sys.path.insert(0, HERE)
    from run_heldout_all import load_ground_truth_gff

    ref = json.load(open(os.path.join(PAPER_ROOT, "data", "species_out", "ecocyc.json")))
    gt = set(load_ground_truth_gff(os.path.join(PAPER_ROOT, "data", "external", "eval_swissprot", "ecoli_k12_mg1655.gff")))
    g = "escherichia_coli_k_12"
    dgf = np.load(os.path.join(OUT, "dgf_candidates_panel100.npz"))[g]
    out = {}
    for c in ["DGF", *CALLERS]:
        calls = ({(int(a), int(b), int(st)): float(sc) for a, b, st, sc in dgf} if c == "DGF" else read_cache(c, g))
        sc = [(v, k in gt) for k, v in calls.items() if v is not None]
        cv = curve_detect([x for x, _ in sc], [y for _, y in sc], len(gt))
        if c != "DGF":  # counts where ecocyc.json keeps them (GeneLM: P / R only, 4 dp)
            r = ref[SP_KEY[c]]
            got, want = ((cv["end"]["tp"], cv["end"]["fp"]), (r["TP"], r["FP"])) if "TP" in r else \
                ((round(cv["end"]["P"], 4), round(cv["end"]["R"], 4)), (round(r["P"], 4), round(r["R"], 4)))
            if got != want:
                raise SystemExit(f"ecocyc {c}: curve end {got} != table {want}")
        out[c] = cv
    fin = set(read_cache("DGF_cl1_edge_gbm", g))
    tp, fp = len(fin & gt), len(fin - gt)
    got = (round(tp / (tp + fp), 4), round(tp / len(gt), 4))
    if got != (round(ref["DGF cl1"]["P"], 4), round(ref["DGF cl1"]["R"], 4)):
        raise SystemExit(f"ecocyc DGF operating point {got} != table {(ref['DGF cl1']['P'], ref['DGF cl1']['R'])}")
    out["DGF"]["operating_point"] = op_point(P=tp / (tp + fp), R=tp / len(gt), F1=_f1(tp / (tp + fp), tp / len(gt)),
                                             tp=tp, fp=fp)
    out["_n"] = len(gt)
    print("ecocyc: " + ", ".join(f"{c} AP {v['AP']}" for c, v in out.items() if c != "_n"), flush=True)
    return out


def bench_riboret():
    """Ribo-RET resolved initiation sites (BW25113): start metric over all resolved stops."""
    import pandas as pd

    D_ = os.path.join(PAPER_ROOT, "data", "ribo_ret")
    info = json.load(open(os.path.join(D_, "inputs.json")))["definition"]
    t = pd.read_csv(os.path.join(D_, "truth_candidates.tsv.gz"), sep="\t")
    t = t[(t.best_reads >= info["headline_min_reads"]) & (t.best_reads / t.total_reads >= info["headline_dominance"])]
    sites = list(zip(t.strand, t.stop.astype(int), t.true_start.astype(int)))
    ref = json.load(open(os.path.join(D_, "tis_ribo_ret.json")))["callers"]
    dgf = np.load(os.path.join(OUT, "dgf_candidates_riboret.npz"))["bw25113"]
    out = {}
    for c in ["DGF", *CALLERS]:
        calls = {}  # (strand, stop) -> (start, score), gene orientation, 1-based
        if c == "DGF":
            for s0, e, st, sc in dgf:
                k, v = (("+", int(e)), int(s0) + 1) if st == 1 else (("-", int(s0) + 1), int(e))
                calls[k] = (v, float(sc))
        else:
            f = os.path.join(OUT, "riboret", f"{c}.tsv.gz")
            if not os.path.exists(f):
                print(f"riboret: {c} not re-run yet, skipped", flush=True)
                continue
            for r in pd.read_csv(f, sep="\t").itertuples():
                calls[(r.strand, int(r.stop))] = (int(r.start), float(r.score))
        det = [calls[(s, p)][1] if (s, p) in calls else -np.inf for s, p, _ in sites]
        exa = [calls[(s, p)][1] if (s, p) in calls and calls[(s, p)][0] == ts else -np.inf for s, p, ts in sites]
        cv = curve_start(det, exa, len(sites))
        if c != "DGF":
            r = ref[c]["start_prf_all_resolved"]
            if (cv["end"]["detected"], cv["end"]["exact"]) != (r["called"], r["correct"]):
                raise SystemExit(f"riboret {c}: curve end {(cv['end']['detected'], cv['end']['exact'])} != "
                                 f"table {(r['called'], r['correct'])}")
        out[c] = cv
    r = ref["DGF"]["start_prf_all_resolved"]
    out["DGF"]["operating_point"] = op_point(P=r["P"], R=r["R"], F1=r["F1"], detected=r["called"], exact=r["correct"])
    out["_n"] = len(sites)
    print("riboret: " + ", ".join(f"{c} AP {v['AP']}" for c, v in out.items() if c != "_n"), flush=True)
    return out


CAMI_GFF = {"Prodigal meta": "prodigal_meta/prodigal.gff", "Prodigal single": "prodigal_single/prodigal.gff",
            "GeneMarkS-2": "genemarks2/gms2.gff", "MetaGeneMark2": "metagenemark2/mgm2.gff",
            "Glimmer3": "glimmer3/glimmer3.gff", "GeneLM": "genelm/genelm.gff"}
CAMI_NAME = {"Prodigal meta": "Prodigal_meta", "Prodigal single": "Prodigal_single", "GeneMarkS-2": "GeneMarkS2",
             "MetaGeneMark2": "MetaGeneMark2", "Glimmer3": "Glimmer3", "GeneLM": "GeneLM"}
DGF_ROW = "DGF lean_cl1_edge + v3 bundle"


def gff_scores(path, lens):
    """{(contig, start0, end, strand): score} from a caller's raw GFF (CDS lines), coordinates clamped to the contig
    as code/cami/run_callers.parse_gff(clip=True) does."""
    out = {}
    for line in open(path):
        if line[0] == "#" or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 9 or p[2] != "CDS":
            continue
        try:
            sc = float(p[5])
        except ValueError:
            continue
        a, b = sorted((int(p[3]), int(p[4])))
        n = lens.get(p[0])
        if n is not None:
            a, b = max(a, 1), min(b, n)
        k = (p[0], a - 1, b, -1 if p[6] == "-" else 1)
        out[k] = max(out.get(k, -np.inf), sc)
    return out


def bench_cami(cset):
    """CAMI II P1 on the genus-disjoint contigs of Table 3."""
    sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
    import cami_common as CC
    import callsio
    import score_cami as SC
    from gene_finder.evaluation import fragment_scoring as S

    frags_all = CC.load_frags(cset)
    ov = CC.training_overlap()
    keep = [i for i, f in enumerate(frags_all) if SC.genus_novel(ov[f["genome"]])]
    frags = [frags_all[i] for i in keep]
    gi = {f["name"]: S.GeneIndex({f["name"]: f["genes"]}) for f in frags}
    ref = json.load(open(os.path.join(CC.RES, f"{cset}_novel_genus.json")))["strata"]["all"]["callers"]
    lens = {f["name"]: f["f1"] - f["f0"] for f in frags_all}
    disp = dict(SC.callers(cset))

    truth = []
    for f in frags:
        L = f["f1"] - f["f0"]
        gc = S.gene_classes(gi[f["name"]].overlapping(f["contig"], f["f0"], f["f1"]), L)
        ign = f.get("ign") or ()
        if ign:
            igs = set(tuple(g[:3]) for g in ign)
            for k in gc:  # in place, as fragment_scoring.score (gene_classes may return a defaultdict)
                gc[k] = [g for g in gc[k] if tuple(g[:3]) not in igs]
        truth.append((set(gc["contained"]), {(g[2], S.stop_of(*g[:3])) for g in gc["cut5"]}, ign))
    n_pos = sum(len(t[0]) for t in truth)

    def label(j, c):
        gt, cut5, ign = truth[j]
        if c in gt:
            return 1
        if (c[2], S.stop_of(*c)) in cut5 or any(c[2] == g[2] and min(c[1], g[1]) > max(c[0], g[0]) for g in ign):
            return None
        return 0

    def curve_from(calls_per_frag):  # [{(lo, hi, st): score}] over the kept fragments
        sc, y = [], []
        for j, cd in enumerate(calls_per_frag):
            for c, v in cd.items():
                lab = label(j, c)
                if lab is not None:
                    sc.append(v)
                    y.append(lab)
        return curve_detect(sc, y, n_pos)

    out = {}
    z = np.load(os.path.join(CC.calls_dir(cset), "raw_dgf_lean_cl1_edge.npz"))
    C = callsio.untable4(z, "C", len(frags_all))
    out["DGF"] = curve_from([{(int(a), int(b), int(st)): float(v) for a, b, st, v in C[i]} for i in keep])
    v3, _ = callsio.load_calls(os.path.join(CC.calls_dir(cset), f"{disp[DGF_ROW]}.npz"))
    tp = fp = 0
    for j, i in enumerate(keep):
        for c in {(a, b, st) for a, b, st, k in v3[i] if k == "c"}:
            lab = label(j, c)
            tp, fp = tp + (lab == 1), fp + (lab == 0)
    want = (ref[DGF_ROW]["full"]["P1"]["tp"], ref[DGF_ROW]["full"]["P1"]["fp"])
    if (tp, fp) != want:
        raise SystemExit(f"cami {cset} DGF operating point {(tp, fp)} != table {want}")
    out["DGF"]["operating_point"] = op_point(P=tp / (tp + fp), R=tp / n_pos, F1=_f1(tp / (tp + fp), tp / n_pos),
                                             tp=tp, fp=fp)
    for name, rel in CAMI_GFF.items():
        sc = gff_scores(os.path.join(PAPER_ROOT, "data", "cami", "work", "runs", cset, rel), lens)
        calls, _ = callsio.load_calls(os.path.join(CC.calls_dir(cset), f"{disp[name]}.npz"))
        per, miss = [], 0
        for i in keep:
            d = {}
            for a, b, st, k in calls[i]:
                if k != "c":
                    continue
                v = sc.get((frags_all[i]["name"], a, b, st))
                if v is None:  # a call the raw output does not hold (MetaGeneMark-2's chunked study run): ranked last
                    miss += 1
                    v = -np.inf
                d[(a, b, st)] = max(d.get((a, b, st), -np.inf), v)
            per.append(d)
        cv = curve_from(per)
        want = (ref[name]["full"]["P1"]["tp"], ref[name]["full"]["P1"]["fp"])
        if (cv["end"]["tp"], cv["end"]["fp"]) != want:
            raise SystemExit(f"cami {cset} {name}: curve end {(cv['end']['tp'], cv['end']['fp'])} != table {want}")
        cv["calls_without_score"] = miss
        out[CAMI_NAME[name]] = cv
    out["_n"] = n_pos
    print(f"cami {cset} P1: n = {n_pos:,}; " + ", ".join(f"{c} AP {v['AP']}" + (f" ({v['calls_without_score']} "
          "unscored)" if v.get("calls_without_score") else "") for c, v in out.items() if c != "_n"), flush=True)
    return out


def stage_curves():
    res = dict(description=" ".join(__doc__.split("\n\n")[0].split()), callers=["DGF", *CALLERS], panels={})
    res["panels"].update(bench_sp_pe1())
    res["panels"]["ecocyc"] = bench_ecocyc()
    res["panels"]["riboret"] = bench_riboret()
    for cset in ("gsa", "megahit"):
        res["panels"][f"cami_{cset}_p1"] = bench_cami(cset)
    json.dump(res, open(os.path.join(OUT, "pr_ed.json"), "w"), indent=1)
    print(f"wrote {os.path.relpath(os.path.join(OUT, 'pr_ed.json'), PAPER_ROOT)}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "curves"
    if stage == "dgf":
        stage_dgf()
    elif stage == "riboret":
        stage_riboret(sys.argv[2:])
    elif stage == "curves":
        stage_curves()
    else:
        raise SystemExit(f"unknown stage {stage}")
