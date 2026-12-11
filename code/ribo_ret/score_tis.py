#!/usr/bin/env python3
"""Score every caller's start codons against the Ribo-RET experimental initiation sites.

Reads data/ribo_ret/truth_candidates.tsv.gz + inputs.json (build_truth.py), the calls in data/ribo_ret/calls/
(run_callers.py) and the RefSeq annotation of NZ_CP009273.1. A call of a resolved stop is correct when its start is
the dominant experimental start. DGF is compared with each baseline on the stops both call (exact McNemar,
Holm-adjusted); start P / R / F1 count all resolved stops (P = correct / called, R = correct / resolved).
Writes data/ribo_ret/tis_ribo_ret.json and tis_sites.tsv. CPU.
"""
import csv
import gzip
import json
import os

import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PAPER = os.path.abspath(os.path.join(HERE, "..", ".."))
GENES = os.environ.get("DGF_REPO", os.path.join(os.path.dirname(PAPER), "DeepGeneFinder"))  # the code repo (code/paths.py)
sys.path.insert(0, os.path.join(PAPER, "code"))
import paths  # noqa: E402
SRC = paths.RIBORET  # DGF_RIBORET_DIR (code/paths.py)
D = os.path.join(PAPER, "data", "ribo_ret")
CONTIG = "NZ_CP009273.1"
REF = "DGF"
BASELINES = ["Prodigal_single", "Prodigal_meta", "GeneMarkS2", "MetaGeneMark2", "Glimmer3", "FragGeneScan", "Balrog",
             "GeneLM"]
# speed variants: outside the common set and the Holm family, like the other EXTRA rows
VARIANTS = ["DGF_c048", "DGF_c016w24", "DGF_c004w16"]
EXTRA = ["DGF_network_argmax", "RefSeq", *VARIANTS]
LABEL = {"DGF": "DeepGeneFinder", "DGF_network_argmax": "DeepGeneFinder, network only (best start per stop)",
         "Prodigal_single": "Prodigal (single)", "Prodigal_meta": "Prodigal (meta)", "GeneMarkS2": "GeneMarkS-2",
         "MetaGeneMark2": "MetaGeneMark-2", "Glimmer3": "Glimmer3", "FragGeneScan": "FragGeneScan",
         "Balrog": "Balrog", "GeneLM": "GeneLM", "RefSeq": "RefSeq annotation",
         "DGF_c048": "DeepGeneFinder speed variant (encoder width 48)",
         "DGF_c016w24": "DeepGeneFinder speed variant (encoder width 16; 24/16-bp windows)",
         "DGF_c004w16": "DeepGeneFinder speed variant (encoder width 4; 16/8-bp windows)"}
LEN_BINS = [("<=80", 0, 80), ("81-200", 81, 200), (">200", 201, 10 ** 9)]
NBOOT = 10000  # bootstrap resamples of the resolved stops


def start_prf(t, names, nboot=NBOOT, seed=0):
    """Start P / R / F1 over all resolved stops, with bootstrap s.d. (keys *_boot_se).

    P = correct / called, R = correct / resolved, F1 = 2 correct / (called + resolved); every caller gets the same
    `nboot` resamples of the stops."""
    n = len(t)
    called = {c: t[c].notna().to_numpy() for c in names}
    ok = {c: (t[c] == t.true_start).to_numpy() for c in names}
    rng = np.random.default_rng(seed)
    f1b = {c: [] for c in names}
    pb = {c: [] for c in names}  # P and R s.d., the same resamples as F1's
    rb = {c: [] for c in names}
    for lo in range(0, nboot, 1000):
        ix = rng.integers(0, n, size=(min(1000, nboot - lo), n))
        for c in names:
            kk, mm = ok[c][ix].sum(1), called[c][ix].sum(1)
            f1b[c].append(2 * kk / (mm + n))
            pb[c].append(kk / mm)
            rb[c].append(kk / n)
    out = {}
    for c in names:
        k, m = int(ok[c].sum()), int(called[c].sum())
        out[c] = {"n_resolved": n, "called": m, "correct": k, "P": k / m, "R": k / n, "F1": 2 * k / (m + n),
                  "F1_boot_se": float(np.concatenate(f1b[c]).std(ddof=1)), "n_boot": nboot, "seed": seed,
                  "P_boot_se": float(np.concatenate(pb[c]).std(ddof=1)),
                  "R_boot_se": float(np.concatenate(rb[c]).std(ddof=1))}
    return out


def key(strand, start, stop):
    """(strand, stopc) -> start, with stopc as in build_truth.py: the 3'-most base on '+', the lowest on '-'."""
    return (strand, stop), start


def load_calls(name):
    out = {}
    with gzip.open(os.path.join(D, "calls", f"{name}.tsv.gz"), "rt") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            k, v = key(r["strand"], int(r["start"]), int(r["stop"]))
            out[k] = v
    return out


def load_refseq():
    out = {}
    for line in open(os.path.join(SRC, "ref", "genomic.gff")):
        if line.startswith("#"):
            continue
        q = line.rstrip("\n").split("\t")
        if len(q) < 9 or q[2] != "CDS" or q[0] != CONTIG:
            continue
        at = dict(kv.split("=", 1) for kv in q[8].split(";") if "=" in kv)
        if at.get("pseudo") == "true":
            continue
        lo, hi, st = int(q[3]), int(q[4]), q[6]
        out[(st, hi if st == "+" else lo)] = lo if st == "+" else hi
    return out


def acc(n, k):
    return {"n": n, "correct": k, "accuracy": round(k / n, 5) if n else None}


def err_counts(t, col):
    """wrong / truncating / over-extending calls among the stops called by `col`."""
    s = t[t[col].notna()]
    wrong = s[s[col] != s.true_start]
    short = ((wrong.strand == "+") & (wrong[col] > wrong.true_start)) | \
            ((wrong.strand == "-") & (wrong[col] < wrong.true_start))
    lost = (wrong[col] - wrong.true_start).abs()[short].sum() // 3
    added = (wrong[col] - wrong.true_start).abs()[~short].sum() // 3
    return {"wrong": int(len(wrong)), "too_short": int(short.sum()), "too_long": int((~short).sum()),
            "residues_lost": int(lost), "residues_added": int(added)}


def paired(t, a, b):
    s = t[t[a].notna() & t[b].notna()]
    ok_a, ok_b = s[a] == s.true_start, s[b] == s.true_start
    n10, n01 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return s, {"n": int(len(s)), f"{a}_correct": int(ok_a.sum()), f"{b}_correct": int(ok_b.sum()),
               f"{a}_accuracy": round(float(ok_a.mean()), 5), f"{b}_accuracy": round(float(ok_b.mean()), 5),
               "lead_points": round(100 * float(ok_a.mean() - ok_b.mean()), 3),
               "dgf_only_correct": n10, "baseline_only_correct": n01, "mcnemar_exact_p": float(p)}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def strata(s, a, b):
    out = {"by_codon": {}, "by_length_aa": {}}
    for c in ("ATG", "GTG", "TTG"):
        x = s[s.codon == c]
        out["by_codon"][c] = {"n": int(len(x)), a: round(float((x[a] == x.true_start).mean()), 5) if len(x) else None,
                              b: round(float((x[b] == x.true_start).mean()), 5) if len(x) else None}
    for lab, lo, hi in LEN_BINS:
        x = s[(s.protein_aa >= lo) & (s.protein_aa <= hi)]
        out["by_length_aa"][lab] = {"n": int(len(x)),
                                    a: round(float((x[a] == x.true_start).mean()), 5) if len(x) else None,
                                    b: round(float((x[b] == x.true_start).mean()), 5) if len(x) else None}
    return out


def training_status():
    rows = list(csv.DictReader(open(os.path.join(PAPER, "manifests", "training_genomes.csv"))))
    gen = {r["genus"].lower() for r in rows}
    hits = [r for r in rows if "escherichia" in (r["organism"] + r["genus"]).lower()
            or r["organism"].split()[1:2] == ["coli"] or r["accession"] in ("GCF_000005845.2", "GCF_000750555.1")]
    shig = [r["accession"] + " " + r["organism"] + " (" + r["source_dirs"] + ")" for r in rows if r["genus"] == "shigella"]
    return {"manifest": "manifests/training_genomes.csv (1,204 genomes, superset of the 684-genome corpus) and "
                        "training_genera.csv; the 132-genome table-4/25 slice is Mollicutes / Gracilibacteria only",
            "escherichia_is_training_genus": "escherichia" in gen,
            "escherichia_or_coli_genomes_in_manifest": [r["accession"] + " " + r["organism"] for r in hits],
            "shigella_genomes_in_manifest": shig,
            "enterobacteriaceae_genera_in_manifest": sorted(g for g in gen if g in
                                                            {"citrobacter", "enterobacter", "klebsiella", "shigella",
                                                             "salmonella", "escherichia"}),
            "escherichia_in_training": "escherichia" in gen,
            "shigella_in_union": bool(shig),
            "shigella_in_corpus": any("ncbi_train_v3" in s.split("(")[1] for s in shig),
            "k12_in_genus_panel": any(r["accession"] == "GCF_000005845.2" for r in
                                      csv.DictReader(open(os.path.join(PAPER, "manifests",
                                                                       "test_genus_disjoint_100.csv")))),
            "note": "Escherichia is absent from the 1,204-genome training union; E. coli K-12 MG1655 "
                    "(GCF_000005845.2) and O157:H7 Sakai are members of the genus-disjoint TEST panel. Shigella "
                    "sonnei GCF_002950395.1 (~98% ANI to E. coli) is in the union (ncbi_train_v5 only) but not in "
                    "the training corpus (ncbi_train_v3, 684 FASTA files; 0 Shigella). BW25113 is a K-12 derivative, "
                    "so the Ribo-RET genome is the same strain lineage as the panel's K-12 genome (see "
                    "k12_site_overlap)."}


def k12_site_overlap(t):
    """How many resolved sites' genes occur verbatim in the genus panel's E. coli K-12 MG1655 genome: the 60-nt
    window [-30, +30) around the true start (gene orientation) found on either strand of MG1655."""
    from build_truth import read_fasta, rc  # noqa: E402

    g = read_fasta(os.path.join(SRC, "ref", "genomic.fna"))[CONTIG].upper()
    k12f = os.path.join(PAPER, "data", "heldout_g100", "genomes", "escherichia_coli_k_12.fasta")
    k = "|".join(read_fasta(k12f).values()).upper()
    k = k + "|" + rc(k)
    hit = 0
    for s, st in zip(t.strand, t.true_start):
        w = g[st - 31:st + 29] if s == "+" else rc(g[st - 30:st + 30])
        hit += w in k
    return {"k12_genome": os.path.relpath(k12f, PAPER), "window_nt": 60, "n_sites": int(len(t)),
            "n_window_found_in_k12": int(hit)}


def main():
    info = json.load(open(os.path.join(D, "inputs.json")))
    df = info["definition"]
    allrows = pd.read_csv(os.path.join(D, "truth_candidates.tsv.gz"), sep="\t")
    calls = {n: load_calls(n) for n in [REF, *BASELINES, "DGF_network_argmax"]}
    calls["RefSeq"] = load_refseq()
    calls.update({n: load_calls(n) for n in VARIANTS})

    def table(min_reads, dom):
        t = allrows[(allrows.best_reads >= min_reads) & (allrows.best_reads / allrows.total_reads >= dom)].copy()
        for n, c in calls.items():
            t[n] = [c.get((s, p)) for s, p in zip(t.strand, t.stop)]
        return t

    t = table(df["headline_min_reads"], df["headline_dominance"])
    names = [REF, *BASELINES, *EXTRA]
    callers_all = [REF, *BASELINES]
    common = t.dropna(subset=callers_all)
    res = {"description": "Start-codon accuracy against Ribo-RET experimental initiation sites, E. coli BW25113 "
                          "(score_tis.py)",
           "truth": {"n_resolved": int(len(t)), **{k: info[k] for k in ("n_stops_multi_candidate", "n_resolved_grid",
                                                                           "ret_psites_total")}, "definition": df},
           "labels": LABEL, "callers": {}}
    pvals = []
    for n in names:
        own = t[t[n].notna()]
        e = {"own": {**acc(int(len(own)), int((own[n] == own.true_start).sum())), **err_counts(t, n)},
             "common_all_callers": acc(int(len(common)), int((common[n] == common.true_start).sum()))}
        cc = common[common[n].notna()]
        if len(cc) < len(common):  # RefSeq misses some common stops: also score the ones it calls
            e["common_called"] = acc(int(len(cc)), int((cc[n] == cc.true_start).sum()))
        if n != REF:
            s, pr = paired(t, REF, n)
            e["paired_vs_DGF"] = {**pr, "errors_DGF": err_counts(s, REF), "errors_caller": err_counts(s, n),
                                  **strata(s, REF, n)}
            if n in BASELINES:
                pvals.append(pr["mcnemar_exact_p"])
        res["callers"][n] = e
    for n, ph in zip(BASELINES, holm(pvals)):
        res["callers"][n]["paired_vs_DGF"]["holm_p"] = ph
    res["callers"][REF].update(strata(t[t[REF].notna()].assign(_x=t[REF]), REF, "_x"))
    for n, v in start_prf(t, names).items():  # start P / R / F1 over all resolved stops
        res["callers"][n]["start_prf_all_resolved"] = v
    res["no_refseq_gene"] = {"n": int(t["RefSeq"].isna().sum()),
                             "called_by": {c: int(t.loc[t["RefSeq"].isna(), c].notna().sum()) for c in [REF, *BASELINES]}}
    res["common_all_callers_n"] = int(len(common))
    grid = {}
    for m in info["definition"]["grid_min_reads"]:
        for d in info["definition"]["grid_dominance"]:
            tg = table(m, d)
            grid[f"{m}_{d}"] = {n: paired(tg, REF, n)[1] for n in BASELINES}
    res["threshold_grid"] = grid
    res["grid_summary"] = {n: {"min_lead_points": min(g[n]["lead_points"] for g in grid.values()),
                               "max_lead_points": max(g[n]["lead_points"] for g in grid.values()),
                               "n_points_dgf_ahead": sum(g[n]["lead_points"] > 0 for g in grid.values()),
                               "n_points_p_lt_0.05": sum(g[n]["mcnemar_exact_p"] < 0.05 for g in grid.values())}
                           for n in BASELINES}
    res["training_status"] = training_status()
    res["training_status"]["k12_site_overlap"] = k12_site_overlap(t)
    json.dump(res, open(os.path.join(D, "tis_ribo_ret.json"), "w"), indent=1)
    cols = ["strand", "stop", "true_start", "codon", "n_cand", "best_reads", "total_reads", "protein_aa", *names]
    t[cols].to_csv(os.path.join(D, "tis_sites.tsv"), sep="\t", index=False, float_format="%.0f")
    for n in names:
        e = res["callers"][n]
        pv = e.get("paired_vs_DGF", {})
        print(f"{n:24s} own {e['own']['correct']}/{e['own']['n']} {e['own']['accuracy']}  "
              f"pair n={pv.get('n')} DGF={pv.get('DGF_accuracy')} it={pv.get(n + '_accuracy')} "
              f"b/c={pv.get('dgf_only_correct')}/{pv.get('baseline_only_correct')} p={pv.get('mcnemar_exact_p')} "
              f"holm={pv.get('holm_p')} short={e['own']['too_short']}")


if __name__ == "__main__":
    main()
