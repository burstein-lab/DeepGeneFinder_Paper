#!/usr/bin/env python
"""Source Data sheet builders: one .xlsx per workbook, one sheet per panel plus a README sheet.

Reads committed result JSONs / manifests only (no producer is re-run). make_source_data_short.py imports this module
and regroups and renames the sheets into the paper's numbering: function and workbook names here are internal, while
comments and sheet descriptions use the paper's numbering.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import pandas as pd

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
D = os.path.join(PAPER_ROOT, "data")
G = os.path.join(D, "heldout_g100", "out")
SP = os.path.join(D, "species_out")
# CAMI II accuracy subset (= code/cami/build_tables.PAPER_SUBSET): species and genus absent from training
CAMI_SUBSET = "novel_genus"
# set by make_source_data_short.py: use runtime_short.json, megahit_p2_short.json and the max-thread runs
SHORT_TIMING = False


def rt_name():
    return "runtime_short.json" if SHORT_TIMING else "runtime.json"
OUT = os.path.join(PAPER_ROOT, "paper", "source_data")  # replaced by make_source_data_short.py (M.OUT)
LABEL = {"DGF cl1": "DGF", "GeneMarkS2": "GeneMarkS-2", "Prodigal single": "Prodigal (single)",
         "Prodigal meta": "Prodigal (meta)", "MetaGeneMark2": "MetaGeneMark-2", "GeneLM": "GeneLM",
         "FragGeneScan": "FragGeneScan", "Balrog": "Balrog", "Glimmer3": "Glimmer3"}
ORDER = list(LABEL)


def J(*p):
    path = os.path.join(*p)
    return json.load(open(path)) if os.path.exists(path) else None


def manifest(name):
    with open(os.path.join(PAPER_ROOT, "manifests", name)) as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def write(fname, sheets, readme):
    """sheets: [(sheet name, DataFrame, description, source)]"""
    os.makedirs(OUT, exist_ok=True)
    rows = [{"sheet": n, "contents": d, "source (this repository)": s} for n, _df, d, s in sheets]
    rows += [{"sheet": "", "contents": line, "source (this repository)": ""} for line in readme]
    path = os.path.join(OUT, fname)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(rows).to_excel(xw, sheet_name="README", index=False)
        for n, df, _d, _s in sheets:
            df.to_excel(xw, sheet_name=n[:31], index=False)
    print(f"wrote {os.path.relpath(path, PAPER_ROOT)} ({len(sheets)} sheets)")


def per_genome_frame():
    """Genus panel, per genome x caller: RefSeq TP/FP/FN/P/R/F1 and curated-start detected/exact/total/F1."""
    fd = J(G, "figure_data.json")
    man = manifest("test_genus_disjoint_100.csv")
    rows = []
    for m in ORDER:
        for g, rec in sorted(fd.get(m, {}).items()):
            if g not in man:
                continue
            tp, fp, fn = rec["refseq"]
            det, exact, tot = rec["sp"]
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            sp_p = exact / det if det else 0.0
            sp_r = exact / tot if tot else 0.0
            rows.append(dict(genome=g, accession=man[g]["accession"], genus=man[g]["genus"],
                             organism=man[g]["organism"], caller=LABEL[m], refseq_TP=tp, refseq_FP=fp, refseq_FN=fn,
                             refseq_P=round(p, 4), refseq_R=round(r, 4), refseq_F1=rec["refseq_f1"],
                             start_detected=det, start_exact=exact, start_curated=tot,
                             start_P=round(sp_p, 4), start_R=round(sp_r, 4),
                             start_F1=round(2 * sp_p * sp_r / (sp_p + sp_r), 4) if sp_p + sp_r else 0.0))
    return pd.DataFrame(rows)


def fig3_speed():  # Fig. 2: accuracy vs throughput on the CAMI II MEGAHIT assembly
    fig2_json = "megahit_p2_short.json" if SHORT_TIMING else "megahit_p2.json"
    fig2 = J(PAPER_ROOT, "paper", "figures", fig2_json) or {}
    write("SourceData_Fig2.xlsx",
          [("a_b", pd.DataFrame([dict(point=k, **v) for k, v in fig2.items() if k != "sources" and isinstance(v, dict)]),
            "a: P2 F1 on the MEGAHIT contigs of genera absent from training (Table 3) vs throughput on the whole "
            "assembly (Mbp/s = input bp / process wall time of Table 3; for the released model and the speed "
            "variants without their one-time start-up, as in Table 3), every caller, the released model and three "
            "speed variants "
            "(engine calls); b: P2 precision and recall on the same contigs",
            f"paper/figures/{fig2_json} (from data/cami/cami_p012.json, {rt_name()}, variants/)")],
          [])


def cami_by_length(tag, with_all=False):
    """Per stratum x caller x protocol (P1, P2): P, R, F1 (95% CI), contigs; with_all adds the 'all' stratum."""
    cj = J(D, "cami", "cami_p012.json")
    st, fig_only = cj["sets"][f"{tag}_{CAMI_SUBSET}"], set(cj.get("figure_only", []))
    rows = []
    for s_, rec in st.items():
        if s_ == "all" and not with_all:
            continue
        for c, v in rec["callers"].items():
            if "partial off" in c or (with_all and c in fig_only):
                continue
            for p in ("P1", "P2"):
                if p in v:
                    rows.append(dict(stratum=s_, n_contigs=rec.get("n_contigs"), caller=c, protocol=p,
                                     P=v[p].get("P"), R=v[p].get("R"), F1=v[p].get("F1"),
                                     **({"F1_ci95": v[p].get("F1_ci")} if with_all else {})))
    return pd.DataFrame(rows)


def variant_timing():
    """Table 3's speed-variant rows: their max-thread runs' timing and resources."""
    import numpy as np
    out = {}
    for t in ("gsa", "megahit"):
        for v in ("c048", "c016w24", "c004w16"):
            m = json.loads(str(np.load(os.path.join(D, "cami", "maxthreads", "variants", "calls", t,
                                                    f"dgf_cpp_lean_cl1_edge_fast_{v}_v3.npz"))["meta"]))
            stem = f"lean_cl1_edge_fast_{v}"
            sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
            import dgf_startup  # Table 3's DGF throughput leaves out its one-time start-up
            su = dgf_startup.startup_s(stem)
            out.setdefault(t, {})[stem] = dict(
                seconds=m["seconds"], seconds_without_startup=m["seconds"] - su, startup_s=round(su, 4),
                mbp_per_s=m["input"]["bp"] / 1e6 / (m["seconds"] - su), threads=m["threads"],
                cpu_percent_median=m["timing"]["cpu_percent_median"],
                cpus_in_use_mean=m["timing"]["cpu_percent_median"] / 100,
                peak_rss_mb=max(m["rss_mb"], m["tree_rss_peak_mb"]),
                gpu_mem_peak_mb=dgf_startup.gpu_peak_mib(stem, t),  # sampled every 20 ms (measure_gpu_memory.py)
                gpu_mem_peak_mb_1s_sampling=max((r.get("gpu_mem_tree_peak_mb") or 0) for r in m["timing"]["runs"]),
                n_reps=m["timing"]["n_reps"])
    return out


def runtime_shown():
    """The CAMI runtime JSON as the tables show it: DGF with partial genes on only, F1 under P1 / P2 only."""
    rt = J(D, "cami", rt_name())
    rt["sets"] = {t: {k: v for k, v in S_.items() if k != "DGF v0"} for t, S_ in rt["sets"].items()}
    rows = {}
    for k, v in rt["rows"].items():
        if k == "DGF v0":
            continue
        v = dict(v)
        if v.get("F1_all"):
            v["F1_all"] = {t: {p: x[p] for p in ("P1", "P2")} for t, x in v["F1_all"].items()}
        rows[k] = v
    rt["rows"] = rows
    return rt


def paired_stats(ref):
    """Genus-panel paired DGF - baseline statistics and macro-F1 CIs for ref 'RefSeq' or 'Verified starts'."""
    boot = J(G, "bootstrap_ci_g100.json")
    rows = [dict(reference=ref, baseline=LABEL.get(r["rival"], r["rival"]), **{k: v for k, v in r.items() if k != "rival"})
            for r in boot["paired"][ref]["comparisons"]]
    src = "data/heldout_g100/out/bootstrap_ci_g100.json"
    return [("paired_tests", pd.DataFrame(rows).astype(str),
             "DGF - baseline per-genome F1 difference: mean, 95% paired bootstrap CI, two-sided Wilcoxon P (raw and Holm "
             "within this reference over the eight baselines), genomes DGF leads / decided", src),
            ("macro_F1_CI", flat({ref: boot["macro"][ref]}), "Macro-F1 with 95% percentile bootstrap CI over genomes "
             "per caller against this reference (10,000 resamples, seed 0)", src)]


def variants_per_genome():
    """Speed-variant rows of Extended Data Table 2: per genome x variant, RefSeq TP/FP/FN and F1 (figure_data.json)."""
    fd = J(G, "figure_data.json")
    man = manifest("test_genus_disjoint_100.csv")
    keys = ["DGF_cl1_edge_gbm"] + [f"DGF_cl1_edge_fast_{v}_gbm" for v in
                                   ("c048", "c032", "c008w24", "c016w24", "c008w12", "c004w16")]
    return pd.DataFrame([dict(variant=k, genome=g, TP=r["refseq"][0], FP=r["refseq"][1], FN=r["refseq"][2],
                              F1=r["refseq_f1"]) for k in keys for g, r in sorted(fd.get(k, {}).items()) if g in man])


def edtable1_refseq(pg):  # Extended Data Table 2 (RefSeq) + Extended Data Fig. 2 (PR curves)
    write("SourceData_EDFig1.xlsx",
          [("RefSeq_per_genome", pg[[c for c in pg.columns if not c.startswith("start_")]],
            "Genus-disjoint panel, per genome x caller: exact-match TP/FP/FN, P, R, F1 vs RefSeq",
            "data/heldout_g100/out/figure_data.json; manifests/test_genus_disjoint_100.csv")] + paired_stats("RefSeq")
          + [("variants_per_genome", variants_per_genome(), "Speed variants (re-ranker on), per genome: RefSeq "
              "TP/FP/FN and F1, from which the table's P, R, micro- and macro-F1 are computed",
              "data/heldout_g100/out/figure_data.json"),
             ("variants_F1", flat({k: v for k, v in J(G, "reranker_all_g100.json").items()
                                   if k.startswith("lean_cl1_edge")}),  # the released model + its presets only
              "Speed variants, summary micro- and macro-F1 (gb = re-ranker on, as in the table; no = off)",
              "data/heldout_g100/out/reranker_all_g100.json"),
             ("b_pr_curves", pr_points(), "PR curve points (<= 500 per curve) and PR-AUC per caller against RefSeq, "
              "exactly as drawn", "fig_pr_supp.py inputs: data/heldout_g100/out/{roc,bench100,genelm_full}.json")],
          ["Micro-F1 pools TP/FP/FN over genomes; macro-F1 is the mean of per-genome F1.",
           "Bootstrap: data/heldout_g100/out/bootstrap_ci_g100.json (10,000 resamples, seed 0).",
           "Speed variants: s.d. of their micro-F1 over bootstrap resamples of genomes in "
           "data/heldout_g100/out/micro_sd_g100.json."])


def table1_curated(pg):  # Table 1 (curated starts + speed variants) and Table 2 (E. coli: EcoCyc, Ribo-RET)
    eco = J(SP, "ecocyc.json") or {}
    k12 = _k12_counts_se(eco)
    erows = [dict(caller=LABEL.get(k, k), P=v["P"], R=v["R"], F1=v["F1"], TP=k12[k][0], FP=k12[k][1], FN=k12[k][2],
                  F1_bootstrap_sd=round(k12[k][3], 4)) for k, v in eco.items() if k in k12]
    fd, man = J(G, "figure_data.json"), manifest("test_genus_disjoint_100.csv")
    vrows = [dict(variant=k, genome=g, start_detected=r["sp"][0], start_exact=r["sp"][1], start_curated=r["sp"][2])
             for k in ["DGF_cl1_edge_gbm"] + [f"DGF_cl1_edge_fast_{v}_gbm" for v in
                                              ("c048", "c032", "c008w24", "c016w24", "c008w12", "c004w16")]
             for g, r in sorted(fd.get(k, {}).items()) if g in man and r.get("sp")]
    write("SourceData_Table2.xlsx",
          [("table_values", whole_genome_block(), "The callers' rows of the table: curated-start P (exact / detected), "
            "R (exact / curated) and micro-F1 +- s.d. over bootstrap resamples of the genus-disjoint panel's genomes "
            "(re-ranker on); "
            "macro-F1 = mean of start_F1 over the genomes in curated_starts_per_genome",
            "data/heldout_g100/out/sp_panel_g100.json, micro_sd_g100.json"),
           ("curated_starts_per_genome",
            pg[["genome", "accession", "genus", "caller", "start_detected", "start_exact", "start_curated",
                "start_P", "start_R", "start_F1"]],
            "Per genome x caller: curated starts whose stop the caller calls (detected), with the exact start "
            "(exact), and in total (curated); macro-F1 = mean of start_F1 over the genomes",
            "data/heldout_g100/out/figure_data.json (sp)"),
           ("variants_per_genome", pd.DataFrame(vrows), "Speed-variant rows (re-ranker on): per genome x variant, "
            "curated starts detected / exact / total", "data/heldout_g100/out/figure_data.json (sp)")]
          + paired_stats("Verified starts"), [])
    write("SourceData_Table1.xlsx",  # Table 2
          [("EcoCyc_Ecoli_K12", pd.DataFrame(erows), "E. coli K-12 MG1655 curated (EcoCyc cross-referenced) record, "
            "gene-level exact match per caller; TP/FP/FN and the s.d. of F1 over bootstrap resamples of genes (10,000 resamples, "
            "seed 0) as in the table", "data/species_out/ecocyc.json"),
           ("Ribo_RET_BW25113", pd.DataFrame([dict(caller=k, exact_common_pct=100 * (v.get("common_called")
                                                                                       or v["common_all_callers"])["accuracy"],
                                                   n_scored=(v.get("common_called") or v["common_all_callers"])["n"],
                                                   dgf_only_correct=(v.get("paired_vs_DGF") or {}).get("dgf_only_correct"),
                                                   caller_only_correct=(v.get("paired_vs_DGF") or {}).get(
                                                       "baseline_only_correct"),
                                                   n_both_call=(v.get("paired_vs_DGF") or {}).get("n"),
                                                   holm_p=(v.get("paired_vs_DGF") or {}).get("holm_p"),
                                                   mcnemar_p_unadjusted=(v.get("paired_vs_DGF") or {}).get("mcnemar_exact_p"),
                                                   **{f"start_{q.replace('_se', '_sd')}_all_resolved":
                                                      v["start_prf_all_resolved"][q]
                                                      for q in ("called", "correct", "P", "R", "F1", "F1_boot_se")})
                                              for k, v in J(D, "ribo_ret", "tis_ribo_ret.json")["callers"].items()
                                              if v.get("common_all_callers") and k not in RIBO_RET_NOT_CALLERS]),
            "Ribo-RET (E. coli BW25113): start P / R / F1 (F1 +- s.d. over 10,000 bootstrap resamples of stops) over all "
            "resolved stops (the table's columns); exact starts on the stops every caller calls (exact_common_pct, "
            "n_scored; the speed variants and RefSeq: on those of these stops they call), the stops where only DGF / "
            "only the caller is right among those both call, and the McNemar P "
            "vs DGF (Holm-adjusted over the eight baselines); full results: "
            "the sheets below", "data/ribo_ret/tis_ribo_ret.json")] + ribo_ret_sheets(), [])



def whole_genome_block():
    """Table 1's callers' rows (micro), as make_paper_genus.py writes tab_verified_starts_short.tex."""
    sm = J(G, "sp_panel_g100.json")["start_metrics"]
    msd = J(G, "micro_sd_g100.json")["micro_sd"]["verified"]
    return pd.DataFrame([dict(caller=LABEL.get(k, k), start_P=sm[k]["start_acc_micro"],
                              start_R=sm[k]["exact_recall_micro"], start_F1_micro=sm[k]["start_F1_micro"],
                              start_F1_bootstrap_sd=msd.get(k, {}).get("sd")) for k in ORDER])


def _k12_counts_se(eco, nboot=10000, seed=0):
    """{caller: (TP, FP, FN, s.d. of F1 over bootstrap resamples of genes)} from ecocyc.json."""
    import numpy as np
    n, out = eco["n_gt"], {}
    for m, v in eco.items():
        if not (isinstance(v, dict) and "F1" in v):
            continue
        tp = round(v["R"] * n)
        npred = round(tp / v["P"])
        fp, fn = npred - tp, n - tp
        d = np.random.default_rng(seed).multinomial(tp + fp + fn, np.array([tp, fp, fn]) / (tp + fp + fn), size=nboot)
        out[m] = (tp, fp, fn, float((2 * d[:, 0] / (2 * d[:, 0] + d[:, 1] + d[:, 2])).std(ddof=1)))
    return out


# tis_ribo_ret.json also scores RefSeq: a reference, not a caller
RIBO_RET_NOT_CALLERS = ("RefSeq",)


def ribo_ret_sheets():  # Source Data of the Ribo-RET block of Table 2
    """The full Ribo-RET results: per-caller statistics, paired comparison with DGF, threshold grid, per-site table."""
    rr = J(D, "ribo_ret", "tis_ribo_ret.json")
    if not rr:
        return []
    full = []
    for k, v in rr["callers"].items():
        if k in RIBO_RET_NOT_CALLERS:
            continue
        pv = v.get("paired_vs_DGF") or {}
        r = dict(caller=rr["labels"].get(k, k), called=v["own"]["n"], own_accuracy=v["own"]["accuracy"],
                 common_accuracy=(v.get("common_called") or v["common_all_callers"])["accuracy"],
                 common_n=(v.get("common_called") or v["common_all_callers"])["n"],
                 too_short=v["own"]["too_short"], too_long=v["own"]["too_long"],
                 residues_lost=v["own"]["residues_lost"])
        if pv:
            r.update(paired_n=pv["n"], dgf_only_correct=pv["dgf_only_correct"],
                     caller_only_correct=pv["baseline_only_correct"], mcnemar_p=pv["mcnemar_exact_p"],
                     holm_p=pv.get("holm_p"), paired_dgf_accuracy=pv["DGF_accuracy"],
                     paired_caller_accuracy=pv[f"{k}_accuracy"],
                     truncated_dgf=pv["errors_DGF"]["too_short"], truncated_caller=pv["errors_caller"]["too_short"],
                     **{f"{grp}_{lab}_{who}": pv[grp][lab][key] for grp in ("by_codon", "by_length_aa")
                        for lab in pv[grp] for who, key in (("n", "n"), ("dgf", "DGF"), ("caller", k))})
        full.append(r)
    grid = [dict(setting=g, caller=rr["labels"].get(k, k), **x) for g, by in rr["threshold_grid"].items()
            for k, x in by.items()]
    out = [("ribo_ret_full", pd.DataFrame(full), "Per caller: resolved stops called, accuracy (own calls; common set = "
            "stops every caller calls), errors, and the paired comparison with DGF on the "
            "stops both call (exact McNemar; Holm over the eight baselines), with TTG / length strata and truncating "
            "errors", "data/ribo_ret/tis_ribo_ret.json -> callers"),
           ("ribo_ret_threshold_grid", pd.DataFrame(grid), "Paired comparison with DGF at every read x dominance "
            "threshold setting (setting = min reads _ dominance)", "data/ribo_ret/tis_ribo_ret.json -> threshold_grid"),
           ("ribo_ret_grid_summary", flat(rr["grid_summary"]), "Per baseline over the 9 settings: min / max lead of "
            "DGF (points), settings with DGF ahead and with P < 0.05", "data/ribo_ret/tis_ribo_ret.json -> grid_summary")]
    sites = os.path.join(D, "ribo_ret", "tis_sites.tsv")
    if os.path.exists(sites):
        out.append(("ribo_ret_sites", pd.read_csv(sites, sep="\t").drop(columns=list(RIBO_RET_NOT_CALLERS), errors="ignore"),
                    "Per resolved initiation site: truth and each caller's start", "data/ribo_ret/tis_sites.tsv"))
    return out


def fig4_mechanism():  # Fig. 3 (a, b) and Extended Data Fig. 6 (a, b)
    oc = J(SP, "interp_controls.json")
    dv = oc["development"]
    t = dv["occlusion_trained"]
    M = J(SP, "interp_mechanisms.json")
    src = "data/species_out/interp_mechanisms.json"
    c = M["c_start_occlusion"]
    up = pd.DataFrame({"position_bp": dv["occlusion_window_bp"], "window": "upstream",
                       "trained_mean_drop": t["mean_drop"], "trained_ci95_lo": t["ci_lo"], "trained_ci95_hi": t["ci_hi"],
                       "trained_mean_abs_change": t["mean_abs_delta"]})
    for seed, r in sorted(dv["occlusion_random"].items()):
        up[f"random_{seed}_mean_abs_change"] = r["mean_abs_delta"]
    stw = pd.DataFrame({"position_bp": c["positions_bp"], "window": "start (and the upstream encoder's halo)",
                        "trained_mean_drop": c["trained"]["mean_drop"], "trained_ci95_lo": c["trained"]["ci_lo"],
                        "trained_ci95_hi": c["trained"]["ci_hi"], "trained_mean_abs_change": c["trained"]["mean_abs_delta"]})
    for seed, r in sorted(c["random"].items()):
        stw[f"random_{seed}_mean_abs_change"] = r["mean_abs_delta"]
    a = pd.concat([up, stw], ignore_index=True)
    b = M["b_sd_spacing"]
    nat = b["native"]
    bt = pd.DataFrame({"spacer_nt": b["spacers"]})
    for k in ("AGGAGG", "scrambled", "pyrimidine", "GGAGG", "AGGA"):
        for f in ("dlogodds", "dlogodds_ci_lo", "dlogodds_ci_hi"):
            bt[f"{k}_{f}"] = nat[k][f]
    for f in ("GGAGG_per_1000_true", "GGAGG_per_1000_decoy"):
        bt[f"natural_{f}"] = b["natural"][f]
    bt["natural_GGAGG_excess_per_1000"] = bt["natural_GGAGG_per_1000_true"] - bt["natural_GGAGG_per_1000_decoy"]
    write("SourceData_Fig3.xlsx", [
        ("a", a, "Occlusion, -90..+62 bp (development set, 4,000 true starts): mean drop in coding probability with "
         "95% bootstrap CI (plotted), mean |change|, and the mean |change| of the randomly initialised networks "
         "(a control; not discussed in the text)", "data/species_out/interp_controls.json -> development; " + src +
         " -> c_start_occlusion"),
        ("b", bt, "Change in coding log-odds after implanting each motif at spacer d (3,000 SD-free true genes; 95% "
         "bootstrap CI; AGGAGG, scrambled = mean of three permutations and pyrimidine = CCTCCT are plotted, GGAGG "
         "and AGGA are its parts) and natural GGAGG per 1,000 true / non-gene candidates (top strip: their "
         "difference)", src + " -> b_sd_spacing")], [])
    g = M["g_codon_by_sd"]
    gi = g["interaction"]
    ga = pd.DataFrame([dict(start_codon=k, spacer_nt=gi["spacer"],
                            logodds_without=v["without"]["mean"], without_ci95_lo=v["without"]["ci"][0],
                            without_ci95_hi=v["without"]["ci"][1], logodds_with_AGGAGG=v["with"]["mean"],
                            with_ci95_lo=v["with"]["ci"][0], with_ci95_hi=v["with"]["ci"][1],
                            gain=v["gain"]["mean"], gain_ci95_lo=v["gain"]["ci"][0], gain_ci95_hi=v["gain"]["ci"][1],
                            p_without=v["p_without"], p_with=v["p_with"],
                            gain_minus_ATG=g["gain_minus_ATG"].get(k, {}).get("diff"),
                            gain_minus_ATG_ci95_lo=(g["gain_minus_ATG"].get(k, {}).get("ci") or [None, None])[0],
                            gain_minus_ATG_ci95_hi=(g["gain_minus_ATG"].get(k, {}).get("ci") or [None, None])[1])
                       for k, v in gi["codons"].items()])
    gs_ = pd.DataFrame({"spacer_nt": g["spacers"]})
    for k, v in g["codons"].items():
        for f in ("gain", "gain_ci_lo", "gain_ci_hi"):
            gs_[f"{k}_{f}"] = v[f]
    e = M["e_lineage"]
    et = pd.DataFrame({"position_bp": e["window_bp"]})
    for p in e["phyla"]:
        a_ = e["by_phylum"][p]["all"]
        for f in ("mean_drop", "ci_lo", "ci_hi"):
            et[f"{p}_{f}"] = a_[f]
        et[f"{p}_n_windows"] = a_["n_windows"]
        et[f"{p}_n_genomes"] = a_["n_genomes"]
    rows = {r["genome"]: r for r in e["per_genome"]}
    pgt = pd.DataFrame([dict(phylum=p, genome=gn, sd_zone_share_of_drop=sh, true_genes_with_SD=rows[gn]["sd_share_true"])
                        for p in e["phyla"] for gn, sh in e["by_phylum"][p]["per_genome_sd_zone_share"].items()])
    write("SourceData_EDFig3.xlsx", [
        ("a", ga, "Start codon x motif (the 3,000 SD-free genes of Fig. 3b): coding log-odds without / with AGGAGG "
         "at ATG's best spacer, the gain, and the paired gain difference from ATG; 95% bootstrap CI over genes",
         src + " -> g_codon_by_sd.interaction, gain_minus_ATG"),
        ("a_by_spacer", gs_, "Same genes: the gain from AGGAGG at every spacer 1..20, per start codon",
         src + " -> g_codon_by_sd.codons"),
        ("b", et, "Upstream occlusion (mean drop in coding probability) by phylum, genome-bootstrap 95% CI; the "
         "plot pools the other phyla's windows (weights n_windows) and shades their range",
         src + " -> e_lineage.by_phylum"),
        ("b_per_genome", pgt, "Per genome: SD-zone share of the upstream drop and the share of true genes with an SD "
         "(>= 4/6 to AGGAGG)", src + " -> e_lineage")], [])


def pr_points():
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "figures"))
    import _style as S
    import fig_pr_supp as F

    def load(name):
        return J(G, name)
    S.load = load
    src = dict(roc=load("roc.json"), bench=load("bench100.json"), genelm=load("genelm_full.json"))
    rows = []
    for ap, lab, _c, r, p, _d in F._pr_curves(src):  # RefSeq only
        idx = np.unique(np.linspace(0, len(r) - 1, min(500, len(r))).astype(int))
        rows += [dict(reference="RefSeq", caller=lab, PR_AUC=ap, recall=float(r[i]), precision=float(p[i]))
                 for i in idx]
    return pd.DataFrame(rows)


def cut_genes_sheets():
    """Supplementary Table 1 (CAMI II MEGAHIT cut genes): P2 recall per gene class and false partial calls."""
    res = J(D, "cami", "results", f"megahit_{CAMI_SUBSET}.json")["strata"]
    cj = J(D, "cami", "cami_p012.json")
    shown = [c for c in cj["callers"] if "partial off" not in c
             and c in res["all"]["callers"] and c not in cj.get("figure_only", [])]
    keys = ("n_complete", "n_cut5", "n_cut3", "tp_complete", "tp_cut5", "tp_cut3", "recall_complete", "recall_cut5",
            "recall_cut3", "fp_c", "fp_p5", "fp_p3", "P", "R", "F1")
    rows = [dict(stratum=st, caller=c, **{k: v["callers"][c]["full"]["P2"][k] for k in keys})
            for st, v in res.items() for c in shown if c in v["callers"]]
    ins = [dict(caller=c, inside_bp=b, **x) for c in shown
           for b, x in res["all"]["callers"][c]["full"].get("P2_recall_cut_by_inside_len", {}).items()]
    src = f"data/cami/results/megahit_{CAMI_SUBSET}.json -> strata.<stratum>.callers.<caller>.full"
    return [("cut_genes", pd.DataFrame(rows), "Supplementary Table (CAMI II cut genes): P2 recall per gene class "
             "(complete / 5'-cut / 3'-cut), false complete / 5'-partial / 3'-partial calls, P/R/F1, per caller and "
             "contig-length stratum ('all' = the table)", src + ".P2"),
            ("cut_genes_by_inside_len", pd.DataFrame(ins), "Supplementary Table (CAMI II cut genes): recall on 5'- "
             "(recall5, n5) and 3'-cut genes (recall3, n3) by the gene's length inside the contig, all contigs",
             src + ".P2_recall_cut_by_inside_len")]


def flat(obj):
    return pd.json_normalize(obj, sep=".").T.reset_index().rename(columns={"index": "key", 0: "value"})


def extended():
    """The remaining workbooks: run-time profile, CAMI per stratum, CAMI paired differences, Table 3, cut genes."""
    write("SourceData_EDFig2.xlsx", [("process_profile", flat(J(SP, "runtime_profile.json")), "Process-wall profile by stage, median of five "
                                      "interleaved runs per stage (the figure draws megahit_on: the MEGAHIT assembly, "
                                      "partial genes on)", "data/species_out/runtime_profile.json"),
                                     ("drawn", pd.DataFrame(J(PAPER_ROOT, "paper", "figures", "runtime_ed.json"))
                                      .T.reset_index().rename(columns={"index": "config"}),
                                      "as drawn: % of the process wall per stage (partial genes on), scoring split "
                                      "into score_enc / score_cand / score_prep", "paper/figures/runtime_ed.json"),
                                     ("scoring_split", flat(J(SP, "scoring_split.json")), "upstream encoder vs "
                                      "per-candidate work, every sub-timed run and the medians",
                                      "data/species_out/scoring_split.json")],
          [])  # one panel (partial genes on)
    # (the Ribo-RET sheets: Table 2, written by table1_curated)
    write("SourceData_EDTable1.xlsx", [(f"{t}_{'a' if t == 'gsa' else 'b'}", cami_by_length(t, with_all=True),
                                        f"{t}: P1 / P2 P, R, F1 and 95% CI per contig-length stratum x caller, as in the "
                                        "figure (DGF = partial genes on)", f"data/cami/cami_p012.json -> sets.{t}_{CAMI_SUBSET}")
                                       for t in ("gsa", "megahit")], [])
    # CAMI II paired differences and speed-variant F1, genera absent from training (Table 3)
    write("SourceData_EDTable2.xlsx",
          [("paired_dF1", flat({t: J(D, "cami", "results", f"{t}_novel_genus.json")["strata"]["all"]
                                ["paired_dF1_genome_boot"] for t in ("gsa", "megahit")}),
            "paired DGF - baseline F1 difference with its 95% genome-bootstrap interval",
            "data/cami/results/<set>_novel_genus.json -> strata.all.paired_dF1_genome_boot")]
          # the speed-variant rows: build_tables.genus_variant_rows
          + [("speed_variants", flat({t: {c: {p: dict(P=x["full"][p]["P"], R=x["full"][p]["R"], F1=x["full"][p]["F1"],
                                                      F1_sd=x["ci_genome_boot"][p]["F1_se"]) for p in ("P1", "P2")}
                                          for c, x in J(D, "cami", "variants", "results", f"{t}_novel_genus.json")
                                          ["strata"]["all"]["callers"].items()
                                          if c in [f"DGF lean_cl1_edge_fast_{v} + v3 bundle"
                                                   for v in ("c048", "c016w24", "c004w16")]}
                                      for t in ("gsa", "megahit")}),
              "Speed-variant rows: the C++ engine's calls of the Table 3 variants (partial genes on), P/R/F1 (F1_sd: "
              "s.d. over bootstrap resamples of source genomes) on the same genus-novel contigs",
              "data/cami/variants/results/<set>_novel_genus.json -> strata.all")], [])
    cj = J(D, "cami", "cami_p012.json")
    cami, fig_only = cj["sets"], set(cj.get("figure_only", []))  # figure-only callers are not table rows
    write("SourceData_Table3.xlsx",  # Table 3: genomes of genera absent from training, all contigs
          [(f"{t}_F1", flat({k: {c: {p: dict(x[p], F1_sd=boot[c]["ci_genome_boot"][p]["F1_se"]) for p in ("P1", "P2")}
                                 for c, x in v["callers"].items() if c not in fig_only and "partial off" not in c}
                             for k, v in cami[f"{t}_{CAMI_SUBSET}"].items() if k == "all"}),
            f"{t}: P/R/F1, the 95% bootstrap CI of F1 (F1_ci) and the table's +- (F1_sd: s.d. over 1,000 bootstrap "
            "resamples of source genomes) per caller and protocol, all contigs of the genus-novel source genomes",
            f"data/cami/cami_p012.json -> sets.{t}_{CAMI_SUBSET}.all; F1_sd: data/cami/results/{t}_{CAMI_SUBSET}.json "
            "-> strata.all.callers.<caller>.ci_genome_boot.<protocol>.F1_se (this key holds the s.d.)")
           for t, boot in ((t, J(D, "cami", "results", f"{t}_{CAMI_SUBSET}.json")["strata"]["all"]["callers"])
                           for t in ("gsa", "megahit"))]
          + [("runtime", flat(runtime_shown()), "Process wall time on the whole assembly"
              + (", mean CPUs in use (cpus_in_use_mean = CPU time / wall time), thread setting, peak RAM and peak GPU "
                 "memory" if SHORT_TIMING else ""), f"data/cami/{rt_name()}")]
          + ([("speed_variants_runtime", flat(variant_timing()), "Speed-variant rows: process wall time on the whole "
               "assembly, mean CPUs in use (CPU time / wall time), thread setting, peak RAM and peak GPU memory of "
               "their max-thread runs (partial genes on)",
               "data/cami/maxthreads/variants/calls/<set>/dgf_cpp_<variant>_v3.npz metadata")] if SHORT_TIMING else []),
          [])
    # Extended Data Fig. 6 is written by fig4_mechanism
    write("SourceData_Supplementary.xlsx", cut_genes_sheets(), [])

