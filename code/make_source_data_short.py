#!/usr/bin/env python
"""Source Data of the paper: one .xlsx per display item under paper/source_data_short/, in the paper's numbering.

Most sheets come from make_source_data.py's builders (their write() captured), regrouped and renamed; the rest are
built here. Read-only on data/; writes only paper/source_data_short/.

    python code/make_source_data_short.py
"""
from __future__ import annotations

import json
import os
import re
import shutil

import pandas as pd

import make_source_data as M

OUT = os.path.join(M.PAPER_ROOT, "paper", "source_data_short")
FIG = os.path.join(M.PAPER_ROOT, "paper", "figures")


def capture():
    """Run make_source_data.py's builders; return {workbook: [(sheet, df, description, source)]}."""
    got = {}
    write = M.write
    M.write = lambda fname, sheets, readme: got.__setitem__(fname, list(sheets))
    M.SHORT_TIMING = True  # the paper's CAMI timing: the max-thread re-run
    try:
        pg = M.per_genome_frame()
        M.table1_curated(pg)
        M.fig3_speed()
        M.fig4_mechanism()
        M.edtable1_refseq(pg)
        M.extended()
    finally:
        M.write = write
    return got


# README sheet of every workbook: the internal labels in sheet values and keys
GLOSSARY = [
    "Glossary of internal labels in sheet values and keys:",
    "DGF, DGF cl1, DGF lean_cl1_edge, DGF_cl1_edge_gbm, DeepGeneFinder (released): the released model lean_cl1_edge, "
    "with rescoring (gradient-boosted re-ranker), except in the CAMI II accuracy and run-time values (Table 3, Fig. 2, "
    "Extended Data Figs. 3 and 5e,f, Extended Data Table 3, Supplementary Table 1), which use translation table 11 "
    "without rescoring; the "
    "Extended Data Fig. 4 profile runs the default pipeline, as its caption states.",
    "v3, '+ v3 bundle', DGF v3: partial-gene calling on; v0, 'partial off', DGF v0: partial-gene calling off.",
    "c048, c016w24, c004w16 (DGF c048, DGF_cl1_edge_fast_<variant>_gbm, lean_cl1_edge_fast_<variant>): the speed "
    "variants (encoder width 48, 16, 4; w24 / w16 = upstream window in bp); '_gbm' = with rescoring. c032, c008w24, "
    "c008w12: the other released speed presets (encoder width 32, 8, 8; w24 / w12 = upstream window in bp), in some "
    "per-genome and variant sheets only; the display items do not show them.",
    "gb / no: with / without rescoring.",
    "Verified starts: start sites of curated Swiss-Prot proteins (the paper's curated starts).",
    "DGF_network_argmax: DGF's network alone, best-scoring start per stop (no rescoring, no decoding).",
    "genome_on / megahit_on (_off): run-time profile configurations, input (representative genome / CAMI II MEGAHIT "
    "assembly) with partial genes on (off).",
    "score_enc / score_cand / score_prep: scoring time split into the upstream encoder, per-candidate work and input "
    "preparation.",
    "PAPER_SUBSET (novel_genus): the CAMI II source genomes whose genus is absent from DGF's training catalogue.",
    "'Balrog and GeneLM keep the paper's runs': their CAMI II times come from their first timed runs, not from the "
    "max-thread re-run of the other callers.",
    "Caller keys in column names and keys: Prodigal_single / Prodigal single = Prodigal (single), Prodigal_meta / "
    "Prodigal meta = Prodigal (meta), GeneMarkS2 = GeneMarkS-2, MetaGeneMark2 = MetaGeneMark-2, DGF_c048 / DGF c048 "
    "(and c016w24, c004w16) = the speed variants.",
    "printed_values: the values exactly as the table prints them (rounded), with their +- s.d.; the other sheets hold "
    "the unrounded values and the counts behind them.",
    "Intervals and lists: a 95% confidence interval is given as two numbers (columns <name>_lo / <name>_hi, or keys "
    "<key>.lo / <key>.hi), and any other list of numbers (for example the timed repetitions, seconds_reps) as one "
    "row per value (<key>.1, <key>.2, ...).",
    "Memory: *_mb and *_mib values are MiB (2^20 bytes); the RAM and GPU memory of Extended Data Table 3 and the main "
    "text are GiB (2^30 bytes). GPU memory: gpu_mem_tree_peak_mb, and gpu_mem_peak_mb in speed_variants_runtime, is "
    "the peak of the caller's own processes (the value Extended Data Table 3 prints); gpu_mem_peak_mb in the runtime "
    "sheets is the peak in use by any process during the run, so a caller without GPU use (gpu false) can show another "
    "job's use (gpu_any_process true: Balrog on GSA).",
    "cmd: the command line of a timed run; $PAPER_REPO, $DGF_REPO, $DGF_VENV_DIR and $CONDA_ENVS stand for local "
    "installation paths, and --meta is the earlier name of dgf_infer --no-gbm (rescoring off).",
    "Run bookkeeping: timing_source (which run a time comes from); calls_vs_cache (whether the timed run's calls equal "
    "the stored calls the tables score; 'new': no stored calls existed, so the timed run's calls are the stored ones); "
    "not_idle_reps (repetitions during which the timing harness recorded other CPU or GPU load); resumed (a run continued after an interruption; its wall time sums the invocations); driver (Balrog's "
    "chunk driver: n_crashed and crashed_bp count the contigs, and their bases, on which Balrog crashed, which "
    "therefore have no Balrog calls; contigs_redone counts contigs rerun after a crash in their chunk); date and run "
    "(the date of a run); repo_commit (the development commit of the code repository a run used; the public repository "
    "starts at release 0.2.4).",
]

# one display label per caller in the sheets' caller columns (the Ribo-RET and PE=1 builders keep raw keys)
CALLER_LABEL = {
    "DGF cl1": "DGF", "DeepGeneFinder": "DGF", "GeneMarkS2": "GeneMarkS-2", "MetaGeneMark2": "MetaGeneMark-2",
    "Prodigal_single": "Prodigal (single)", "Prodigal single": "Prodigal (single)",
    "Prodigal_meta": "Prodigal (meta)", "Prodigal meta": "Prodigal (meta)",
    "DGF_c048": "DGF c048", "DGF_c016w24": "DGF c016w24", "DGF_c004w16": "DGF c004w16",
    "DeepGeneFinder speed variant (encoder width 48)": "DGF c048",
    "DeepGeneFinder speed variant (encoder width 16; 24/16-bp windows)": "DGF c016w24",
    "DeepGeneFinder speed variant (encoder width 4; 16/8-bp windows)": "DGF c004w16",
    "DeepGeneFinder, network only (best start per stop)": "DGF_network_argmax",
}
# Extended Data Fig. 5: the producer's panel keys -> the figure's panel letters
EDFIG5_PANEL = {"sp": "a", "pe1": "b", "ecocyc": "c", "riboret": "d", "cami_gsa_p1": "e", "cami_megahit_p1": "f"}


def relabel(sheets, names):
    """Map the caller column of the named sheets to CALLER_LABEL."""
    out = []
    for n, df, d, s in sheets:
        if n in names and "caller" in df.columns:
            df = df.copy()
            df["caller"] = df["caller"].map(lambda c: CALLER_LABEL.get(c, c))
        out.append((n, df, d, s))
    return out


def _numlist(v):
    """v as a list of numbers if it is one (a list, or its text as written by the producers), else None."""
    if isinstance(v, str) and v.lstrip().startswith("["):
        try:
            v = json.loads(v)
        except ValueError:
            return None
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return list(v)
    return None


CI_NAME = re.compile(r"(^|_)ci\d*$", re.I)  # ci, ci95, F1_ci, diff_ci95


def numeric_lists(sheets):
    """Lists written as text -> numbers: a 95% interval as _lo / _hi (.lo / .hi keys), other lists one row per value."""
    out = []
    for n, df, d, s in sheets:
        if list(df.columns) == ["key", "value"]:
            rows = []
            for k, v in zip(df["key"], df["value"]):
                xs = _numlist(v)
                if xs is None:
                    rows.append((k, v))
                elif len(xs) == 2 and CI_NAME.search(str(k).rsplit(".", 1)[-1]):
                    rows += [(f"{k}.lo", xs[0]), (f"{k}.hi", xs[1])]
                else:
                    rows += [(f"{k}.{i}", x) for i, x in enumerate(xs, 1)]
            df = pd.DataFrame(rows, columns=["key", "value"])
        else:
            df = df.copy()
            for c in [c for c in df.columns if CI_NAME.search(str(c))]:
                xs = [_numlist(v) for v in df[c]]
                if any(x is not None for x in xs) and all(x is None or len(x) == 2 for x in xs):
                    at = list(df.columns).index(c)
                    df.pop(c)
                    df.insert(at, f"{c}_lo", [x[0] if x else None for x in xs])
                    df.insert(at + 1, f"{c}_hi", [x[1] if x else None for x in xs])
        out.append((n, df, d, s))
    return out


def table1_sd(sheets):
    """Table 1's table_values: add the bootstrap s.d. of start P and R next to that of F1 (micro_sd_g100.json)."""
    msd = M.J(M.G, "micro_sd_g100.json")["micro_sd"]["verified"]
    key = {v: k for k, v in CALLER_LABEL.items() if k in msd}  # display label -> micro_sd key
    out = []
    for n, df, d, s in sheets:
        if n == "table_values":
            df = df.copy()
            e = [msd[key.get(c, c)] for c in df["caller"]]
            df.insert(list(df.columns).index("start_P") + 1, "start_P_bootstrap_sd", [x["P_sd"] for x in e])
            df.insert(list(df.columns).index("start_R") + 1, "start_R_bootstrap_sd", [x["R_sd"] for x in e])
            if any(abs(x["sd"] - f) > 1e-12 for x, f in zip(e, df["start_F1_bootstrap_sd"])):
                raise SystemExit("table_values: start_F1_bootstrap_sd disagrees with micro_sd_g100.json")
        out.append((n, df, d, s))
    return out


def tex_macros():
    """name -> value of every macro the paper's generated number files define (to expand printed row labels)."""
    defs = {}
    for f in sorted(os.listdir(os.path.join(M.PAPER_ROOT, "paper"))):
        if f.startswith("numbers") and f.endswith(".tex"):
            defs.update(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                                   open(os.path.join(M.PAPER_ROOT, "paper", f)).read()))
    return defs


def printed_values(tex, columns, what):
    """A generated table (paper/<tex>) as printed: one row per method, the values and their +- s.d. as numbers."""
    defs = tex_macros()

    def label(c):
        c = re.sub(r"\\textbf\{(.*)\}", r"\1", c.strip()).replace("\\dgf\\ ", "DGF ").replace("\\dgf", "DGF")
        return re.sub(r"\\(\w+)", lambda m: defs.get(m.group(1), m.group(0)), c).replace("\\,", " ").strip()

    rows, block, body = [], "callers", False
    for line in open(os.path.join(M.PAPER_ROOT, "paper", tex)):
        line = line.strip()
        if line.startswith("\\midrule"):
            body = True
            continue
        if line.startswith("\\bottomrule"):
            break
        if not body or not line.endswith("\\\\"):
            continue
        if line.startswith("\\multicolumn"):
            block = "speed variants"
            continue
        cells = [c.strip() for c in line[:-2].split("&")]
        vals = []
        for c in cells[1:]:
            c = re.sub(r"\\textbf\{(.*)\}", r"\1", c)
            vals += [float(x) for x in c.split("$\\pm$")]
        if len(vals) != len(columns):
            raise SystemExit(f"{tex}: {len(vals)} values in row '{cells[0]}', expected {len(columns)}")
        rows.append(dict(method=label(cells[0]), block=block, **dict(zip(columns, vals))))
    return ("printed_values", pd.DataFrame(rows), f"{what}, exactly as printed (rounded); _sd = the +- s.d. the "
            "table prints", f"paper/{tex}")


def drawn(name):
    return json.load(open(os.path.join(FIG, f"{name}.json")))


def drawn_frame(name):
    """A figure's drawn-values JSON ({series: {x: y} or list}) as one long frame."""
    rows = []
    for series, v in drawn(name).items():
        if series == "source":
            continue
        if isinstance(v, dict):
            rows += [dict(series=series, x=k, **(y if isinstance(y, dict) else {"value": y})) for k, y in v.items()]
        elif isinstance(v, list):
            rows += [dict(series=series, **(y if isinstance(y, dict) else {"value": y})) for y in v]
        else:
            rows.append(dict(series=series, value=v))
    return pd.DataFrame(rows)


def macros(*names):
    defs = {}
    for f in ("numbers.tex", "numbers_article.tex", "numbers_article_gen.tex", "numbers_genus.tex",
              "numbers_windowgrid.tex"):
        p = os.path.join(M.PAPER_ROOT, "paper", f)
        for n, v, c in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}[ \t]*(?:%(.*))?", open(p).read()):
            defs[n] = (v, f, (c or "").strip())
    return [dict(macro="\\" + n, value=defs[n][0], macro_file="paper/" + defs[n][1], note=defs[n][2]) for n in names]


def edfig1():
    wg = M.J(M.SP, "window_grid.json")
    a = pd.DataFrame([dict(windows=k, upstream="up" in k.split("+"), start="start" in k.split("+"),
                           end="end" in k.split("+"), downstream="down" in k.split("+"), F1=round(v["F1"], 4),
                           run=v["run"])
                      for k, v in wg["screen"].items()])
    rep = {k: v for k, v in wg.items() if k not in ("screen", "description", "sources")}
    a_rep = M.flat(rep) if rep else pd.DataFrame()
    # the decoder ablation on the development genomes, with the printed macros (Results text, no panel)
    da = M.J(M.SP, "decoder_ablation_dev.json")
    b = pd.DataFrame([dict(step=st["step"], threshold=st.get("threshold"), P=st["P"], R=st["R"], F1=st["F1"],
                           true_positives=st["tp"], calls=st["n_pred"], reference_genes=st["n_gt"], **r)
                      for st, r in zip(da["steps"], macros("decDevPre", "decDevWis", "decDevPost") + [{}] * 9)])
    b_g = pd.DataFrame([dict(step=st["step"], genome=da["eval"]["genomes"][int(g)], true_positives=v[0], calls=v[1],
                             reference_genes=v[2]) for st in da["steps"] for g, v in st["per_genome_tp_npred_ngt"].items()])
    ab = drawn("ablation_ed")
    d = pd.DataFrame([dict(model=m, orf_length_bp=b, F1_without_rescoring=r["off"], F1_with_rescoring=r["on"],
                           gain=round(r["on"] - r["off"], 4))
                      for m, v in ab["b_rescoring_gain_by_orf_length"].items() for b, r in v.items()])
    sheets = [("a_window_grid", a, wg["description"], "data/species_out/window_grid.json"),
              ("text_decoding", b, f"Decoding steps quoted in the Results (not drawn): micro P/R/F1 after each decoding step on the {da['eval']['n']} development genomes "
               "(released model, no rescoring, 60-bp overlap budget; thresholds tuned on the 32 tuning genomes), "
               "with the printed macros; the last row is the per-strand variant (not reported in the paper)",
               "data/species_out/decoder_ablation_dev.json (code/producers/run_decoder_ablation.py)"),
              ("text_decoding_per_genome", b_g, "Per-genome counts of each step", 
               "data/species_out/decoder_ablation_dev.json")]
    if len(a_rep):
        sheets.insert(1, ("a_replicate", a_rep, "Retraining of the upstream + start model with the same data and "
                          "budget (retraining control for run-to-run variation; not discussed in the text)",
                          "data/species_out/window_grid.json"))
    sheets += [("b_rescoring_gain", d, "Rescoring gain in F1 by ORF length, released model and three speed "
                "variants, as drawn", "paper/figures/ablation_ed.json -> b_rescoring_gain_by_orf_length "
                "(data/heldout_g100/out/reranker_all_g100.json)")]
    return sheets


def edtable1_pe1():
    """Extended Data Table 1: the Table 1 curated starts whose proteins are UniProt PE=1."""
    pe = M.J(M.G, "pe_stratification_g100.json")
    pev = M.J(M.G, "pe_stratification_g100_allvariants.json")["results"]
    sd = M.J(M.G, "micro_sd_g100.json")["micro_sd"]["pe1"]
    var = {"DGF c048": "DGF_cl1_edge_fast_c048_gbm", "DGF c016w24": "DGF_cl1_edge_fast_c016w24_gbm",
           "DGF c004w16": "DGF_cl1_edge_fast_c004w16_gbm"}
    rows, pg = [], []
    for m in list(pe["results"]) + list(var):
        r = (pe["results"].get(m) or pev[m])["PE=1"]
        e = sd[var.get(m, m)]
        rows.append(dict(caller=m, starts=r["n"], detected=r["detected"], exact=r["exact"], P=r["start_P"],
                         P_sd=e["P_sd"], R=r["start_R"], R_sd=e["R_sd"], F1=r["start_F1"], F1_sd=e["sd"]))
        pg += [dict(caller=m, genome=g, detected=v[0], exact=v[1], starts=v[2]) for g, v in r["per_genome"].items()]
    return [("pe1_starts", pd.DataFrame(rows), f"Start P/R/F1 on the {pe['subset_counts']['PE=1']:,} PE=1 starts "
             f"({pe['n_pe1_genomes']} genomes), +- s.d. over bootstrap resamples of genomes (10,000 resamples, seed 0)",
             "data/heldout_g100/out/pe_stratification_g100{,_allvariants}.json, micro_sd_g100.json -> pe1"),
            ("per_genome", pd.DataFrame(pg), "Per-genome counts (detected = a call at the start's stop; exact = "
             "the same start)", "data/heldout_g100/out/pe_stratification_g100{,_allvariants}.json")]


def edtable4_archaea():
    """Extended Data Table 4: archaeal genomes (inputs: data/archaea/ed_table4/, from code/archaea/make_ed_table.py)."""
    d = os.path.join(M.PAPER_ROOT, "data", "archaea", "ed_table4")
    src = "data/archaea/ed_table4/{} (code/archaea/make_ed_table.py)"
    a = pd.read_csv(os.path.join(d, "a_summary.tsv"), sep="\t")
    a_pg = pd.read_csv(os.path.join(d, "a_per_genome.tsv"), sep="\t", keep_default_na=False)
    sheets = [("summary", a, "Mean exact-boundary F1 against NCBI annotations (exact) and its s.d. among genomes (exact_sd); released "
               "model with rescoring, as in the bacterial benchmark",
               src.format("a_summary.tsv")),
              ("per_genome", a_pg, "Per-genome exact-boundary precision, recall and F1 averaged in summary (set: archaea "
               "one per genus; table_row: the class row of the "
               "table, Other for classes with fewer than five genomes)", src.format("a_per_genome.tsv"))]
    return sheets


def megahit_only(sheet):
    """A runtime-profile sheet without the single-genome rows."""
    n, df, d, src = sheet
    if "key" in df.columns:
        df = df[~df["key"].astype(str).str.contains(r"(?:^|\.)genome(?:_on|_off)?(?:\.|$)")]
    if "config" in df.columns:
        df = df[~df["config"].astype(str).str.startswith("genome")]
    return n, df.reset_index(drop=True), d, src


def mh_source(sheet):
    """Point the drawn sheet of Extended Data Fig. 4 at the file the figure reads."""
    n, df, d, src = sheet
    return n, df, d, src.replace("paper/figures/runtime_ed.json", "paper/figures/runtime_ed_mh.json")


def rename(sheets, mapping):
    """Keep / rename sheets by exact name (mapping old -> new; unlisted sheets are kept unchanged)."""
    return [(mapping.get(n, n), df, d, s) for n, df, d, s in sheets]


def fig3b_pct(sheets):
    """Fig. 3b's strip is drawn in % of genes (fig_mechanism.py --short)."""
    out = []
    for n, df, d, s in sheets:
        if n == "b":
            df = df.copy()
            df["natural_GGAGG_excess_pct"] = df["natural_GGAGG_excess_per_1000"] / 10
            d2 = d.replace("(top strip: their difference)", "(top strip: their difference, drawn as % of genes, "
                           "natural_GGAGG_excess_pct)")
            if d2 == d:
                raise SystemExit("Fig. 3b sheet description changed: update fig3b_pct")
            d = d2
        out.append((n, df, d, s))
    return out


def variant_params():
    """Extended Data Table 3's Parameters column: parameters of the released model and the speed variants."""
    v = json.load(open(os.path.join(M.PAPER_ROOT, "data", "species_out", "variant_params.json")))
    rows = [dict(model=k, encoder_width=x["tower_dim"], upstream_window_bp=x["upstream_bp"],
                 start_window_bp=x["start_bp"], parameters=x["params"]) for k, x in v.items() if "tower_dim" in x]
    rows += [dict(model=f"{k}: {n}", parameters=p) for k, x in v.items() if "models" in x for n, p in x["models"].items()]
    return ("parameters", pd.DataFrame(rows), "Extended Data Table 3: network parameters of each DGF model (released "
            "model and speed variants) and of the neural baselines' models (Balrog, GeneLM: the table sums each "
            "caller's gene and start-site models), counted from the weights.",
            "data/species_out/variant_params.json")


def edfig5_pr():
    """Extended Data Fig. 5: precision-recall curves (code/producers/pr_ed.py)."""
    g = json.load(open(os.path.join(M.PAPER_ROOT, "data", "pr_ed", "pr_ed.json")))
    rows, ends = [], []
    for panel, d in g["panels"].items():
        for caller, cv in d.items():
            if caller.startswith("_"):
                continue
            lab = dict(panel=EDFIG5_PANEL[panel], panel_set=panel, caller=CALLER_LABEL.get(caller, caller))
            rows += [dict(lab, recall=r, precision=p) for r, p in zip(cv["R"], cv["P"])]
            ends.append(dict(lab, n_truth=d["_n"], AP=cv["AP"],
                             **{f"end_{k}": v for k, v in cv["end"].items()},
                             **{f"released_{k}": v for k, v in cv.get("operating_point", {}).items()}))
    src = "data/pr_ed/pr_ed.json (code/producers/pr_ed.py)"
    return [("curves", pd.DataFrame(rows), "Precision-recall points as drawn (at most ~400 per curve, evenly in rank, "
             "the last point exact) per panel (a-f as in the figure; panel_set: sp, pe1, ecocyc, riboret, cami_gsa_p1, "
             "cami_megahit_p1) and caller", src),
            ("endpoints", pd.DataFrame(ends), "Per panel and caller: the curve's end (the caller's call set; for DGF "
             "its full ranking's end), the average precision over the full-resolution curve, and DGF's released "
             "calls (the table values)", src)]


def main():
    got = capture()
    for k in sorted(got):
        print(f"  captured {k}: {[s[0] for s in got[k]]}")
    ed1_full = got["SourceData_EDFig1.xlsx"]
    pr = [s for s in ed1_full if "pr" in s[0].lower()]
    refseq = [s for s in ed1_full if s not in pr]
    books = {
        "SourceData_Fig2.xlsx": got["SourceData_Fig2.xlsx"],      # accuracy vs throughput
        "SourceData_Fig3.xlsx": fig3b_pct(got["SourceData_Fig3.xlsx"]),  # mechanism
        # curated starts + speed variants (run time is reported on CAMI II only)
        "SourceData_Table1.xlsx": got["SourceData_Table2.xlsx"],
        "SourceData_Table2.xlsx": got["SourceData_Table1.xlsx"],  # E. coli K-12 (EcoCyc) + Ribo-RET
        # CAMI II: the table's sheets plus the paired differences and speed-variant F1 of the EDTable2 workbook
        "SourceData_Table3.xlsx": got["SourceData_Table3.xlsx"]
                                  + [("paired_dF1" if n == "paired_dF1" else "speed_variants_F1", df, d, s_)
                                     for n, df, d, s_ in got["SourceData_EDTable2.xlsx"]
                                     if n in ("paired_dF1", "speed_variants")],
        "SourceData_EDFig1.xlsx": edfig1(),
        # the RefSeq precision-recall curves are Extended Data Fig. 2; the RefSeq table is Extended Data Table 2
        "SourceData_EDFig2.xlsx": [(n.removeprefix("b_"), df, d, s_) for n, df, d, s_ in pr],
        "SourceData_EDTable2.xlsx": refseq,
        "SourceData_EDFig6.xlsx": got["SourceData_EDFig3.xlsx"],  # start codon x motif, lineage
        "SourceData_EDFig3.xlsx": [({"gsa_a": "gsa_panels_a_b", "megahit_b": "megahit_panels_c_d"}.get(n, n), df, d, s)
                                   for n, df, d, s in got["SourceData_EDTable1.xlsx"]]
                                  + [("drawn", drawn_frame("cami_length_ed"), "F1 as drawn",
                                      "paper/figures/cami_length_ed.json")],
        # runtime by stage, MEGAHIT assembly only: Extended Data Fig. 4
        "SourceData_EDFig4.xlsx": [mh_source(megahit_only(sh)) for sh in got["SourceData_EDFig2.xlsx"]],
        "SourceData_EDFig5.xlsx": edfig5_pr(),                          # precision-recall curves
        "SourceData_EDTable1.xlsx": edtable1_pe1(),                   # PE=1 starts
        # Extended Data Table 3: CPUs / RAM / GPU of Table 3's runs (in the run-time sheets) and the parameter counts
        "SourceData_EDTable3.xlsx": [sh for sh in got["SourceData_Table3.xlsx"]
                                     if sh[0] in ("runtime", "speed_variants_runtime")]
                                    + [variant_params()],
        "SourceData_EDTable4.xlsx": edtable4_archaea(),               # archaea
        # Supplementary Table 1 (CAMI II cut genes)
        "SourceData_Supplementary.xlsx": got["SourceData_Supplementary.xlsx"],
    }
    # the printed values of the four method tables, one label per caller
    books["SourceData_Table1.xlsx"] = (
        [printed_values("tab_verified_starts_short.tex",
                        ["P", "P_sd", "R", "R_sd", "F1_micro", "F1_micro_sd", "F1_macro", "F1_macro_sd"],
                        "Table 1: start-site precision, recall and micro-F1 (+- s.d. over bootstrap resamples of "
                        "genomes) and macro-F1 (+- s.d. among genomes)")]
        + table1_sd(books["SourceData_Table1.xlsx"]))
    books["SourceData_Table2.xlsx"] = (
        [printed_values("tab_ecocyc_short.tex",
                        [f"{ref}_{m}{sd}" for ref in ("EcoCyc", "RiboRET") for m in ("P", "R", "F1") for sd in ("", "_sd")],
                        "Table 2: EcoCyc (+- s.d. over bootstrap resamples of genes) and Ribo-RET (+- s.d. over "
                        "bootstrap resamples of stops) precision, recall and F1")]
        + relabel(books["SourceData_Table2.xlsx"], {"Ribo_RET_BW25113", "ribo_ret_full"}))
    books["SourceData_EDTable2.xlsx"] = (
        [printed_values("tab_gene_sets.tex", ["P", "R", "F1_micro", "F1_micro_sd", "F1_macro", "F1_macro_sd"],
                        "Extended Data Table 2: exact-match precision, recall, micro-F1 (+- s.d. over bootstrap "
                        "resamples of genomes) and macro-F1 (+- s.d. among genomes) against RefSeq")]
        + books["SourceData_EDTable2.xlsx"])
    books["SourceData_EDTable1.xlsx"] = (
        [printed_values("tab_pe1_starts.tex", ["P", "P_sd", "R", "R_sd", "F1_micro", "F1_micro_sd"],
                        "Extended Data Table 1: start-site precision, recall and micro-F1 for proteins with "
                        "experimental evidence (UniProt PE=1), +- s.d. over bootstrap resamples of genomes")]
        + relabel(books["SourceData_EDTable1.xlsx"], {"pe1_starts", "per_genome"}))
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    M.OUT = OUT
    # cross-references inside make_source_data.py's sheet descriptions, in the paper's numbering
    renum = [("Supplementary Table (CAMI II cut genes)", "Supplementary Table 1"),
]

    def fix(d):
        for a, b in renum:
            d = d.replace(a, b)
        return d

    for fname, sheets in books.items():
        M.write(fname, [(n, df, fix(d), s) for n, df, d, s in numeric_lists(sheets)],
                ["Display items numbered as in the paper."] + GLOSSARY)


if __name__ == "__main__":
    main()
