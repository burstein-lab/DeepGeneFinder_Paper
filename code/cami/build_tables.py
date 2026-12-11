"""Build the CAMI tables from the scorer output (data/cami/results/*.json of score_cami.py; no GPU, no raw data).

    python code/cami/build_tables.py
Writes data/cami/cami_p012.json (P/R/F1 with 95% CIs under P0/P1/P2 per stratum and subset, paired dF1),
tab_cami_main_tp.tex (Table 3), tab_cami_resources.tex (Extended Data Table 3), tab_cami_cut.tex (Supplementary
Table 1) and runtime.json / runtime_short.json (timing from the calls metadata; runtime_short.json: the max-thread
rerun the paper uses). The tables score the genus-disjoint subset only.
"""
from decimal import ROUND_HALF_UP, Decimal
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402
import dgf_rows  # noqa: E402  (code/dgf_partial, path set by cami_common)
import timing  # noqa: E402  (run_gpu_tool / run_not_idle: what the recorded timing fields say)

STRATA = CC.STRATA + ["all"]
BASE = ["Prodigal meta", "MetaGeneMark2", "FragGeneScan"]
ADDED = ["Prodigal single", "GeneMarkS-2", "Glimmer3", "Balrog", "GeneLM"]  # score_cami.ADDED; shown when scored
PLANNED_NOTE = "not run (runtime)"  # note for an ADDED caller without calls
# callers in cami_p012.json but not in the tables or runtime*.json
FIG_ONLY = []
TITLES = {"gsa": "GSA (gold-standard assembly, sample 0)", "megahit": "MEGAHIT (pooled assembly)",
          "gsa_novel_genus": "GSA, genomes whose genus is NOT in the DGF training catalogue",
          "megahit_novel_genus": "MEGAHIT, genomes whose genus is NOT in the DGF training catalogue"}


def load(tag):
    p = os.path.join(CC.RES, f"{tag}.json")
    return json.load(open(p)) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------------- tables
def render_current(J):
    by_key = {J["gsa"]["calls_meta"][c]["key"]: c for c in J["gsa"]["strata"]["all"]["callers"]}
    v3, v0 = by_key[f"{dgf_rows.FINAL}_v3"], by_key[f"{dgf_rows.FINAL}_v0"]
    base = BASE + [c for c in ADDED if any(c in J[t]["strata"]["all"]["callers"] for t in CC.SETS)]
    one_set = {c: [t for t in CC.SETS if c in J[t]["strata"]["all"]["callers"]] for c in ADDED if c in base}
    one_set = {c: v for c, v in one_set.items() if len(v) < len(CC.SETS)}
    callers = [v3, v0] + base
    # source data
    src = {"status": "DGF rows = the final production model lean_cl1_edge + its v3 bundle (Python path, bf16)",
           "bootstrap": J["gsa"]["bootstrap"], "callers": callers,
           "calls_meta": {c: next(J[t]["calls_meta"][c] for t in CC.SETS if c in J[t]["calls_meta"]) for c in callers},
           "sets": {}}
    if one_set:
        src["one_set_only"] = one_set
    for tag, d in J.items():
        if not d:
            continue
        S = {}
        for s, v in d["strata"].items():
            S[s] = dict(n_contigs=v["n_contigs"], n_genomes=v["n_genomes"], bp=v["bp"], n_ign_genes=v["n_ign_genes"],
                        callers={c: {p: dict(P=v["callers"][c]["full"][p]["P"], R=v["callers"][c]["full"][p]["R"],
                                             F1=v["callers"][c]["full"][p]["F1"],
                                             F1_ci=v["callers"][c]["ci_genome_boot"][p]["F1"])
                                     for p in ("P0", "P1", "P2")} for c in callers if c in v["callers"]},
                        P2_components={c: {k: v["callers"][c]["full"]["P2"][k] for k in
                                           ("recall_complete", "recall_cut5", "recall_cut3", "n_complete", "n_cut5",
                                            "n_cut3")} for c in callers if c in v["callers"]},
                        paired_dF1={k: x for k, x in v["paired_dF1_genome_boot"].items()
                                    if k.split(" - ")[0] in callers[:2]})
        src["sets"][tag] = S
    src["figure_only"] = fig = [c for c in FIG_ONLY if any(c in J[t]["strata"]["all"]["callers"] for t in CC.SETS)]
    if fig:
        for tag, d in J.items():
            if not d:
                continue
            for s, v in d["strata"].items():
                src["sets"][tag][s]["callers"].update(
                    {c: {p: dict(P=v["callers"][c]["full"][p]["P"], R=v["callers"][c]["full"][p]["R"],
                                 F1=v["callers"][c]["full"][p]["F1"], F1_ci=v["callers"][c]["ci_genome_boot"][p]["F1"])
                         for p in ("P0", "P1", "P2")} for c in fig if c in v["callers"]})
        src["calls_meta"].update({c: next(J[t]["calls_meta"][c] for t in CC.SETS if c in J[t]["calls_meta"])
                                  for c in fig})
    json.dump(src, open(os.path.join(CC.D, "cami_p012.json"), "w"), indent=1)
    # tables: PAPER_SUBSET genomes only; run times stay those of the whole assembly
    Jp = {t: J[f"{t}_{PAPER_SUBSET}"] for t in CC.SETS}
    write_runtime(Jp, v3, v0, base, [c for c in ADDED if c not in base])
    rt_short = write_runtime(Jp, v3, v0, base, [c for c in ADDED if c not in base], short=True)
    write_main_tex(Jp, callers, base, rt_short)  # Table 3 (max-thread timing)
    write_cut_tex(Jp, callers, base)


# the tables (and runtime F1_all) score this genus-disjoint subset of score_cami.py
PAPER_SUBSET = "novel_genus"
TEX_BASELINE_LABELS = {"MetaGeneMark2": "MetaGeneMark-2", "Prodigal meta": "Prodigal (meta)",
                       "Prodigal single": "Prodigal (single)"}


def tex_label(c, callers):
    if c == callers[0]:
        return "\\dgf"
    if c == callers[1]:
        return "\\dgf, partial genes off"
    return TEX_BASELINE_LABELS.get(c, c).replace("_", "\\_")


def mbps(x):  # Table 3 rounding: >= 1 one decimal (half up), else two significant figures
    from decimal import ROUND_HALF_UP, Decimal
    if x >= 1:
        return str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    d = 1 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, d):.{max(d, 0)}f}"


def write_main_tex(J, callers, base, rt):
    """Write data/cami/tab_cami_main_tp.tex (Table 3): F1 +- s.d., wall time (rt) and MEGAHIT throughput per caller.

    Exits unless every paired DGF - baseline dF1 has a 95% CI above zero under P1 and P2 on both assemblies."""
    tp = True  # paper layout: throughput column, resource rows for tab_cami_resources.tex
    rows = [callers[0]] + [b for b in base if all(b in J[t]["strata"]["all"]["callers"] for t in CC.SETS)]
    rt_label = {callers[0]: "DGF v3"}
    cols = [(t, p) for t in ("gsa", "megahit") for p in ("P1", "P2")]
    worst = None
    for t, p in cols:
        for b in rows[1:]:
            d = J[t]["strata"]["all"]["paired_dF1_genome_boot"][f"{callers[0]} - {b}"][p]
            if d["ci"][0] <= 0:
                raise SystemExit(f"paired-difference check fails: {t} {p} {callers[0]} - {b} CI {d['ci']}")
            worst = d["dF1"] if worst is None else min(worst, d["dF1"])
    out = ["% GENERATED by code/cami/build_tables.py from data/cami/results -- do not edit.",
           "% \\input by paper/DGF.tex (main Table 3) with throughput (MEGAHIT, Mbp/s); timing: "
           "data/cami/runtime_short.json (max-thread re-run). CPUs / RAM / GPU: tab_cami_resources.tex.",
           "% F1 +- s.d. over bootstrap resamples of source genomes on all scored contigs; Time = process wall time on "
           "the whole assembly (runtime_short.json); bold = best in the column. Per-stratum results:",
           "% cami_p012.json; P0 and DGF with partial genes off: cami_p012.json, runtime_short.json.",
           "% Checked: every paired DGF (partial genes on) - baseline dF1 CI excludes 0 under P1 and P2 on both assemblies;"
           f" smallest dF1 = {worst:.4f}.",
           "\\begin{tabular}{lccrccr" + ("r" if tp else "") + "}", "\\toprule"]
    hdr, sub = [], []
    for t in ("gsa", "megahit"):
        a = J[t]["strata"]["all"]
        name = "Gold-standard assembly" if t == "gsa" else "MEGAHIT assembly"
        # the MEGAHIT block also holds the throughput column
        hdr.append(f"\\multicolumn{{{4 if tp and t == 'megahit' else 3}}}{{c}}{{{name}}}")
        # F1: the scored contigs (PAPER_SUBSET); Time: the whole assembly
        whole = next(x["input"] for x in rt["sets"][t].values() if x.get("input"))
        fs = "" if tp else "\\footnotesize "
        sub.append(f"\\multicolumn{{2}}{{c}}{{{fs}{a['n_contigs']:,} contigs, {a['bp'] / 1e6:.0f}\\,Mbp}} & "
                   f"{{{fs}{whole['bp'] / 1e6:.0f}\\,Mbp}}" + (" &" if tp and t == "megahit" else ""))
    out += ["& " + " & ".join(hdr) + " \\\\",
            "& " + " & ".join(sub) + " \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-" + ("8" if tp else "7") + "}",
            "Caller & P1 & P2 & Time & P1 & P2 & Time" + (" & Mbp\\,s$^{-1}$" if tp else "") + " \\\\",
            "\\midrule"]
    best = {(t, p): max(J[t]["strata"]["all"]["callers"][c]["full"][p]["F1"] for c in rows) for t, p in cols}
    for c in rows:
        cells = []
        for t in ("gsa", "megahit"):
            for p in ("P1", "P2"):
                v = J[t]["strata"]["all"]["callers"][c]
                f, se = v["full"][p]["F1"], v["ci_genome_boot"][p]["F1_se"]
                x = f"{f:.3f}$\\pm${se:.3f}"
                cells.append(f"\\textbf{{{x}}}" if round(f, 3) == round(best[(t, p)], 3) else x)
            r = rt["sets"][t][rt_label.get(c, c)]
            w = fmt_wall(r["seconds"]).replace(" ", "\\,")  # bold: the shortest wall time, speed variants included
            fastest = min([rt["sets"][t][rt_label.get(x, x)]["seconds"] for x in rows]
                          + list(variant_seconds(t, short=tp).values()))
            cells.append(f"\\textbf{{{w}}}" if r["seconds"] == fastest else w)
            if tp and t == "megahit":
                x = mbps(r["input"]["bp"] / 1e6 / r.get("seconds_without_startup", r["seconds"]))
                cells.append(f"\\textbf{{{x}}}" if r["seconds"] == fastest else x)
        if tp:
            rr = [rt["sets"][t][rt_label.get(c, c)] for t in ("gsa", "megahit")]
            gpu = [x.get("gpu_mem_tree_peak_mb") or 0 for x in rr if x["gpu"]]
            RESOURCES.append((tex_label(c, callers), resource_cells(
                max(x["cpu_percent_median"] for x in rr), max(x["peak_rss_mb"] for x in rr) / 1024,
                max(gpu) / 1024 if gpu else None), False,
                RELEASED_STEM if c == callers[0] else tex_label(c, callers) if tex_label(c, callers) in ("Balrog", "GeneLM")
                else None))
        out.append(tex_label(c, callers) + " & " + " & ".join(cells) + " \\\\")
    out += main_variant_rows(J, callers[0], tp, rt=rt if tp else None) + ["\\bottomrule", "\\end{tabular}"]
    if tp:
        write_resources_tex()
    open(os.path.join(CC.D, "tab_cami_main_tp.tex"), "w").write("\n".join(out) + "\n")


# Table 3 speed-variant rows (partial genes on): C++ engine calls of code/cami/run_variants.py on the same contigs;
# the DGF row above is the PyTorch path's calls (agreement checked in main_variant_rows)
MAIN_VARIANTS = [("lean_cl1_edge_fast_c048", "48", "\\ckptUpBp/\\ckptStartBp"),
                 ("lean_cl1_edge_fast_c016w24", "16", "24/16"), ("lean_cl1_edge_fast_c004w16", "4", "16/8")]

# short=True (the paper's timing): the all-thread rerun of code/cami/run_maxthreads.py, except Balrog and GeneLM;
# short=False: the timed runs in data/cami/calls (12 threads)
MT_DIR = os.path.join(CC.D, "maxthreads")
MT_NOT_RERUN = ("Balrog", "GeneLM")


def timing_npz(cset, key, short=False):
    """The calls file holding a caller's timing: the max-thread rerun if short, else the data/cami/calls run."""
    p = os.path.join(MT_DIR, "calls", cset, f"{key}.npz")
    return p if short and os.path.exists(p) else os.path.join(CC.calls_dir(cset), f"{key}.npz")


def variant_npz(cset, v, short=False):
    """The timed run of a speed variant (partial genes on): the max-thread re-run if short."""
    if short:
        p = os.path.join(MT_DIR, "variants", "calls", cset, f"dgf_cpp_{v}_v3.npz")
        if not os.path.exists(p):
            raise SystemExit(f"{p} missing: python code/cami/run_maxthreads.py run --groups variants")
        return p
    return os.path.join(CC.D, "variants", "calls", cset, f"dgf_cpp_{v}_v3.npz")


def gpu_tree_mb(m):
    """Peak GPU memory (MB) of the tool's own processes over the timed runs; None = no CUDA context."""
    runs = m["timing"].get("runs") or []
    if not any(r.get("gpu_pid_in_tree") for r in runs):
        return None
    return max(r.get("gpu_mem_tree_peak_mb") or 0.0 for r in runs)


def resources(metas):
    """(CPU percent, peak RAM GiB, peak GPU GiB or None) of the tool's own processes, max over the timed runs."""
    ram = max(max(m["rss_mb"], m["tree_rss_peak_mb"]) for m in metas) / 1024
    gpu = [g for g in (gpu_tree_mb(m) for m in metas) if g is not None]
    return max(m["timing"]["cpu_percent_median"] for m in metas), ram, (max(gpu) / 1024 if gpu else None)


def cpus(pct):
    """Mean logical CPUs in use (CPU time / wall time, from GNU time's percent), one decimal, half up."""
    return str(Decimal(repr(pct / 100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


RESOURCES = []  # (label, [CPUs, RAM, GPU] cells, speed variant?, checkpoint stem or None), filled by write_main_tex
# parameter counts, from code/producers/count_variant_params.py
PARAMS_JSON = os.path.join(HERE, "..", "..", "data", "species_out", "variant_params.json")
RELEASED_STEM = "lean_cl1_edge"


def write_resources_tex():
    """Write data/cami/tab_cami_resources.tex (Extended Data Table 3): CPUs, RAM, GPU memory and parameters per row.

    Each value is the higher of the two assemblies; DGF's GPU memory is sampled every 20 ms."""
    if not os.path.exists(PARAMS_JSON):
        raise SystemExit(f"{PARAMS_JSON} missing: python code/producers/count_variant_params.py")
    params = json.load(open(PARAMS_JSON))
    out = ["% GENERATED by code/cami/build_tables.py (write_resources_tex) from data/cami/runtime_short.json, the "
           "speed variants' max-thread runs and data/species_out/variant_params.json -- do not edit.",
           "\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", "Caller & CPUs & RAM (GiB) & GPU (GiB) & Parameters \\\\",
           "\\midrule"]
    prev = False
    for lab, cells, var, stem in RESOURCES:
        if var and not prev:
            out += ["\\midrule", "\\multicolumn{5}{@{}l}{\\emph{Speed variants} (encoder width; upstream/start window)} \\\\"]
        prev = var
        npar = f"{params[stem]['params']:,}" if stem else "--"
        out.append(f"{lab} & " + " & ".join(cells + [npar]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(CC.D, "tab_cami_resources.tex"), "w").write("\n".join(out) + "\n")


def resource_cells(cpu_pct, ram, gpu):
    return [cpus(cpu_pct), f"{ram:.1f}", f"{gpu:.1f}" if gpu is not None else "--"]


def variant_wall(meta, v, short):
    """A speed variant's time: the process wall, start-up included."""
    return meta["seconds"]


def variant_mbps(meta, v, short):
    """A speed variant's throughput (Mbp/s) over the process wall, without the one-time start-up if short."""
    if not short:
        return meta["input"]["bp"] / 1e6 / meta["seconds"]
    import dgf_startup
    return meta["input"]["bp"] / 1e6 / (meta["seconds"] - dgf_startup.startup_s(v))


def variant_seconds(t, short=False):
    """{variant: time} of the speed-variant rows (their timed C++ runs, calls metadata; process wall)."""
    import callsio
    return {v: variant_wall(callsio.load_calls(variant_npz(t, v, short))[1], v, short) for v, _w, _win in MAIN_VARIANTS}


def main_variant_rows(J, dgf_row, tp=False, rt=None):
    import callsio
    V = {}
    for t in CC.SETS:
        f = os.path.join(CC.D, "variants", "results", f"{t}_{PAPER_SUBSET}.json")
        if not os.path.exists(f):
            raise SystemExit(f"{f} missing: python code/cami/run_variants.py score --sets {t} --subset {PAPER_SUBSET}")
        V[t] = json.load(open(f))["strata"]["all"]
        if V[t]["n_contigs"] != J[t]["strata"]["all"]["n_contigs"]:
            raise SystemExit(f"variants {t}: {V[t]['n_contigs']} contigs, the table's {J[t]['strata']['all']['n_contigs']}")
        eng = V[t]["callers"]["DGF lean_cl1_edge + v3 bundle"]["full"]
        py = J[t]["strata"]["all"]["callers"][dgf_row]["full"]
        for p in ("P1", "P2"):
            if abs(eng[p]["F1"] - py[p]["F1"]) > 3e-4:
                raise SystemExit(f"{t} {p}: engine {eng[p]['F1']:.4f} vs PyTorch {py[p]['F1']:.4f} for the released model")
    out = ["\\midrule", "\\multicolumn{" + ("8" if tp else "7") + "}{l}{\\emph{Speed variants} (encoder width; upstream/start window)} \\\\"]
    for v, w, win in MAIN_VARIANTS:
        cells, metas = [], []
        for t in ("gsa", "megahit"):
            r = V[t]["callers"][f"DGF {v} + v3 bundle"]
            for p in ("P1", "P2"):
                cells.append(f"{r['full'][p]['F1']:.3f}$\\pm${r['ci_genome_boot'][p]['F1_se']:.3f}")
            _, meta = callsio.load_calls(variant_npz(t, v, short=tp))
            metas.append(meta)
            sec = variant_wall(meta, v, tp)
            wall = fmt_wall(sec).replace(" ", "\\,")
            rt_all = (rt or json.load(open(os.path.join(CC.D, "runtime.json"))))["sets"][t]
            fastest = min([x["seconds"] for x in rt_all.values() if isinstance(x, dict) and x.get("seconds")]
                          + list(variant_seconds(t, short=tp).values()))
            cells.append(f"\\textbf{{{wall}}}" if sec == fastest else wall)
            if tp and t == "megahit":
                x = mbps(variant_mbps(meta, v, tp))
                cells.append(f"\\textbf{{{x}}}" if sec == fastest else x)
        if tp:
            cpu_pct, ram, _gpu = resources(metas)
            import dgf_startup  # 20-ms GPU-memory samples (the coarser timing.py ones can miss a short peak)
            gpu = max(dgf_startup.gpu_peak_mib(v, t) for t in ("gsa", "megahit")) / 1024
            RESOURCES.append((f"\\dgf\\ ({w}; {win}\\,bp)", resource_cells(cpu_pct, ram, gpu), True, v))
        out.append(f"\\dgf\\ ({w}; {win}\\,bp) & " + " & ".join(cells) + " \\\\")
    return out


# ------------------------------------------------------------------------------------------------ runtime
# table row: calls key holding its timing (DGF is timed with the C++ engine; its F1 rows are the Python calls)
RT_KEYS = {"DGF v3": "dgf_cpp_lean_cl1_edge_v3", "DGF v0": "dgf_cpp_lean_cl1_edge_v0", "Prodigal meta": "prodigal_meta",
           "MetaGeneMark2": "metagenemark2", "FragGeneScan": "fraggenescan", "Prodigal single": "prodigal_single",
           "GeneMarkS-2": "genemarks2",
           "Glimmer3": "glimmer3", "Balrog": "balrog", "GeneLM": "genelm"}
RT_FIELDS = ("seconds", "seconds_reps", "n_reps", "mbp_per_s", "threads", "threads_note", "rss_mb", "tree_rss_peak_mb",
             "gpu", "cmd", "date")


def fmt_wall(x):
    return f"{x:.1f} s" if x < 120 else (f"{x / 60:.1f} min" if x < 3600 else f"{x / 3600:.2f} h")


IDLE_NOTE = "machine checked idle before each run"


def run_flags(m):
    """Run flags from the calls metadata (all reps): own GPU use, non-idle machine, Balrog crashes / resumes."""
    runs = m["timing"].get("runs", [])
    f = dict(gpu=any(timing.run_gpu_tool(r) for r in runs) if runs else bool(m.get("gpu")),
             gpu_any_process=any(r.get("gpu_used") for r in runs) if runs else bool(m.get("gpu")))
    ni = {str(r.get("rep", i + 1)): w for i, r in enumerate(runs) if (w := timing.run_not_idle(r))}
    if ni:
        f["not_idle_reps"] = ni
    drv = [r["driver_report"] for r in runs if r.get("driver_report")]
    if drv:
        d = drv[-1]
        f["driver"] = dict(n_crashed=len(d.get("crashed", [])), crashed_bp=sum(c.get("length", 0) for c in d.get("crashed", [])),
                           load_retries=d.get("load_retries", 0), contigs_redone=d.get("contigs_redone", 0),
                           invocations=d.get("invocations", 1))
    res = [r["resumed"] for r in runs if r.get("resumed")]
    if res:
        f["resumed"] = res
    return f


def write_runtime(J, v3, v0, base, planned=(), short=False):
    """Write data/cami/runtime.json, or (short) runtime_short.json from the max-thread rerun; returns the dict."""
    import callsio
    rows = {"DGF v3": v3, "DGF v0": v0, **{c: c for c in base}}
    out = dict(note="Wall = process wall (spawn -> reaped) of ONE tool process on the whole contig FASTA, median of "
                    f"n_reps timed runs (fast tools 3, interleaved; slow tools 1); {IDLE_NOTE}; "
                    "input pre-read (warm page cache). DGF = the production C++/TensorRT engine (dgf_infer, fp16); the "
                    "DGF table rows are the Python-path calls (agreement: data/dgf_partial/backend_check). "
                    "peak_rss_mb = max(GNU time max RSS of one process, sampled RSS of the whole process tree). "
                    "Producer: code/cami/run_callers.py (timing.py). rows[*].F1_all: over the contigs of the PAPER_SUBSET "
                    f"({PAPER_SUBSET}) genomes, as the manuscript tables.", sets={}, rows={})
    for cset in CC.SETS:
        S = out["sets"].setdefault(cset, {})
        for lab, key in RT_KEYS.items():
            p = timing_npz(cset, key, short)
            if not os.path.exists(p):
                continue
            if short and not p.startswith(MT_DIR) and lab not in MT_NOT_RERUN:
                raise SystemExit(f"{lab} {cset}: no max-thread re-run (python code/cami/run_maxthreads.py run)")
            m = callsio.load_calls(p)[1]
            if "timing" not in m:
                continue
            r = {k: m.get(k) for k in RT_FIELDS}
            r.update(key=key, n_reps=m["timing"]["n_reps"], seconds_reps=m["timing"]["seconds_reps"],
                     peak_rss_mb=max(m["rss_mb"], m["tree_rss_peak_mb"]),
                     gpu_mem_peak_mb=m["timing"].get("gpu_mem_peak_mb"),
                     cpu_percent_median=m["timing"].get("cpu_percent_median"), input=m.get("input"),
                     machine=m["timing"].get("machine"), calls_vs_cache=m.get("calls_vs_cache"))
            if short:
                r.update(timing_source="maxthreads" if p.startswith(MT_DIR) else "calls (not re-run)",
                         gpu_mem_tree_peak_mb=gpu_tree_mb(m), cpus_in_use_mean=float(cpus(r["cpu_percent_median"])))
            fl = run_flags(m)
            r["gpu"] = fl.pop("gpu")  # the tool's own process tree used the GPU
            if fl.pop("gpu_any_process") != r["gpu"]:
                r["gpu_any_process"] = True  # another job's CUDA process was seen during the run
            r.update(fl)
            if "single_thread" in m:
                st = m["single_thread"]
                r["single_thread"] = dict(seconds=st["seconds"], seconds_reps=st["seconds_reps"],
                                          mbp_per_s=st["mbp_per_s"], cmd=st["cmd"], calls_identical=st["calls_identical"])
            if lab.startswith("DGF"):
                r["table_row"] = rows[lab]
                if short:  # throughput without the one-time start-up; seconds stay the whole process
                    import dgf_startup
                    if dgf_rows.FINAL != "dgf_lean_cl1_edge":
                        raise SystemExit("released DGF model changed: re-profile its start-up (run_runtime_profile_variants.py)")
                    su = dgf_startup.startup_s("lean_cl1_edge")
                    r.update(startup_s=round(su, 4), seconds_without_startup=r["seconds"] - su,
                             seconds_reps_without_startup=[x - su for x in r["seconds_reps"]])
                    r["mbp_per_s"] = r["input"]["bp"] / 1e6 / r["seconds_without_startup"]
                    if lab == "DGF v3":  # GPU memory sampled every 20 ms (dgf_startup.gpu_peak_mib)
                        r["gpu_mem_tree_peak_mb_1s"] = r.get("gpu_mem_tree_peak_mb")
                        r["gpu_mem_tree_peak_mb"] = dgf_startup.gpu_peak_mib("lean_cl1_edge", cset)
            S[lab] = r
    for lab in RT_KEYS:
        have = [c for c in CC.SETS if lab in out["sets"][c]]
        if not have:
            continue
        F = {c: {p: J[c]["strata"]["all"]["callers"][rows[lab]]["full"][p]["F1"] for p in ("P0", "P1", "P2")}
             for c in have if lab in rows and rows[lab] in J[c]["strata"]["all"]["callers"]} or None
        out["rows"][lab] = dict(table_row=rows.get(lab), F1_all=F)
        if len(have) < len(CC.SETS):
            out["rows"][lab]["sets_run"] = have
    out["planned"] = {c: PLANNED_NOTE for c in planned if c not in out["rows"]}
    flagged = [(lab, c) for lab in out["rows"] for c in CC.SETS if out["sets"][c].get(lab, {}).get("not_idle_reps")]
    if flagged:
        out["note"] = out["note"].replace(IDLE_NOTE, IDLE_NOTE + ", EXCEPT " + ", ".join(
            f"{lab} on {c.upper()}" for lab, c in flagged) + " (not_idle_reps: other CPU / GPU load, so that wall is "
            "an upper bound)")
    if short:
        out["note"] = ("DGF rows: seconds = the whole process (as every caller); mbp_per_s WITHOUT DGF's one-time "
                       "start-up (startup_s, code/cami/dgf_startup.py; seconds_without_startup; only the throughput leaves out "
                       "the start-up). "
                       "Table 3 timing: every caller with a thread option at all logical CPUs (DGF "
                       "OMP_NUM_THREADS, pyrodigal -j, FragGeneScan -thread, gms2.pl --threads), MetaGeneMark-2 and "
                       "Glimmer3 single-threaded as supplied, all re-timed in one session by code/cami/run_maxthreads.py "
                       "(data/cami/maxthreads); Balrog and GeneLM keep their timed runs in data/cami/calls "
                       "(12 threads; timing_source). " + out["note"])
    json.dump(out, open(os.path.join(CC.D, "runtime_short.json" if short else "runtime.json"), "w"), indent=1)
    return out


def write_cut_tex(J, callers, base):
    """Write data/cami/tab_cami_cut.tex (Supplementary Table 1): P2 recall per gene class and false partial calls.

    MEGAHIT assembly, PAPER_SUBSET genomes, DGF with partial genes on; '--' = the caller makes no partial calls."""
    a = J["megahit"]["strata"]["all"]
    rows = [callers[0]] + [b for b in base if b in a["callers"]]
    P = {c: a["callers"][c]["full"]["P2"] for c in rows}
    makes = [c for c in rows if P[c]["fp_p5"] + P[c]["fp_p3"] > 0]  # GeneLM writes complete calls only
    rec = ("recall_complete", "recall_cut5", "recall_cut3")
    best = {k: max(round(P[c][k], 3) for c in rows) for k in rec}
    least = {k: min(P[c][k] for c in makes) for k in ("fp_p5", "fp_p3")}
    n = P[callers[0]]
    out = ["% GENERATED by code/cami/build_tables.py (write_cut_tex) from data/cami/results/megahit_"
           f"{PAPER_SUBSET}.json -- do not edit.",
           "% P2 recall per gene class and false 5'- / 3'-partial calls (fp_p5 / fp_p3), all contigs; bold = the "
           "highest recall among all callers and",
           "% the fewest false partial calls among the callers that make partial calls; '--' = the caller makes no "
           "partial calls.",
           "\\begin{tabular}{lcccrr}", "\\toprule",
           " & \\multicolumn{3}{c}{Recall, P2} & \\multicolumn{2}{c}{False partial calls} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}",
           " & Complete & 5$'$-cut & 3$'$-cut & 5$'$-partial & 3$'$-partial \\\\",
           f"Caller & {{\\footnotesize $n$ = {n['n_complete']:,}}} & {{\\footnotesize {n['n_cut5']:,}}} & "
           f"{{\\footnotesize {n['n_cut3']:,}}} & & \\\\", "\\midrule"]
    for c in rows:
        cells = []
        for k in rec:
            x = f"{P[c][k]:.3f}"
            cells.append(f"\\textbf{{{x}}}" if round(P[c][k], 3) == best[k] else x)
        for k in ("fp_p5", "fp_p3"):
            if c not in makes:
                cells.append("--")
                continue
            x = f"{P[c][k]:,}"
            cells.append(f"\\textbf{{{x}}}" if P[c][k] == least[k] else x)
        out.append(tex_label(c, callers) + " & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(CC.D, "tab_cami_cut.tex"), "w").write("\n".join(out) + "\n")


def main():
    J = {tag: load(tag) for tag in TITLES}
    missing = [t for t, v in J.items() if v is None]
    if missing:
        raise SystemExit(f"missing scorer output {missing}: run code/cami/score_cami.py first")
    render_current(J)
    print("wrote data/cami/{cami_p012.json, runtime.json, runtime_short.json, tab_cami_main_tp.tex, "
          "tab_cami_resources.tex, tab_cami_cut.tex}")


if __name__ == "__main__":
    main()
