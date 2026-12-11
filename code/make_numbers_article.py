#!/usr/bin/env python
"""Generate paper/numbers_article_gen.tex: the data-sourced macros of numbers_article.tex, from the result JSONs.

Called by code/make_numbers.py; no producer is re-run. Guards stop the build when a claim in the text no longer holds.

    python code/make_numbers_article.py
"""

from __future__ import annotations

import bisect
import json
import math
from decimal import ROUND_HALF_UP, Decimal
import os
import re
import sys

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SP = os.path.join(PAPER_ROOT, "data", "species_out")
G100 = os.path.join(PAPER_ROOT, "data", "heldout_g100", "out")
# CAMI II accuracy subset (= code/cami/build_tables.PAPER_SUBSET): genera absent from DGF's training data
CAMI_SUBSET = "novel_genus"
DEST = os.path.join(PAPER_ROOT, "paper", "numbers_article_gen.tex")
DGF_G100 = "lean_cl1_edge"  # production model's row in reranker_all_g100.json


def load(d, name):
    return json.load(open(os.path.join(d, name)))


def fx(x: float, n: int) -> str:
    """Fixed n decimals, round half up on the decimal value as stored in the JSON (0.7575 -> 0.758)."""
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def sig(x: float, n: int = 2) -> str:
    """n significant figures, keeping trailing zeros (0.80, 0.010)."""
    if x == 0:
        return "0"
    d = n - 1 - int(math.floor(math.log10(abs(x))))
    return f"{round(x, d):.{max(d, 0)}f}"


def mbps(x: float) -> str:  # >= 1 Mbp/s one decimal, below that two significant figures
    return fx(x, 1) if x >= 1 else sig(x)


def build() -> list[tuple[str, str, str]]:
    """[(macro, value, source comment)] in output order; section headers have macro == ''."""
    out: list[tuple[str, str, str]] = []

    def sec(title):
        out.append(("", "", title))

    def m(name, val, src):
        out.append((name, val, src))

    # ---- OPTIONAL process-wall throughput of the production model (not cited by the text)
    prof_path = os.path.join(SP, "runtime_profile.json")
    if os.path.exists(prof_path):
        cfg = json.load(open(prof_path))["configs"]
        sec("OPTIONAL process-wall throughput, production model only (runtime_profile.json -> configs[*]); "
            "not cited by the text")
        g, gp, mh = cfg["genome_off"], cfg["genome_on"], cfg["megahit_off"]
        m("frClMbpsWall", mbps(g["mbp_per_s_wall"]), f"genome_off.mbp_per_s_wall = {g['mbp_per_s_wall']}")
        m("frClWallMs", fx(g["wall_ms"], 0), f"genome_off.wall_ms = {g['wall_ms']}")
        m("frClRunMs", fx(g["run_ms"], 0), f"genome_off.run_ms = {g['run_ms']}")
        m("frClMbpsWallPartial", mbps(gp["mbp_per_s_wall"]), f"genome_on.mbp_per_s_wall = {gp['mbp_per_s_wall']}")
        m("mhClMbpsWall", mbps(mh["mbp_per_s_wall"]), f"megahit_off.mbp_per_s_wall = {mh['mbp_per_s_wall']}")
        m("mhClWallS", fx(mh["wall_ms"] / 1000, 1), f"megahit_off.wall_ms = {mh['wall_ms']}")
        # whole-process wall with the re-ranker and partial genes on
        m("frClWallS", fx(gp["wall_ms"] / 1000, 2), f"genome_on.wall_ms / 1000 = {gp['wall_ms']}")

    # ---- process-wall stage profile: the scoring share on the assembly (not printed)
    prof = load(SP, "runtime_profile.json")
    sec("Process-wall stage profile (runtime_profile.json -> configs[megahit_*].stages[scoring].pct_wall, inputs)")
    share = {c: next(s["pct_wall"] for s in prof["configs"][c]["stages"] if s["key"] == "scoring")
             for c in ("megahit_off", "megahit_on")}
    m("profMhScorePct", fx(sum(share.values()) / len(share), 0),
      "mean over partial genes off/on of the scoring share, " + ", ".join(f"{c} {x}" for c, x in share.items()))
    m("mhMbp", fx(prof["inputs"]["megahit"]["bp"] / 1e6, 0), f"inputs.megahit.bp = {prof['inputs']['megahit']['bp']}")
    # scoring split into upstream encoder and per-candidate work (scoring_split.json; not printed)
    sc = load(SP, "scoring_split.json")
    sec("Scoring split (scoring_split.json -> median): upstream encoder vs per-candidate work, share of scoring")
    for tag, inp in (("Genome", "genome"), ("Mh", "megahit")):
        m(f"scEnc{tag}Pct", fx(100 * sc["median"][inp]["encode_frac"], 0), f"{inp}: encode / sp_score")
        m(f"scCand{tag}Pct", fx(100 * sc["median"][inp]["fusion_frac"], 0), f"{inp}: fusion(+gather+H2D) / sp_score")
    shm = next(s_["pct_wall"] for s_ in prof["configs"]["megahit_on"]["stages"] if s_["key"] == "scoring")
    m("scEncMhWallPct", fx(shm * sc["median"]["megahit"]["encode_frac"], 0),
      f"upstream encoder share of the MEGAHIT process wall, partial genes on: scoring {shm}% x encode fraction")
    m("scReps", str(sc["reps"]), "sub-timed runs per input")

    # ---- CAMI II marine: P2 F1 over all contigs, and process wall time on the MEGAHIT assembly
    cami_p = os.path.join(PAPER_ROOT, "data", "cami", "cami_p012.json")
    if os.path.exists(cami_p):
        cami_j = json.load(open(cami_p))
        cami = cami_j["sets"]
        fig_only = set(cami_j.get("figure_only", []))  # never the "strongest baseline"
        crt = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime.json")))["sets"]
        if f"({CAMI_SUBSET})" not in json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime.json"))).get("note", ""):
            raise SystemExit(f"runtime.json was built over another subset than {CAMI_SUBSET}: rerun code/cami/build_tables.py")
        sub = {st: cami[f"{st}_{CAMI_SUBSET}"] for st in ("gsa", "megahit")}
        sec(f"CAMI II marine, {CAMI_SUBSET} genomes (data/cami/cami_p012.json sets[<set>_{CAMI_SUBSET}].all.callers[*])")
        for name, st, caller in (("camiGsaDgf", "gsa", "DGF lean_cl1_edge + v3 bundle"),
                                 ("camiGsaProdM", "gsa", "Prodigal meta"),
                                 ("camiMhDgf", "megahit", "DGF lean_cl1_edge + v3 bundle"),
                                 ("camiMhProdM", "megahit", "Prodigal meta")):
            v = sub[st]["all"]["callers"][caller]["P2"]["F1"]
            m(name, fx(v, 3), f"{st}_{CAMI_SUBSET}.all.{caller}.P2.F1 = {v:.4f}")
        # strongest baseline per assembly
        disp = {"MetaGeneMark2": "MetaGeneMark-2", "Prodigal meta": "Prodigal (meta)"}
        for pre, st in (("camiGsa", "gsa"), ("camiMh", "megahit")):
            cs = {c: v["P2"]["F1"] for c, v in sub[st]["all"]["callers"].items()
                  if not c.startswith("DGF") and c not in fig_only and v.get("P2", {}).get("F1") is not None}
            best = max(cs, key=cs.get)
            m(pre + "Best", fx(cs[best], 3), f"{st}_{CAMI_SUBSET}.all: best baseline P2.F1 = {best} {cs[best]:.4f}")
            m(pre + "BestName", disp.get(best, best), f"{st}_{CAMI_SUBSET}.all: argmax baseline P2.F1 over {sorted(cs)}")
            if st == "gsa" and best != "Prodigal meta":  # named in words in the Results
                raise SystemExit(f"CAMI GSA: the strongest baseline is {best}, not Prodigal meta; reword the Results "
                                 "(Metagenomic evaluation)")
        # P1 (complete genes only): DGF with partial-gene calling on and off, and the strongest baseline per assembly
        for pre, st in (("camiGsa", "gsa"), ("camiMh", "megahit")):
            C = sub[st]["all"]["callers"]
            for suf, caller in (("PoneDgf", "DGF lean_cl1_edge + v3 bundle"), ("PoneDgfOff", "DGF lean_cl1_edge v0 (partial off)")):
                v = C[caller]["P1"]["F1"]
                m(pre + suf, fx(v, 3), f"{st}_{CAMI_SUBSET}.all.{caller}.P1.F1 = {v:.4f}")
            v = C["DGF lean_cl1_edge v0 (partial off)"]["P2"]["F1"]
            m(pre + "DgfOff", fx(v, 3), f"{st}_{CAMI_SUBSET}.all.DGF lean_cl1_edge v0 (partial off).P2.F1 = {v:.4f}")
            cs = {c: v["P1"]["F1"] for c, v in C.items()
                  if not c.startswith("DGF") and c not in fig_only and v.get("P1", {}).get("F1") is not None}
            best = max(cs, key=cs.get)
            m(pre + "PoneBest", fx(cs[best], 3), f"{st}_{CAMI_SUBSET}.all: best baseline P1.F1 = {best} {cs[best]:.4f}")
            m(pre + "PoneBestName", disp.get(best, best), f"{st}_{CAMI_SUBSET}.all: argmax baseline P1.F1 over {sorted(cs)}")
        # genus-novel genomes (not printed); guard: every paired DGF - baseline interval excludes zero
        sec("CAMI II marine, genus-novel genomes (data/cami/results/<set>_novel_genus.json strata.all)")
        D = "DGF lean_cl1_edge + v3 bundle"
        for pre, st in (("camiGsaGenus", "gsa"), ("camiMhGenus", "megahit")):
            R = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "results", f"{st}_novel_genus.json")))["strata"]["all"]
            m(pre + "N", str(R["n_genomes"]), f"{st}_novel_genus.all.n_genomes")
            m(pre + "PoneDgf", fx(R["callers"][D]["full"]["P1"]["F1"], 3), f"{st}_novel_genus.all.{D}.full.P1.F1")
            cs = {c: v["full"]["P1"]["F1"] for c, v in R["callers"].items() if not c.startswith("DGF") and c not in fig_only}
            best = max(cs, key=cs.get)
            m(pre + "PoneBest", fx(cs[best], 3), f"{st}_novel_genus.all: best baseline P1.F1 = {best} {cs[best]:.4f}")
            m(pre + "PoneBestName", disp.get(best, best), f"{st}_novel_genus.all: argmax baseline P1.F1")
            bad = [(k, p) for k, v in R["paired_dF1_genome_boot"].items() if k.startswith(D + " - ")
                   for p in ("P1", "P2") if v[p]["ci"][0] <= 0]
            if bad:
                raise SystemExit(f"genus-novel CAMI: a paired DGF - baseline interval includes zero: {bad}")
        # guard: the two self-training callers trail both metagenomic modes on MEGAHIT under P1
        Cm = sub["megahit"]["all"]["callers"]
        for name, c in (("camiMhGmsPone", "GeneMarkS-2"), ("camiMhProdSPone", "Prodigal single"),
                        ("camiMhProdMPone", "Prodigal meta")):
            m(name, fx(Cm[c]["P1"]["F1"], 3), f"megahit_{CAMI_SUBSET}.all.{c}.P1.F1")
        # guard: the subset P1 values the abstract quotes rank and match (within 0.005) as on the whole assembly
        Cw = cami["megahit"]["all"]["callers"]
        q = ("DGF lean_cl1_edge + v3 bundle", "MetaGeneMark2", "Prodigal meta")
        for C_ in (Cw, Cm):
            if [C_[c]["P1"]["F1"] for c in q] != sorted((C_[c]["P1"]["F1"] for c in q), reverse=True):
                raise SystemExit("CAMI MEGAHIT: DGF > MetaGeneMark-2 > Prodigal (meta) does not hold under P1; "
                                 "reword the abstract")
        if any(abs(Cw[c]["P1"]["F1"] - Cm[c]["P1"]["F1"]) >= 0.005 for c in q[1:]) or Cm[q[0]]["P1"]["F1"] > Cw[q[0]]["P1"]["F1"]:
            raise SystemExit(f"CAMI MEGAHIT: whole-assembly P1 F1 does not match the {CAMI_SUBSET} subset; "
                             "name the subset in the abstract")
        SELF, META = ("Prodigal single", "GeneMarkS-2"), ("Prodigal meta", "MetaGeneMark2")
        if not max(Cm[c]["P1"]["F1"] for c in SELF) < min(Cm[c]["P1"]["F1"] for c in META):
            raise SystemExit("self-trained vs metagenomic check: a self-training caller is not behind both metagenomic modes "
                             "on MEGAHIT (Introduction)")
        fdg = json.load(open(os.path.join(PAPER_ROOT, "data", "heldout_g100", "out", "figure_data.json")))
        pan = sorted(fdg["DGF_cl1_edge_gbm"])

        def _spf(k):
            d, e, n = (sum(fdg[k][g]["sp"][i] for g in pan if fdg[k][g].get("sp")) for i in range(3))
            return 2 * (e / d) * (e / n) / (e / d + e / n)
        base = {k: _spf(k) for k in ("Prodigal single", "GeneMarkS2", "Prodigal meta", "MetaGeneMark2", "GeneLM",
                                     "Glimmer3", "FragGeneScan", "Balrog")}
        if set(sorted(base, key=base.get)[-2:]) != {"Prodigal single", "GeneMarkS2"}:
            raise SystemExit(f"curated-start check: the two strongest baselines are not the self-training ones: {base}")
        # guard: DGF leads every baseline in every contig-length stratum, both assemblies, P1 and P2
        lost = [(st, s, p) for st in ("gsa", "megahit") for s, r in sub[st].items() if s != "all"
                for p in ("P1", "P2")
                if r["callers"]["DGF lean_cl1_edge + v3 bundle"][p]["F1"]
                <= max(v[p]["F1"] for c, v in r["callers"].items()
                       if not c.startswith("DGF") and v.get(p, {}).get("F1") is not None)]
        if lost:
            raise SystemExit(f"CAMI: DGF does not lead every stratum (lost {lost}); fix the Results sentence")
        rtj = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime.json")))["sets"]
        sec("Balrog crashes on CAMI II (runtime.json sets.<set>.Balrog.driver: contigs scored as no calls)")
        # the text names Balrog crashes on gold-standard contigs only
        if rtj["megahit"]["Balrog"]["driver"]["n_crashed"]:
            raise SystemExit("CAMI: Balrog crashed on MEGAHIT contigs; reword Supplementary Table 4")
        drv = rtj["gsa"]["Balrog"]["driver"]
        m("camiBalCrashN", f"{drv['n_crashed']:,}", "gsa Balrog contigs that crashed the tool (scored as no calls)")
        m("camiBalCrashKb", fx(drv["crashed_bp"] / 1e3, 0), f"their length, kb (crashed_bp = {drv['crashed_bp']})")
        sec("CAMI II marine genomes scored (cami_p012.json sets[*].all.n_genomes / n_contigs / bp)")
        for pre, st in (("camiGsa", "gsa"), ("camiMh", "megahit")):
            al, nv = cami[st]["all"], sub[st]["all"]
            m(pre + "Genomes", str(al["n_genomes"]), f"{st}.all.n_genomes")
            m(pre + "NovelGenomes", str(nv["n_genomes"]), f"{st}_{CAMI_SUBSET}.all.n_genomes")
            m(pre + "ExclGenomes", str(al["n_genomes"] - nv["n_genomes"]), f"{st}: genomes outside {CAMI_SUBSET}")
            m(pre + "NovelContigs", f"{nv['n_contigs']:,}".replace(",", "{,}"), f"{st}_{CAMI_SUBSET}.all.n_contigs")
            m(pre + "NovelMbp", fx(nv["bp"] / 1e6, 0), f"{st}_{CAMI_SUBSET}.all.bp = {nv['bp']}")
        import numpy as np
        # the speed variants' accuracy on the MEGAHIT subset
        _vr = load(os.path.join(PAPER_ROOT, "data", "cami", "variants", "results"), f"megahit_{CAMI_SUBSET}.json")
        _vr = _vr["strata"]["all"]
        if _vr["n_contigs"] != sub["megahit"]["all"]["n_contigs"]:
            raise SystemExit(f"CAMI speed variants: scored on other contigs than the MEGAHIT {CAMI_SUBSET} subset")
        # guard: the narrowest variant's P2 F1 is below the released model's
        sec(f"CAMI II speed variants, MEGAHIT {CAMI_SUBSET} subset "
            f"(data/cami/variants/results/megahit_{CAMI_SUBSET}.json)")
        _fv = _vr["callers"]["DGF lean_cl1_edge_fast_c004w16 + v3 bundle"]["full"]["P2"]["F1"]
        assert _fv < sub["megahit"]["all"]["callers"]["DGF lean_cl1_edge + v3 bundle"]["P2"]["F1"]
        m("camiMhFastPtwo", fx(_fv, 3), f"variants megahit_{CAMI_SUBSET}.all.c004w16 + v3 bundle.P2.F1 = {_fv:.4f}")
        # CAMI timing: the max-thread re-run (runtime_short.json)
        rs_p = os.path.join(PAPER_ROOT, "data", "cami", "runtime_short.json")
        if os.path.exists(rs_p):
            ms = json.load(open(rs_p))["sets"]["megahit"]
            sec("CAMI II MEGAHIT, max-thread re-run of Table 3 (data/cami/runtime_short.json sets.megahit)")
            d_s = ms["DGF v3"]["seconds"]  # the whole process, start-up included
            # throughput ratios use DGF's wall without its one-time start-up (d_c)
            if "seconds_without_startup" not in ms["DGF v3"]:
                raise SystemExit("runtime_short.json predates times-with-start-up: rerun code/cami/build_tables.py")
            d_c = ms["DGF v3"]["seconds_without_startup"]
            for name, lab in (("mtMhDgfThreads", "DGF v3"), ("mtMhProdMThreads", "Prodigal meta"),
                              ("mtMhGmsThreads", "GeneMarkS-2"), ("mtMhFgsThreads", "FragGeneScan")):
                m(name, str(ms[lab]["threads"]), f"runtime_short megahit.{lab}.threads")
            # mean busy CPUs (not printed); guard: one thread setting for every caller that takes one
            if ms["Prodigal meta"]["threads"] != ms["GeneMarkS-2"]["threads"]:
                raise SystemExit("max-thread MEGAHIT: Prodigal meta and GeneMarkS-2 thread settings differ; reword the "
                                 "Extended Data Table 3 caption")
            for name, lab in (("mtMhProdMCpus", "Prodigal meta"), ("mtMhGmsCpus", "GeneMarkS-2")):
                m(name, fx(ms[lab]["cpu_percent_median"] / 100, 1), f"runtime_short megahit.{lab}.cpu_percent_median / 100")
            m("mtMhDgfS",fx(d_s, 1), "runtime_short megahit.DGF v3.seconds")
            m("mtMhDgfMbps", fx(ms["DGF v3"]["mbp_per_s"], 1), "runtime_short megahit.DGF v3.mbp_per_s")
            m("mtMhProdMSfine", fx(ms["Prodigal meta"]["seconds"], 1), "runtime_short megahit.Prodigal meta.seconds")
            sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
            import build_tables  # Table 3's throughput rounding
            m("mtMhProdMMbps", build_tables.mbps(ms["Prodigal meta"]["mbp_per_s"]),
              "runtime_short megahit.Prodigal meta.mbp_per_s, rounded as in Table 3 (build_tables.mbps)")
            m("mtMhGmsHfine", fx(ms["GeneMarkS-2"]["seconds"] / 3600, 2), "runtime_short megahit.GeneMarkS-2.seconds / 3600")
            bases = {k: v["seconds"] for k, v in ms.items() if not k.startswith("DGF")}
            fb = min(bases, key=bases.get)
            if fb != "Prodigal meta":  # named in the Results
                raise SystemExit(f"max-thread MEGAHIT: the fastest baseline is {fb}; reword the Results (Metagenomic "
                                 "evaluation)")
            m("mtMhFastestBaseName", disp.get(fb, fb), f"runtime_short megahit: fastest baseline over {sorted(bases)}")
            m("mtMhVsFastestBase", fx(bases[fb] / d_c, 1),
              f"throughput ratio: runtime_short megahit {fb} {bases[fb]} s / DGF v3 {d_c:.4f} s (without start-up)")
            for name, lab in (("mtMhVsProdMfine", "Prodigal meta"), ("mtMhVsProdS", "Prodigal single"),
                              ("mtMhVsFgs", "FragGeneScan"), ("mtMhVsMgm", "MetaGeneMark2")):
                m(name, fx(ms[lab]["seconds"] / d_c, 1),
                  f"throughput ratio: runtime_short megahit {lab} {ms[lab]['seconds']} s / DGF v3 {d_c:.4f} s (without start-up)")
            m("mtMhVsGms", f"{sig(ms['GeneMarkS-2']['seconds'] / d_c, 2)}",
              "throughput ratio: runtime_short megahit GeneMarkS-2 / DGF v3 seconds without start-up")
            vp = os.path.join(PAPER_ROOT, "data", "cami", "maxthreads", "variants", "calls", "megahit",
                              "dgf_cpp_lean_cl1_edge_fast_c004w16_v3.npz")
            vm = json.loads(str(np.load(vp)["meta"]))
            if vm["input"] != ms["DGF v3"]["input"]:
                raise SystemExit("max-thread c004w16 run: input differs from the DGF v3 run")
            # throughput without the one-time start-up (dgf_startup.py), times with it
            sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "cami"))
            import dgf_startup
            if "startup_s" not in ms["DGF v3"]:
                raise SystemExit("runtime_short.json predates the start-up exclusion: rerun code/cami/build_tables.py")
            v_s = vm["seconds"] - dgf_startup.startup_s("lean_cl1_edge_fast_c004w16")
            v_mbps = vm["input"]["bp"] / 1e6 / v_s
            m("mtMhFastMbps", fx(v_mbps, 0), f"maxthreads c004w16 v3 without start-up: {vm['input']['bp']} bp / {v_s:.4f} s")
            m("mtMhFastS", fx(vm["seconds"], 1), f"maxthreads c004w16 v3: {vm['seconds']} s (whole process)")
            m("mtMhFastVsDgf", fx(d_c / v_s, 1), f"throughput ratio: DGF v3 {d_c:.4f} s / c004w16 {v_s:.4f} s (both without start-up)")
            # the width-16 variant, compared in the text with MetaGeneMark-2 and Prodigal (meta)
            vp16 = os.path.join(PAPER_ROOT, "data", "cami", "maxthreads", "variants", "calls", "megahit",
                                "dgf_cpp_lean_cl1_edge_fast_c016w24_v3.npz")
            vm16 = json.loads(str(np.load(vp16)["meta"]))
            if vm16["input"] != ms["DGF v3"]["input"]:
                raise SystemExit("max-thread c016w24 run: input differs from the DGF v3 run")
            s16 = vm16["seconds"] - dgf_startup.startup_s("lean_cl1_edge_fast_c016w24")
            m("mtMhSixteenMbps", fx(vm16["input"]["bp"] / 1e6 / s16, 0),
              f"maxthreads c016w24 v3 without start-up: {vm16['input']['bp']} bp / {s16:.4f} s")
            m("mtMhSixteenVsProdM", fx(ms["Prodigal meta"]["seconds"] / s16, 0),
              f"throughput ratio: Prodigal meta {ms['Prodigal meta']['seconds']} s / c016w24 {s16:.4f} s (without start-up)")
            m("mtMhSixteenVsMgm", fx(ms["MetaGeneMark2"]["seconds"] / s16, 0),
              f"throughput ratio: MetaGeneMark2 {ms['MetaGeneMark2']['seconds']} s / c016w24 {s16:.4f} s (without start-up)")
            _c16 = _vr["callers"]["DGF lean_cl1_edge_fast_c016w24 + v3 bundle"]["full"]
            _mh = sub["megahit"]["all"]["callers"]
            for _p in ("P1", "P2"):  # guard: above Prodigal (meta), within 0.005 of MetaGeneMark-2
                if not (_c16[_p]["F1"] > _mh["Prodigal meta"][_p]["F1"]
                        and abs(_c16[_p]["F1"] - _mh["MetaGeneMark2"][_p]["F1"]) < 0.005):
                    raise SystemExit(f"c016w24 {_p}: not 'comparable to MetaGeneMark-2, above Prodigal meta'")
                m(f"camiMhSixteenP{'one' if _p == 'P1' else 'two'}", fx(_c16[_p]["F1"], 3),
                  f"variants megahit_{CAMI_SUBSET}.all.c016w24 + v3 bundle.{_p}.F1 = {_c16[_p]['F1']:.4f}")
            su = dgf_startup.all_startups()
            m("mtDgfStartupLo", fx(min(su.values()), 2), f"DGF start-up per process, lowest of {sorted(su)}")
            m("mtDgfStartupHi", fx(max(su.values()), 2), "DGF start-up per process, highest (dgf_startup.py)")
            # untimed GPU warm-up runs per timed DGF run; guard: the same count > 0 for every DGF timing
            mtd = os.path.join(PAPER_ROOT, "data", "cami", "maxthreads")
            wn = {}
            for cs in ("gsa", "megahit"):
                for f in (["calls/%s/dgf_cpp_lean_cl1_edge_v%d.npz" % (cs, v) for v in (0, 3)]
                          + ["variants/calls/%s/dgf_cpp_lean_cl1_edge_fast_%s_v3.npz" % (cs, w)
                             for w in ("c048", "c016w24", "c004w16")]):
                    runs = json.loads(str(np.load(os.path.join(mtd, f))["meta"]))["timing"]["runs"]
                    wn[f] = sorted({(r.get("warmup") or {}).get("runs", 0) for r in runs})
            if len({tuple(x) for x in wn.values()}) != 1 or len(next(iter(wn.values()))) != 1 or not wn[f][0]:
                raise SystemExit(f"max-thread DGF runs: warm-up runs per timed run {wn}; expected one "
                                 "count > 0 (re-time with run_maxthreads.py --groups dgf,variants --gpu-warmup N)")
            m("mtDgfWarmupN", str(wn[f][0]), "maxthreads DGF v0/v3 + c048/c016w24/c004w16 v3, both sets: timing.runs[].warmup.runs")
        # DGF's start-up per process from the profile's start-up stages (MEGAHIT, partial genes on; not printed)
        st_ = {x["key"]: x["ms"] for x in prof["configs"]["megahit_on"]["stages"] if x["key"].startswith("startup_")}
        m("profMhStartupS", fx(sum(st_.values()) / 1000, 2), f"runtime_profile megahit_on: sum of {sorted(st_)} ms")
        m("profMhStartupCudaS", fx(st_["startup_cuda"] / 1000, 2), "runtime_profile megahit_on: startup_cuda ms")
        sec("CAMI II marine inputs (runtime.json sets[*].<any caller>.input; provenance_study.json n_eligible_genomes)")
        for name, st in (("camiGsa", "gsa"), ("camiMh", "megahit")):
            inp = next(x["input"] for x in crt[st].values() if x.get("input"))
            m(name + "Contigs", f"{inp['contigs']:,}".replace(",", "{,}"), f"{st} input.contigs = {inp['contigs']}")
            m(name + "Mbp", fx(inp["bp"] / 1e6, 0), f"{st} input.bp = {inp['bp']}")
        # bases of the whole pooled MEGAHIT assembly (CAMI raw data, md5 74d699f8a9c5aaaa8cf93d9932e13bea)
        m("camiMhAllMbp", fx(952_783_455 / 1e6, 0), "whole pooled MEGAHIT assembly bp = 952783455")
        pst =json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "provenance_study.json")))
        m("camiNgenomes", str(pst["eligible"]["n_eligible_genomes"]), "provenance_study.json eligible.n_eligible_genomes")

    # ---- coding re-ranker deltas (genus panel; not printed)
    rra = load(G100, "reranker_all_g100.json")
    sec("Speed variants, RefSeq micro-F1 on the genus panel, re-ranker on (reranker_all_g100.json -> <stem>.gb.micro)")
    for stem_sfx, mac in (("", "frClRefF"), ("_fast_c048", "frFoEightRefF"), ("_fast_c032", "frThTwoRefF"),
                          ("_fast_c016w24", "frOneSixRefF"), ("_fast_c008w24", "frOhEightRefF"),
                          ("_fast_c008w12", "frOhTwelveRefF"), ("_fast_c004w16", "frOhFourRefF")):
        st = DGF_G100 + stem_sfx
        m(mac, fx(rra[st]["gb"]["micro"], 3), f"{st}.gb.micro = {rra[st]['gb']['micro']}")
    rr = load(G100, "reranker_all_g100.json")[DGF_G100]
    sec(f"Coding re-ranker deltas (reranker_all_g100.json -> {DGF_G100})")
    m("gDgfFNoRerank", fx(rr['no']['micro'], 3), "no.micro")
    m("gDgfMacroNoRerank", fx(rr['no']['macro'], 3), "no.macro")
    m("gShortNoRerank", fx(rr['no']['bins']['0-150'], 3), f"no.bins[0-150] = {rr['no']['bins']['0-150']}")
    m("gShortRerank", fx(rr['gb']['bins']['0-150'], 3), f"gb.bins[0-150] = {rr['gb']['bins']['0-150']}")
    tiny = load(G100, "reranker_all_g100.json")[DGF_G100 + "_fast_c008w24"]["gb"]["micro"]
    m("gTinyF", fx(tiny, 3), f"{DGF_G100}_fast_c008w24.gb.micro (the \\ckptTinyParams variant, re-ranker on)")

    # ---- curated E. coli K-12 record
    eco = load(SP, "ecocyc.json")
    sec("Curated E. coli K-12 MG1655 record (ecocyc.json)")
    m("ecoNgt", f"{eco['n_gt']:,}", "n_gt")
    m("ecoProdM", fx(eco['Prodigal meta']['F1'], 3), f'"Prodigal meta".F1 = {eco["Prodigal meta"]["F1"]}')
    m("ecoProdS", fx(eco['Prodigal single']['F1'], 3), f'"Prodigal single".F1 = {eco["Prodigal single"]["F1"]}')

    # ---- precision-recall figure (Extended Data Fig. 2), from the files the figure draws
    def load_fig(name):
        return load(G100, name), os.path.relpath(os.path.join(G100, name), PAPER_ROOT)

    (roc, roc_src), (bench, bench_src) = load_fig("roc.json"), load_fig("bench100.json")
    genelm, _ = load_fig("genelm_full.json")
    sec(f"Precision-recall, RefSeq ({roc_src}, {bench_src}, genelm_full.json): DGF's curve from the stored ROC")
    rs = roc["RefSeq"]
    tpr = [float(t) for t in rs["tpr"]]
    tp = [t * rs["n_pos"] for t in tpr]
    fp = [f * rs["n_neg"] for f in rs["fpr"]]
    dgf = sorted((t, (a / (a + b)) if a + b > 0 else 1.0) for t, a, b in zip(tpr, tp, fp))
    m("prRecallCeil", fx(max(tpr), 3), f"max RefSeq tpr = {max(tpr)} (genes whose start is the one kept at their stop)")
    gv = genelm.get("GeneLM", genelm)
    m("prGlmN", str(gv["n_genomes"]), "genelm_full.json GeneLM.n_genomes (the genomes behind its PR curve)")
    # GeneLM's curve must be on the same 100-genome panel as the others
    panel = {f[:-4] for f in os.listdir(os.path.join(PAPER_ROOT, "data", "heldout_g100", "panel100")) if f.endswith(".gff")}
    if set(genelm.get("subset", [])) != panel:
        raise SystemExit(f"genelm_full.json subset ({len(genelm.get('subset', []))} genomes) is not the "
                         f"{len(panel)}-genome panel: rerun code/producers/run_genelm_full.py with DGF_EVAL_DIR=panel100")

    def interp(xs, ys, x):  # piecewise-linear, xs ascending (numpy.interp without numpy)
        i = bisect.bisect_left(xs, x)
        if i == 0:
            return ys[0]
        if i == len(xs):
            return ys[-1]
        w = (x - xs[i - 1]) / (xs[i] - xs[i - 1]) if xs[i] > xs[i - 1] else 1.0
        return ys[i - 1] + w * (ys[i] - ys[i - 1])

    dr, dp = [r for r, _ in dgf], [p for _, p in dgf]
    cross = {}
    for key, box in (("GeneMarkS2", bench), ("Prodigal single", bench), ("Prodigal meta", bench),
                     ("MetaGeneMark2", bench), ("GeneLM", genelm)):  # the RefSeq curves fig_pr_supp draws
        cur = sorted(map(tuple, (box.get(key) or {}).get("pr_curve") or []))
        if not cur:
            continue
        br, bp = [r for r, _ in cur], [p for _, p in cur]
        hi = min(br[-1], dr[-1])
        grid = [0.05 + (hi - 0.05) * i / 20000 for i in range(20001)]  # above the noisy low-recall end
        above = [interp(dr, dp, x) >= interp(br, bp, x) for x in grid]
        # the recall above which the baseline's precision exceeds DGF's to the end of the shared support
        if not above[-1]:
            j = len(above) - 1
            while j > 0 and not above[j - 1]:
                j -= 1
            cross[key] = grid[j]
    if not cross:
        raise SystemExit("roc.json / bench100.json: no baseline PR curve crosses DGF's")
    m("prCrossR", fx(min(cross.values()), 2), "lowest recall above which a baseline's precision exceeds DGF's: "
      + ", ".join(f"{k} {v:.4f}" for k, v in cross.items()))

    # ---- P values in LaTeX scientific notation (the sections below)
    def sci(p: float) -> str:  # LaTeX math scientific notation, two significant figures
        mant, ex = f"{p:.1e}".split("e")
        return f"{mant}\\times10^{{{int(ex)}}}"

    # ---- Ribo-RET experimental start benchmark (code/ribo_ret/score_tis.py)
    rt = load(os.path.join(PAPER_ROOT, "data", "ribo_ret"), "tis_ribo_ret.json")
    C = rt["callers"]
    sec("Ribo-RET initiation sites (data/ribo_ret/tis_ribo_ret.json)")
    m("rretN", f"{rt['truth']['n_resolved']:,}", "truth.n_resolved")
    m("rretMultiN", f"{rt['truth']['n_stops_multi_candidate']:,}", "truth.n_stops_multi_candidate")
    m("rretCommonN", f"{rt['common_all_callers_n']:,}", "common_all_callers_n")
    dfn = rt["truth"]["definition"]
    m("rretWin", str(dfn["window_nt"]), "definition.window_nt")
    m("rretMinReads", str(dfn["headline_min_reads"]), "definition.headline_min_reads")
    m("rretDomPct", fx(100 * dfn["headline_dominance"], 0), "definition.headline_dominance")
    # read processing record (code/ribo_ret/record_processing.py)
    rp = load(os.path.join(PAPER_ROOT, "data", "ribo_ret", "processing"), "processing.json")
    m("rretTrimmed", f"{rp['trimmed_reads']:,}", "processing.json trimmed_reads (cutadapt output, 22-45 nt)")
    m("rretAligned", f"{rp['aligned_reads']:,}", "processing.json aligned_reads (primary, MAPQ >= 3)")
    m("rretKeptReads", f"{rp['kept_reads']:,}", "processing.json kept_reads (= inputs.json ret_psites_total)")
    m("rretLenLo", str(rp["kept_lengths_nt"][0]), "processing.json kept_lengths_nt (>= 20,000 aligned reads)")
    m("rretLenHi", str(rp["kept_lengths_nt"][1]), "processing.json kept_lengths_nt")
    m("rretOffLo", str(rp["offsets_nt"][0]), "processing.json offsets_nt (5'-end shift, searched 4-21 nt)")
    m("rretOffHi", str(rp["offsets_nt"][1]), "processing.json offsets_nt")
    m("rretCalStarts", f"{rp['calibration_starts']:,}", "processing.json calibration_starts (annotated CDS starts)")
    m("rretCutadaptVer", rp["cutadapt"]["version"], "processing.json cutadapt.version")
    m("rretMappyVer", rp["aligner"]["version"], "processing.json aligner.version")
    for mac, k in (("Dgf", "DGF"), ("ProdS", "Prodigal_single"), ("ProdM", "Prodigal_meta"), ("Gms", "GeneMarkS2"),
                   ("Mgm", "MetaGeneMark2"), ("Glim", "Glimmer3"), ("Fgs", "FragGeneScan"), ("Bal", "Balrog"),
                   ("Glm", "GeneLM"), ("Ref", "RefSeq")):
        # RefSeq is outside the common-set definition: on the common stops it annotates (common_called)
        cs = C[k].get("common_called") or C[k]["common_all_callers"]
        m("rret" + mac, fx(100 * cs["accuracy"], 1), f"{k}.{'common_called' if 'common_called' in C[k] else 'common_all_callers'}"
          f".accuracy")
        pv = (C[k].get("paired_vs_DGF") or {})
        if "holm_p" in pv:
            m("rretP" + mac, sci(pv["holm_p"]), f"{k}.paired_vs_DGF.holm_p = {pv['holm_p']:.3g}")
    m("rretRefAnnN", f"{C['RefSeq']['common_called']['n']:,}", "RefSeq.common_called.n: common stops RefSeq annotates")
    base = [k for k in C if "holm_p" in (C[k].get("paired_vs_DGF") or {})]
    # guards: DGF ahead of all 8 baselines (significant for all but GeneLM), no significant difference from RefSeq
    ns = [k for k in base if C[k]["paired_vs_DGF"]["holm_p"] >= 0.05]
    if len(base) != 8 or ns != ["GeneLM"]:
        raise SystemExit(f"Ribo-RET: expected 8 baselines, all but GeneLM significant; got {base}, "
                         f"not significant {ns}")
    if any(C[k]["common_all_callers"]["accuracy"] >= C["DGF"]["common_all_callers"]["accuracy"] for k in base):
        raise SystemExit("Ribo-RET: expected every baseline behind DGF on the common stops")
    if C["RefSeq"]["paired_vs_DGF"]["mcnemar_exact_p"] < 0.05:
        raise SystemExit("Ribo-RET: expected no significant difference between DGF and the RefSeq annotation")
    sigb = [k for k in base if k not in ns]
    m("rretPMax", sci(max(C[k]["paired_vs_DGF"]["holm_p"] for k in sigb)), f"max holm_p over {sigb}")
    m("rretPGlmPlain", f"{C['GeneLM']['paired_vs_DGF']['holm_p']:.2f}", "GeneLM.paired_vs_DGF.holm_p (= unadjusted)")
    # guards: DGF has the highest start P, R and F1, and is right more often than each baseline on shared stops
    sp = {k: C[k]["start_prf_all_resolved"] for k in C}
    for q in ("P", "R", "F1"):
        if any(sp[k][q] >= sp["DGF"][q] for k in base):
            raise SystemExit(f"Ribo-RET: a baseline matches or exceeds DGF's start {q} over the resolved stops")
    if any(C[k]["paired_vs_DGF"]["dgf_only_correct"] <= C[k]["paired_vs_DGF"]["baseline_only_correct"] for k in base):
        raise SystemExit("Ribo-RET: expected DGF right more often than every baseline on the stops both call")
    for mac, k in (("Dgf", "DGF"), ("ProdS", "Prodigal_single"), ("ProdM", "Prodigal_meta"), ("Gms", "GeneMarkS2"),
                   ("Mgm", "MetaGeneMark2"), ("Glm", "GeneLM"), ("Ref", "RefSeq")):
        m("rretF" + mac, fx(sp[k]["F1"], 3), f"{k}.start_prf_all_resolved.F1 = {sp[k]['F1']:.5f}")
    nr = rt["no_refseq_gene"]
    m("rretNoRefN", str(nr["n"]), "no_refseq_gene.n: resolved stops without a RefSeq gene")
    m("rretNoRefCalledMax", str(max(nr["called_by"].values())), "no_refseq_gene.called_by: most any caller calls")
    gl = C["GeneLM"]["paired_vs_DGF"]
    m("rretWinsGlm", str(gl["dgf_only_correct"]), "GeneLM.paired_vs_DGF.dgf_only_correct")
    m("rretLossGlm", str(gl["baseline_only_correct"]), "GeneLM.paired_vs_DGF.baseline_only_correct")
    ps = C["Prodigal_single"]["paired_vs_DGF"]
    m("rretWinsProdS", str(ps["dgf_only_correct"]), "Prodigal_single.paired_vs_DGF.dgf_only_correct")
    m("rretLossProdS", str(ps["baseline_only_correct"]), "Prodigal_single.paired_vs_DGF.baseline_only_correct")
    m("rretTruncDgf", str(ps["errors_DGF"]["too_short"]), "paired with Prodigal single: DGF starts too far 3'")
    m("rretTruncProdS", str(ps["errors_caller"]["too_short"]), "paired: Prodigal single starts too far 3'")
    m("rretShortN", str(ps["by_length_aa"]["<=80"]["n"]), "paired with Prodigal single: proteins <= 80 aa")
    m("rretShortDgf", fx(100 * ps["by_length_aa"]["<=80"]["DGF"], 1), "<=80 aa DGF accuracy (paired set)")
    m("rretShortProdS", fx(100 * ps["by_length_aa"]["<=80"]["Prodigal_single"], 1), "<=80 aa Prodigal single")
    m("rretTtgDgf", fx(100 * ps["by_codon"]["TTG"]["DGF"], 1), "TTG DGF (paired with Prodigal single)")
    m("rretTtgProdS", fx(100 * ps["by_codon"]["TTG"]["Prodigal_single"], 1), "TTG Prodigal single")
    gs = rt["grid_summary"]
    m("rretGridN", str(len(rt["truth"]["n_resolved_grid"])), "number of threshold-grid points")
    m("rretGridMinLeadProdS", fx(gs["Prodigal_single"]["min_lead_points"], 1), "grid min lead over Prodigal single")
    m("rretGridMinLeadGms", fx(gs["GeneMarkS2"]["min_lead_points"], 1), "grid min lead over GeneMarkS-2")
    m("rretAsm", "GCF\\_000750555.1", "$DGF_RIBORET_DIR/ref/genomic.gff #!genome-build-accession (NZ_CP009273.1)")

    # ---- occlusion profile with the random-init control (code/producers/interp_controls.py), development set
    ic = load(SP, "interp_controls.json")["development"]
    sec("Occlusion, development set (data/species_out/interp_controls.json -> development)")
    m("sdRandN", str(len(ic["occlusion_random"])), "number of random-init networks (occlusion_random seeds)")
    oc = ic["occlusion_trained"]["summary_mean_drop"]
    m("occlDevLo", f"{min(oc['top5_bp'])}", "occlusion: most upstream of the five largest mean drops (bp)")
    m("occlDevHi", f"{max(oc['top5_bp'])}", "occlusion: most downstream of the five largest mean drops (bp)")
    m("occlDevPeak", f"{oc['argmax_bp']}", "occlusion argmax (bp)")
    m("occlDevShare", fx(100 * oc["share_in_sd_zone"], 0), "share of the summed mean drop inside -14..-6 bp")
    m("occlDevN", f"{ic['n_occlusion_windows']:,}", "n_occlusion_windows (true starts)")
    # guard: Fig. 3a draws no CI band, so the widest 95% CI half-width must be under 1 percentage point
    _ct = load(SP, "interp_mechanisms.json")["c_start_occlusion"]["trained"]
    _hw = max(max(h - l for l, h in zip(t["ci_lo"], t["ci_hi"])) for t in (ic["occlusion_trained"], _ct)) / 2
    assert _hw < 0.01, _hw
    m("occlCiHalfMax", fx(100 * _hw, 2), "widest 95% CI half-width of Fig. 3a's mean drop, upstream + start window "
      "(percentage points)")

    # ---- initiation-site mechanisms, Fig. 3 and Extended Data Fig. 6 (code/producers/interp_mechanisms.py)
    mj = load(SP, "interp_mechanisms.json")
    sec("Initiation-site mechanisms (data/species_out/interp_mechanisms.json)")
    b = mj["b_sd_spacing"]
    nat = b["native"]
    ag = nat["AGGAGG"]
    io = b["spacers"].index(ag["optimum_spacer"])
    m("mechImplN", f"{nat['n']:,}", "b: SD-free true genes the motif is implanted into (native.n)")
    m("mechSdOpt", str(ag["optimum_spacer"]), "b: AGGAGG optimum spacer (nt)")
    m("mechSdBoot", f"{ag['optimum_boot_counts'].get(str(ag['optimum_spacer']), 0):,}",
      "b: bootstrap replicates with the optimum at that spacer")
    m("mechBootN", f"{mj['provenance']['bootstrap']:,}", "bootstrap replicates")
    m("mechSdMax", fx(ag["max_dlogodds"], 2), "b: AGGAGG max delta log-odds")
    m("mechSdLo", fx(ag["dlogodds_ci_lo"][io], 2), "b: 95% CI low at the optimum")
    m("mechSdHi", fx(ag["dlogodds_ci_hi"][io], 2), "b: 95% CI high at the optimum")
    m("mechSdHalfLo", str(min(ag["half_max_spacers"])), "b: shortest spacer at >= half maximum")
    m("mechSdHalfHi", str(max(ag["half_max_spacers"])), "b: longest spacer at >= half maximum")
    m("mechNatMode", str(b["natural"]["GGAGG_excess_mode_spacer"]), "b: spacer of max natural GGAGG true-decoy excess")
    m("mechScrPct", fx(100 * nat["scrambled_fraction_of_consensus_at_optimum"], 0),
      "b: scrambled AGGAGG as % of the consensus at the optimum")
    m("mechPyr", "$-$" + fx(-nat["pyrimidine"]["dlogodds"][io], 2), "b: CCTCCT delta log-odds at the AGGAGG optimum")
    # guard: at the optimum the scrambled motif raises the log-odds less than AGGAGG; CCTCCT lowers them
    _sc, _py = nat["scrambled"], nat["pyrimidine"]
    assert 0 < _sc["dlogodds_ci_lo"][io] and _sc["dlogodds_ci_hi"][io] < ag["dlogodds_ci_lo"][io], "scrambled control"
    assert _py["dlogodds_ci_hi"][io] < 0, "reverse-complement control"
    c = mj["c_start_occlusion"]
    _p0 = c["trained"]["mean_drop"][c["positions_bp"].index(0)]
    _um = max(ic["occlusion_trained"]["mean_drop"])
    assert c["trained"]["mean_drop"].index(max(c["trained"]["mean_drop"])) == c["positions_bp"].index(0)
    m("mechFirstRatio", fx(_p0 / _um, 1), "c: mean decrease, start codon's first base / strongest upstream position")
    sh = c["trained"]["start_codon_share_of_0_62"]
    m("mechStartShare", fx(100 * sh["share"], 0), "c: start codon's share of the 0..+62 occlusion effect (%)")
    rs = [r["start_codon_share_of_0_62"]["share"] for r in c["random"].values()]
    m("mechStartShareRandLo", fx(100 * min(rs), 0), "c: same, random-init networks, min (%)")
    m("mechStartShareRandHi", fx(100 * max(rs), 0), "c: same, random-init networks, max (%)")
    d = mj["d_start_codon_swap"]
    sw, llr = d["swap"], d["usage"]["llr_true_vs_decoy"]
    for cod in ("GTG", "TTG"):
        m(f"mech{cod.title()}", "$-$" + fx(-sw[cod]["dlogodds_vs_ATG"], 2), f"d: {cod} swap, delta log-odds vs ATG")
        m(f"mech{cod.title()}Llr", "$-$" + fx(-llr[cod]["llr_vs_ATG"], 2),
          f"d: {cod} vs ATG log-likelihood ratio, true vs decoy starts")
    fr = [sw[k]["dlogodds_vs_ATG"] / llr[k]["llr_vs_ATG"] for k in ("GTG", "TTG")]
    m("mechSwapFracLo", fx(100 * min(fr), 0), "d: swap effect as % of the data's LLR, min over GTG/TTG")
    m("mechSwapFracHi", fx(100 * max(fr), 0), "d: same, max")
    e = mj["e_lineage"]
    bp = e["by_phylum"]
    ba = bp["Bacteroidota"]
    m("mechBactN", str(ba["all"]["n_genomes"]), "e: Bacteroidota genomes")
    m("mechBactSdPct", fx(100 * ba["sd_share_true"]["mean_over_genomes"], 0), "e: Bacteroidota true genes with SD (%)")
    m("mechBactShare", fx(100 * ba["all"]["sd_zone_share"], 0), "e: Bacteroidota SD-zone share of the occlusion drop")
    m("mechBactShareLo", fx(100 * ba["all"]["sd_zone_share_ci"][0], 0), "e: 95% CI low")
    m("mechBactShareHi", fx(100 * ba["all"]["sd_zone_share_ci"][1], 0), "e: 95% CI high")
    m("mechBactPeak", str(ba["all"]["peak_bp"]), "e: Bacteroidota occlusion peak (bp)")
    oth = [v["all"]["sd_zone_share"] for k, v in bp.items() if k != "Bacteroidota"]
    m("mechOtherShareLo", fx(100 * min(oth), 0), "e: SD-zone share, other phyla, min (%)")
    m("mechOtherShareHi", fx(100 * max(oth), 0), "e: SD-zone share, other phyla, max (%)")
    m("mechPhylaN", str(len(e["phyla"])), "e: phyla with >= min_genomes development genomes")
    m("mechGenesPerGenome", str(e["cap_per_genome"]), "e: true genes sampled per genome")
    for k, nm in (("Bacteroidota", "Bact"), ("Pseudomonadota", "Pseudo")):
        im = bp[k]["implant_AGGAGG_spacer7_sd_free"]
        m(f"mech{nm}Impl", fx(im["dlogodds"], 2), f"e: AGGAGG implant at 7 nt in SD-free {k} genes")
        m(f"mech{nm}ImplLo", fx(im["ci"][0], 2), "e: 95% CI low")
        m(f"mech{nm}ImplHi", fx(im["ci"][1], 2), "e: 95% CI high")
    oi = [v["implant_AGGAGG_spacer7_sd_free"]["dlogodds"] for k, v in bp.items() if k != "Bacteroidota"]
    m("mechImplOtherLo", fx(min(oi), 2), "e: AGGAGG implant at 7 nt, other phyla, min")
    m("mechImplOtherHi", fx(max(oi), 2), "e: AGGAGG implant at 7 nt, other phyla, max")
    rho = e["genome_level_spearman_sdshare_vs_occlusion_share"]
    m("mechRho", fx(rho["rho"], 2), "f: Spearman rho, genome SD use vs SD-zone share")
    m("mechRhoP", sci(rho["p"]), "f: its P")
    m("mechRhoN", str(rho["n_genomes"]), "f: genomes")
    # within-phylum version: both per-genome values centered on their phylum mean, then pooled
    from scipy.stats import spearmanr as _sp
    _rows = {r["genome"]: r for r in e["per_genome"]}
    _x, _y = [], []
    for _p in e["phyla"]:
        _g = bp[_p]["per_genome_sd_zone_share"]
        _mx = sum(_rows[k]["sd_share_true"] for k in _g) / len(_g)
        _my = sum(_g.values()) / len(_g)
        _x += [_rows[k]["sd_share_true"] - _mx for k in _g]
        _y += [v - _my for v in _g.values()]
    _w = _sp(_x, _y)
    m("mechRhoWithin", fx(_w.statistic, 2), "f: Spearman rho with both values centred within each phylum")
    m("mechRhoWithinP", sci(_w.pvalue), "f: its P")
    m("mechImplSpacer", re.search(r"spacer(\d+)", next(k for k in bp["Bacteroidota"] if k.startswith("implant_"))).group(1),
      "e: spacer of the per-phylum AGGAGG implant (nt)")
    others = [p for p in e["phyla"] if p != "Bacteroidota"]
    m("mechOtherPhylaN", str(len(others)), "e: other phyla (Extended Data Fig. 6b range)")
    m("mechOtherGenomesN", str(sum(bp[p]["all"]["n_genomes"] for p in others)), "e: genomes of the other phyla")

    # ---- start codon x SD factorial, Extended Data Fig. 6a (interp_mechanisms.py section g)
    g = mj["g_codon_by_sd"]
    gi = g["interaction"]
    assert g["n"] == nat["n"], (g["n"], nat["n"])  # the same SD-free genes as Fig. 3b
    m("mechCodSpacer", str(gi["spacer"]), "g: spacer of the implant in the factorial (ATG's best spacer, nt)")
    for cod in ("ATG", "GTG", "TTG"):
        cc = gi["codons"][cod]
        m(f"mechCod{cod.title()}Without", fx(cc["without"]["mean"], 2), f"g: {cod}, mean log-odds without the motif")
        m(f"mechCod{cod.title()}With", fx(cc["with"]["mean"], 2), f"g: {cod}, mean log-odds with AGGAGG")
        m(f"mechCod{cod.title()}Gain", fx(cc["gain"]["mean"], 2), f"g: {cod}, gain from AGGAGG (log-odds)")
        m(f"mechCod{cod.title()}Best", str(g["codons"][cod]["best_spacer"]), f"g: {cod}, best implant spacer (nt)")
    for cod in ("GTG", "TTG"):
        dd = g["gain_minus_ATG"][cod]
        assert dd["ci"][0] > 0, (cod, dd)  # the weaker codon gains more, CI clear of zero
        m(f"mechCod{cod.title()}Diff", fx(dd["diff"], 2), f"g: gain({cod}) - gain(ATG), paired, at the fixed spacer")
        m(f"mechCod{cod.title()}DiffLo", fx(dd["ci"][0], 2), "g: 95% CI low")
        m(f"mechCod{cod.title()}DiffHi", fx(dd["ci"][1], 2), "g: 95% CI high")
    # GTG with the motif vs ATG without (not printed): report the gap, do not assert equality
    m("mechCodGtgVsAtg", fx(gi["codons"]["GTG"]["with"]["mean"] - gi["codons"]["ATG"]["without"]["mean"], 2),
      "g: GTG with AGGAGG minus ATG without (log-odds)")

    # ---- genus-disjointness audit incl. the table-4/25 slice (heldout_g100/genus_audit.py)
    ga = load(G100, "genus_audit.json")
    sec("Genus audit vs training union + table-4/25 slice (data/heldout_g100/out/genus_audit.json)")
    m("auditUnionN", f"{ga['union_genomes']:,}", "union_genomes (manifests/training_genomes.csv)")
    m("auditUnionGenera", f"{ga['union_genera']:,}", "union_genera")
    m("auditSliceN", f"{ga['slice_genomes']:,}", "slice_genomes (manifests/training_slice_t4t25.csv)")
    m("auditPanelGenera", f"{ga['genus_panel_genera']}", "genus_panel_genera")
    m("auditPanelLeaks", str(len(ga["genus_panel_genera_in_union"]) + len(ga["genus_panel_genera_in_slice"])),
      "len(genus_panel_genera_in_union) + len(genus_panel_genera_in_slice)")

    # ---- database releases and download dates recovered from the files (producers/data_versions.py)
    dv = load(os.path.join(PAPER_ROOT, "data", "aux"), "data_versions.json")
    S = dv["sets"]

    def day(iso):  # 2026-08-15 -> 15 August 2026
        import datetime as _dt
        d = _dt.date.fromisoformat(iso)
        return f"{d.day} {d.strftime('%B')} {d.year}"

    def days(dates):  # file-date histogram -> '24 July and 15 August 2026'
        ds = sorted(dates)
        parts = [day(x) for x in ds]
        if len(parts) == 1:
            return parts[0]
        if len({x[:4] for x in ds}) == 1:
            import datetime as _dt
            short = [f"{_dt.date.fromisoformat(x).day} {_dt.date.fromisoformat(x).strftime('%B')}" for x in ds[:-1]]
            return ", ".join(short) + " and " + parts[-1]
        return ", ".join(parts[:-1]) + " and " + parts[-1]

    sec("Database releases / download dates (data/aux/data_versions.json)")
    for pre, key in (("dvGenus", "genus_panel"), ("dvDev", "development_set"), ("dvTrain", "training_corpus_v3"),
                     ("dvSlice", "table4_25_slice")):
        s = S[key]
        m(pre + "RelLo", day(s["refseq_release_min"]), f"{key}.refseq_release_min")
        m(pre + "RelHi", day(s["refseq_release_max"]), f"{key}.refseq_release_max")
        m(pre + "NoRel", str(s["n_without_release_header"]), f"{key}.n_without_release_header")
        m(pre + "Dl", days(s["file_dates"]), f"{key}.file_dates")
    m("dvEcoDl", days(S["ecoli_k12"]["file_dates"]), "ecoli_k12.file_dates")
    m("dvSpDl", days(S["swissprot_genus_panel"]["file_dates"]), "swissprot_genus_panel.file_dates")
    m("dvRtRel", day(S["runtime_genome"]["refseq_release_min"]), "runtime_genome.refseq_release_min")
    m("dvRiboRel", day(S["ribo_ret_genome"]["refseq_release_min"]), "ribo_ret_genome.refseq_release_min")
    glm = {c["repo"].split("/")[1].split("-")[0]: c for c in dv["genelm_checkpoints"]}
    for pre, k in (("dvGlmCds", "BacteriaCDS"), ("dvGlmTis", "BacteriaTIS")):
        c = glm[k]
        m(pre, c["refs"]["main"][:7], f"{c['repo']} refs/main = {c['refs']['main']}")
        pr = [v for r, v in c["refs"].items() if r.startswith("refs/pr/")]
        m(pre + "Pr", pr[0][:7] if pr else "--", f"{c['repo']} safetensors conversion ref {pr}")
    m("dvGlmDl", day(min(s["date"] for c in dv["genelm_checkpoints"] for s in c["snapshots"].values())),
      "earliest GeneLM snapshot file date")

    # ---- the hand-maintained constants of numbers_article.tex (for the total below)
    hand = {k: v for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                                        open(os.path.join(PAPER_ROOT, "paper", "numbers_article.tex")).read())}

    # ---- genus panel: largest Holm-adjusted Wilcoxon P, DGF vs every baseline but GeneMarkS-2; guard: all < 0.05
    bci = load(G100, "bootstrap_ci_g100.json")
    sec("Paired Wilcoxon, genus panel, every baseline except GeneMarkS-2 (bootstrap_ci_g100.json, Holm within reference)")
    oth = [(ref, r["rival"], r["wilcoxon_p_holm"], r["mean_diff"]) for ref, v in bci["paired"].items()
           for r in v["comparisons"] if r["rival"] != "GeneMarkS2"]
    bad = [r for r in oth if not (r[2] < 0.05 and r[3] > 0)]
    if bad:
        raise SystemExit(f"genus panel: expected DGF ahead of every baseline except GeneMarkS-2 (Holm P < 0.05): {bad}")
    worst = max(oth, key=lambda r: r[2])
    m("gHolmOtherMax", sci(worst[2]), f"max wilcoxon_p_holm over {len(oth)} comparisons: {worst[0]} / {worst[1]} = "
      f"{worst[2]:.3g}")

    # ---- the printed values (numbers.tex, numbers_genus.tex, numbers_article.tex, this file), for the total
    printed = dict(hand)
    for f in ("numbers.tex", "numbers_genus.tex"):
        printed.update(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                                  open(os.path.join(PAPER_ROOT, "paper", f)).read()))
    printed.update({n: v for n, v, _s in out if n})
    tot = sum(int(printed[k].replace(",", "")) for k in ("Ntrain", "tfSliceFourN", "tfSliceTwentyFiveN"))
    m("NoptTotal", f"{tot:,}", "Ntrain + tfSliceFourN + tfSliceTwentyFiveN: genomes the released network was optimized on")
    # ---- Ribo-RET threshold grid (code/ribo_ret/score_tis.py)
    tr = load(os.path.join(PAPER_ROOT, "data", "ribo_ret"), "tis_ribo_ret.json")
    sec("Ribo-RET threshold grid (tis_ribo_ret.json)")
    ng = tr["truth"]["n_resolved_grid"]
    m("rretGridMin", f"{min(ng.values()):,}", "fewest resolved stops over the 3x3 grid")
    m("rretGridMax", f"{max(ng.values()):,}", "most resolved stops over the 3x3 grid")
    lead = sum(all(v["lead_points"] > 0 for v in g.values()) for g in tr["threshold_grid"].values())
    m("rretGridLead", str(lead), "grid points at which DGF placed more starts correctly than every baseline")
    assert lead == len(tr["threshold_grid"])  # \rretGridN (defined above) is the number of grid points

    # decoder ablation on the development genomes
    da = load(SP, "decoder_ablation_dev.json")
    sec("Decoder ablation, development genomes (species_out/decoder_ablation_dev.json, run_decoder_ablation.py)")
    st = {s["step"]: s for s in da["steps"]}
    f1 = [st[k]["F1"] for k in ("best start per stop", "+ overlap resolution", "+ length-dependent thresholds")]
    if not (f1[0] < f1[1] < f1[2]):
        raise SystemExit(f"decoder ablation: F1 does not increase at each step {f1}; reword the Results")
    if da["wis_overlap_budget"] != 60 or da["rescoring"]:
        raise SystemExit("decoder ablation: not the shipped 60-bp budget without rescoring, as the Results state")
    m("decDevN", str(da["eval"]["n"]), "development genomes evaluated")
    m("decDevPre", fx(f1[0], 3), "best start per stop + one threshold")
    m("decDevWis", fx(f1[1], 3), "+ overlap resolution (WIS, cross-strand) + one threshold")
    m("decDevPost", fx(f1[2], 3), "+ length-dependent thresholds (= benchmark-genome, no re-ranker)")
    ps = st["step 3, each strand scheduled separately"]["F1"]
    m("decDevPerStrandLoss", fx(f1[2] - ps, 3), f"step 3 F1 {f1[2]:.4f} - per-strand WIS F1 {ps:.4f}")
    return out


def main():
    rows = build()
    with open(DEST, "w") as f:
        f.write("% Auto-generated by code/make_numbers_article.py from the result JSONs - do not edit by hand.\n")
        f.write("% \\input by numbers_article.tex; the hand-maintained macros (no data source) live there.\n")
        for name, val, src in rows:
            if not name:
                f.write(f"\n% ---- {src}\n")
            else:
                f.write(f"\\newcommand{{\\{name}}}{{{val}}}   % {src}\n")
    print(f"wrote {sum(1 for r in rows if r[0])} macros -> {DEST}")


if __name__ == "__main__":
    main()
