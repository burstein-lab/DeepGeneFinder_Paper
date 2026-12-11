#!/usr/bin/env python
"""Projected DGF throughput on other GPUs: macros not cited by the paper, which prints only DGF's peak GPU memory
from this file (the projection is not a display item). A PROJECTION from manufacturer specifications, not a
measurement: DGF was timed on one GPU (RTX 4080 Laptop GPU, 150 W). Every model of Table 3 is projected: the
released model and the speed variants (encoder width 48, 16 and 4).

Model. Each model's MEGAHIT run of Table 3 (partial genes on; wall T: data/cami/runtime_short.json for the released
model, data/cami/maxthreads/variants/calls/megahit/dgf_cpp_<stem>_v3.npz for the variants) is split into the scoring
stage (share s of the process wall without start-up, measured with the same Table 3 command and one pipeline:
data/species_out/runtime_profile_variants.json, code/producers/run_runtime_profile_variants.py) and the rest (input,
ORF enumeration, genetic-code classification, decoding, output; about 0.15 s for every model; the one-time start-up
is left out, as in Table 3), which is kept fixed -- conservative, since ORF enumeration and classification also run
on the GPU. Scoring time is divided by the
GPU's ratio to the measured GPU in compute (streaming multiprocessors x boost clock) or in memory bandwidth; the two
ratios bound the projection (compute-bound vs bandwidth-bound kernels):
    T' = T * ((1 - s) + s / r),   r in {r_compute, r_bandwidth}
Listed: desktop GeForce GPUs of the measured GPU's architecture (Ada Lovelace, RTX 40) and of the next one
(Blackwell, RTX 50); the specification tables give the same tensor throughput per SM and clock for both generations
(RTX 4090 330.3 TFLOPS / (128 SMs x 2.52 GHz) = 1.024; RTX 5090 419.2 / (170 x 2.41) = 1.023), so SMs x boost clock
compares their compute. The measured laptop GPU is listed at the top of its boost range (it ran at 150 W). No other
laptop GPU is listed. DGF has not been run on RTX 50 GPUs.

Specifications: Wikipedia, GeForce RTX 40 and RTX 50 series tables. Writes paper/numbers_gpuproj.tex and
data/species_out/gpu_projection.json (the full projection). CPU only.

    python code/make_gpu_projection.py
"""
import json
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cami"))
import dgf_startup  # noqa: E402  (DGF's one-time start-up)

PAPER_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_TEX = os.path.join(PAPER_ROOT, "paper", "numbers_gpuproj.tex")
OUT_JSON = os.path.join(PAPER_ROOT, "data", "species_out", "gpu_projection.json")
SPEC_SOURCE = ("Wikipedia, GeForce RTX 40 series and GeForce RTX 50 series, specification tables (raw wikitext read "
               "2026-10-29)")
MEASURED = "RTX 4080 Laptop GPU"
# name: (SMs, boost clock MHz, memory GB, bandwidth GB/s, architecture); the laptop GPU at its top boost clock
GPUS = {
    "RTX 4080 Laptop GPU": (58, 2280, 12, 432.0, "Ada Lovelace"),
    "RTX 4070": (46, 2475, 12, 504.0, "Ada Lovelace"),
    "RTX 4080": (76, 2505, 16, 716.8, "Ada Lovelace"),
    "RTX 4090": (128, 2520, 24, 1008.0, "Ada Lovelace"),
    "RTX 5060": (30, 2500, 8, 448.0, "Blackwell"),
    "RTX 5070": (48, 2510, 12, 672.0, "Blackwell"),
    "RTX 5080": (84, 2620, 16, 960.0, "Blackwell"),
    "RTX 5090": (170, 2410, 32, 1792.0, "Blackwell"),
}
# (key, encoder width, checkpoint stem)
MODELS = [("cl1", "128", "lean_cl1_edge"), ("c048", "48", "lean_cl1_edge_fast_c048"),
          ("c016w24", "16", "lean_cl1_edge_fast_c016w24"), ("c004w16", "4", "lean_cl1_edge_fast_c004w16")]
LOW, TOP = "RTX 5060", "RTX 5090"  # entry-level / high-end GPUs of the \gpuProjLow* / \gpuProjTop* macros


def fx(x, n):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def table3_run(key, stem):
    """Table 3's MEGAHIT run of one model: (process wall s, input bp, peak GPU memory MB or None)."""
    if key == "cl1":
        rt = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime_short.json")))["sets"]
        r = rt["megahit"]["DGF v3"]
        gpu = max(rt[c]["DGF v3"]["gpu_mem_tree_peak_mb"] for c in ("gsa", "megahit"))
        return r.get("seconds_process", r["seconds"]), r["input"]["bp"], gpu
    m = json.loads(str(np.load(os.path.join(PAPER_ROOT, "data", "cami", "maxthreads", "variants", "calls", "megahit",
                                            f"dgf_cpp_{stem}_v3.npz"))["meta"]))
    return m["seconds"], m["input"]["bp"], None


def main():
    prof = json.load(open(os.path.join(PAPER_ROOT, "data", "species_out", "runtime_profile_variants.json")))["models"]
    sm0, mhz0, _, bw0, _ = GPUS[MEASURED]
    models, rows = {}, {}
    gpu_gb = None
    for key, width, stem in MODELS:
        T_proc, bp, gpu = table3_run(key, stem)
        if gpu is not None:
            gpu_gb = gpu / 1024
        p = prof[key]
        if p["stem"] != stem or abs(p["table3_seconds"] - T_proc) > 1e-9:
            raise SystemExit(f"{key}: the profile was not taken for Table 3's run ({p['stem']}, {p['table3_seconds']} s)")
        # without DGF's one-time start-up, in both the run and the profiled wall
        su = dgf_startup.startup_s(stem)
        T = T_proc - su
        wall = p["wall_ms"] - 1000 * su
        models[key] = dict(width=width, stem=stem, seconds=T, seconds_process=T_proc, startup_s=su, bp=bp,
                           scoring_share=p["scoring_ms"] / wall, mbps=bp / 1e6 / T, profile_wall_ms=p["wall_ms"],
                           profile_non_scoring_ms=wall - p["scoring_ms"])
    for name, (sm, mhz, mem, bw, arch) in GPUS.items():
        rc, rb = sm * mhz / (sm0 * mhz0), bw / bw0
        per = {}
        for key, m in models.items():
            ts = sorted(m["seconds"] * ((1 - m["scoring_share"]) + m["scoring_share"] / r) for r in (rc, rb))
            per[key] = dict(seconds_lo=ts[0], seconds_hi=ts[1], mbps_lo=m["bp"] / 1e6 / ts[1],
                            mbps_hi=m["bp"] / 1e6 / ts[0])
        rows[name] = dict(architecture=arch, sms=sm, boost_mhz=mhz, memory_gb=mem, bandwidth_gbs=bw,
                          ratio_compute=rc, ratio_bandwidth=rb, measured=name == MEASURED, models=per)
        if mem < gpu_gb:
            raise SystemExit(f"{name}: {mem} GB < DGF's peak GPU memory {gpu_gb:.2f} GB")
    for key, m in models.items():  # the measured GPU projects to its own measured times
        x = rows[MEASURED]["models"][key]
        assert abs(x["seconds_lo"] - m["seconds"]) < 1e-9 and abs(x["seconds_hi"] - m["seconds"]) < 1e-9
    json.dump(dict(description=" ".join(__doc__.split("\n\n")[0].split()),
                   model=" ".join(__doc__.split("\n\n")[1].split()), spec_source=SPEC_SOURCE, measured_gpu=MEASURED,
                   dgf_peak_gpu_gb=gpu_gb, models=models, gpus=rows), open(OUT_JSON, "w"), indent=1)

    others = {k: v for k, v in rows.items() if not v["measured"]}
    if min(others, key=lambda k: others[k]["models"]["cl1"]["mbps_lo"]) != LOW or \
            max(others, key=lambda k: others[k]["models"]["cl1"]["mbps_hi"]) != TOP:
        raise SystemExit("the entry-level / high-end GPUs (LOW, TOP) are not the slowest / fastest rows")
    lo, hi = rows[LOW]["models"]["cl1"], rows[TOP]["models"]["cl1"]
    shares = {k: m["scoring_share"] for k, m in models.items()}
    rest = [m["profile_non_scoring_ms"] for m in models.values()]
    mac = ["% GENERATED by code/make_gpu_projection.py from data/cami/runtime_short.json, the variants' Table 3 runs, "
           "data/species_out/runtime_profile_variants.json and GPU specifications -- do not edit.",
           f"\\newcommand{{\\gpuDgfPeakGB}}{{{fx(gpu_gb, 1)}}}   % DGF peak GPU memory, max of the two assemblies "
           f"(= Extended Data Table 3's GPU column)",
           f"\\newcommand{{\\gpuProjScoreMin}}{{{fx(100 * min(shares.values()), 0)}}}   % scoring share of the MEGAHIT "
           f"wall, lowest model ({min(shares, key=shares.get)})",
           f"\\newcommand{{\\gpuProjScoreMax}}{{{fx(100 * max(shares.values()), 0)}}}   % highest model "
           f"({max(shares, key=shares.get)})",
           f"\\newcommand{{\\gpuProjRestS}}{{{fx(sum(rest) / len(rest) / 1000, 2)}}}   % mean non-scoring wall (s) over "
           f"the models: {', '.join(f'{x:.0f}' for x in rest)} ms",
           f"\\newcommand{{\\gpuProjLowLo}}{{{fx(lo['mbps_lo'], 0)}}}   % {LOW}, released model, Mbp/s, lower bound",
           f"\\newcommand{{\\gpuProjLowHi}}{{{fx(lo['mbps_hi'], 0)}}}   % {LOW}, released model, Mbp/s, upper bound",
           f"\\newcommand{{\\gpuProjTopLo}}{{{fx(hi['mbps_lo'], 0)}}}   % {TOP}, released model, Mbp/s, lower bound",
           f"\\newcommand{{\\gpuProjTopHi}}{{{fx(hi['mbps_hi'], 0)}}}   % {TOP}, released model, Mbp/s, upper bound"]
    open(OUT_TEX, "w").write("\n".join(mac) + "\n")
    for name, r in rows.items():
        print(f"{name:22s} x{r['ratio_compute']:.2f}/x{r['ratio_bandwidth']:.2f}: " + "  ".join(
            f"{models[k]['width']:>3s} {r['models'][k]['mbps_lo']:.0f}-{r['models'][k]['mbps_hi']:.0f}" for k in models))
    print("scoring shares:", {k: round(v, 3) for k, v in shares.items()}, "rest ms:", rest)
    print(f"wrote {os.path.relpath(OUT_TEX, PAPER_ROOT)}, {os.path.relpath(OUT_JSON, PAPER_ROOT)}")


if __name__ == "__main__":
    main()
