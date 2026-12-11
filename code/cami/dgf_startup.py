"""DGF's start-up per process (CUDA context, TensorRT engine load, warm-up) for the models of Table 3.

The DGF throughputs leave it out; DGF's times include it. Read from data/species_out/runtime_profile_variants.json
(median start-up segments of five interleaved reps); runtime.json keeps the whole-process times.
"""
import json
import os

PAPER_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
PROFILE = os.path.join(PAPER_ROOT, "data", "species_out", "runtime_profile_variants.json")
KEY = {"lean_cl1_edge": "cl1", "lean_cl1_edge_fast_c048": "c048", "lean_cl1_edge_fast_c016w24": "c016w24",
       "lean_cl1_edge_fast_c004w16": "c004w16"}
_P = []


def startup_s(stem):
    """Median start-up (s) of one DGF process for checkpoint stem ``stem``."""
    if not _P:
        _P.append(json.load(open(PROFILE))["models"])
    st = _P[0][KEY[stem]]["stages_ms"]
    return sum(v for k, v in st.items() if k.startswith("startup")) / 1000.0


def all_startups():
    return {stem: startup_s(stem) for stem in KEY}


GPU_MEMORY = os.path.join(PAPER_ROOT, "data", "species_out", "gpu_memory.json")
GPU_KEY = {"lean_cl1_edge": "released", "lean_cl1_edge_fast_c048": "c048", "lean_cl1_edge_fast_c016w24": "c016w24",
           "lean_cl1_edge_fast_c004w16": "c004w16"}


def gpu_peak_mib(stem, cset):
    """DGF's peak GPU memory (MiB, its own process), sampled every 20 ms (code/producers/measure_gpu_memory.py)."""
    return json.load(open(GPU_MEMORY))["runs"][f"{GPU_KEY[stem]}, {cset}"]["process_peak_mib"]
