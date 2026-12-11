#!/usr/bin/env python
"""Stage profile of the released model and the speed variants of Table 3 on the CAMI II MEGAHIT assembly: each
model's one-time start-up (left out of DGF's Table 3 times, its range in the Table 3 caption; code/cami/dgf_startup.py)
and its scoring share (the GPU projection of code/make_gpu_projection.py, not printed in the paper).

Runs each model's recorded Table 3 command (runtime_short.json; the variants' call metadata), mapped to this machine
by dgf_engines.local_cmd, with `-q --pipelines 1` so the stages form one critical path. One untimed run per model,
then REPS interleaved reps (order rotated, reversed on odd reps); timing and stage split as run_runtime_profile.py.

    python code/producers/run_runtime_profile_variants.py --measure   # GPU, otherwise idle
    python code/producers/run_runtime_profile_variants.py            # reduce only (no GPU)

Writes data/species_out/runtime_profile_variants_raw.json and runtime_profile_variants.json. The paper's values were
measured at a 150 W GPU limit ('performance' profile); any other profile only warns.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np

_HD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HD)
import run_runtime_profile as RP  # noqa: E402
from dgf_engines import local_cmd  # noqa: E402

PAPER_ROOT = RP.PAPER_ROOT
OUT = os.path.join(PAPER_ROOT, "data", "species_out")
RAW = os.path.join(OUT, "runtime_profile_variants_raw.json")
RES = os.path.join(OUT, "runtime_profile_variants.json")
VAR_CALLS = os.path.join(PAPER_ROOT, "data", "cami", "maxthreads", "variants", "calls", "megahit")
# (key, label, stem)
MODELS = [("cl1", "released (128; 90/60 bp)", "lean_cl1_edge"),
          ("c048", "48; 90/60 bp", "lean_cl1_edge_fast_c048"),
          ("c016w24", "16; 24/16 bp", "lean_cl1_edge_fast_c016w24"),
          ("c004w16", "4; 16/8 bp", "lean_cl1_edge_fast_c004w16")]
REPS = 5


def table3_cmd(key, stem):
    """The recorded Table 3 command and its wall time (s)."""
    if key == "cl1":
        r = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime_short.json")))["sets"]["megahit"]["DGF v3"]
        return r["cmd"], r["seconds"]
    m = json.loads(str(np.load(os.path.join(VAR_CALLS, f"dgf_cpp_{stem}_v3.npz"))["meta"]))
    return m["cmd"], m["seconds"]


def profile_cmd(cmd, out):
    a = local_cmd(cmd)
    assert os.path.basename(a[0]) == "dgf_infer" and a[-1].endswith(".gff3"), cmd
    assert "--pipelines" not in a, cmd
    return [a[0], "-q", "--pipelines", "1", *a[1:-1], out]


def measure(reps):
    st = RP.gpu_state()
    print(f"[variants] {st}", flush=True)
    if st.get("compute_apps"):
        sys.exit("GPU not idle (compute apps running) - aborting")
    if st.get("platform_profile") != "performance":  # the paper's machine; None where there is no ACPI profile
        print(f"[variants] warning: platform profile {st.get('platform_profile')!r}; the paper's timings were measured "
              "with the 'performance' profile (150 W GPU limit), so absolute times will differ", flush=True)
    tmp = tempfile.mkdtemp(prefix="dgf_rt_profile_var_")
    raw = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_at_start=st, reps=reps, models={}, runs={})
    cmds = {}
    for key, label, stem in MODELS:
        c, t3 = table3_cmd(key, stem)
        cmds[key] = profile_cmd(c, os.path.join(tmp, f"{key}.gff3"))
        raw["models"][key] = dict(label=label, stem=stem, table3_cmd=c, table3_seconds=t3, profile_cmd=cmds[key])
    keys = [k for k, _, _ in MODELS]
    try:
        for k in keys:  # untimed warm-up (page cache, clocks)
            RP.wait_gpu_released()
            RP.run_timed(cmds[k])
        raw["runs"] = {k: [] for k in keys}
        for r in range(reps):
            order = keys[r % len(keys):] + keys[:r % len(keys)]
            if r % 2:
                order = order[::-1]
            for k in order:
                waited = RP.wait_gpu_released()
                g = RP.gpu_state()
                res = RP.run_timed(cmds[k])
                res["gpu_before"], res["waited_for_gpu_release_ms"] = g, waited
                raw["runs"][k].append(res)
                print(f"[variants] rep {r} {k}: wall {res['wall_ms']:.0f} ms, power limit "
                      f"{g.get('enforced.power.limit')}, profile {g.get('platform_profile')}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    raw["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    raw["gpu_at_end"] = RP.gpu_state()
    json.dump(raw, open(RAW, "w"), indent=1)
    print(f"wrote {RAW}")


def reduce_():
    raw = json.load(open(RAW))
    out = dict(description=__doc__.split("\n\n")[0], reps=raw["reps"],
               measured=dict(started=raw["started"], finished=raw["finished"]),
               power=sorted({(r["gpu_before"].get("platform_profile"), r["gpu_before"].get("enforced.power.limit"))
                             for runs in raw["runs"].values() for r in runs}),
               models={})
    for key, runs in raw["runs"].items():
        segs = [RP.split_rep(r, None)[0] for r in runs]
        wall = statistics.median(r["wall_ms"] for r in runs)
        med = {s: statistics.median(x[s] for x in segs) for s, _, _ in RP.STAGES}
        out["models"][key] = dict(**{k: raw["models"][key][k] for k in ("label", "stem", "table3_seconds")},
                                  wall_ms=round(wall, 2), scoring_ms=round(med["scoring"], 2),
                                  scoring_share=round(med["scoring"] / wall, 4),
                                  non_scoring_ms=round(wall - med["scoring"], 2),
                                  stages_ms={s: round(v, 2) for s, v in med.items()})
    json.dump(out, open(RES, "w"), indent=1)
    print(f"wrote {RES}")
    for k, m in out["models"].items():
        print(f"  {k:8s} wall {m['wall_ms']:7.0f} ms (Table 3 {m['table3_seconds']} s), scoring {m['scoring_ms']:7.0f} ms "
              f"= {100 * m['scoring_share']:.1f} %, rest {m['non_scoring_ms']:.0f} ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measure", action="store_true", help="time on the GPU (idle machine)")
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    if a.measure:
        measure(a.reps)
    reduce_()


if __name__ == "__main__":
    main()
