#!/usr/bin/env python
"""Peak GPU memory of DGF, sampled every 20 ms: the source of DGF's rows of the GPU column of Extended Data Table 3
(code/cami/dgf_startup.gpu_peak_mib) and of \\gpuDgfPeakGB in the Results (code/make_gpu_projection.py). The timed
runs sample nvidia-smi only about once a second, which misses the peaks of sub-second runs, so this replays the exact
Table 3 commands (data/cami/runtime_short.json for the released model, the max-thread variant runs' metadata for the
speed variants) on both CAMI II assemblies, and the released model on the 2.97 Mbp reference genome (same flags; not
used in the paper), while two nvidia-smi loops sample every 20 ms:
  process   used GPU memory of the dgf_infer process (--query-compute-apps), its peak per run
  device    whole-GPU memory.used, its peak minus the idle baseline sampled before the run
REPS runs per configuration, after one untimed run (as the timed protocol's warm-up). Output paths are temporary.

Commands are mapped to this machine by dgf_engines.local_cmd; every model must be deployed for this GPU first.

    python code/producers/measure_gpu_memory.py
Writes data/species_out/gpu_memory.json. GPU, ~3-5 min; the GPU must be otherwise idle.
"""
from __future__ import annotations

import glob
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dgf_engines import local_cmd  # noqa: E402

PAPER_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(PAPER_ROOT, "data", "species_out", "gpu_memory.json")
REPS = 3
STEP_MS = 20
REP_GENOME = glob.glob(os.path.join(PAPER_ROOT, "data", "external", "runtime_rep", "*.fasta"))


class Sampler:
    """nvidia-smi -lms loops: per-process used memory and whole-GPU memory.used (MiB), with arrival times."""

    def __init__(self):
        self.proc, self.dev, self._ps = [], [], []

    def _read(self, cmd, sink):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._ps.append(p)
        for line in p.stdout:
            sink.append((time.monotonic(), line.strip()))

    def __enter__(self):
        for cmd, sink in ((["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                            f"-lms={STEP_MS}"], self.proc),
                          (["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                            f"-lms={STEP_MS}"], self.dev)):
            threading.Thread(target=self._read, args=(cmd, sink), daemon=True).start()
        time.sleep(1.0)  # baseline samples before the run
        return self

    def __exit__(self, *exc):
        time.sleep(0.3)
        for p in self._ps:
            p.terminate()
        for p in self._ps:
            p.wait()


def idle():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    return not out


def run_once(cmd):
    with Sampler() as smp:
        t0 = time.monotonic()
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pid = p.pid
        p.wait()
        t1 = time.monotonic()
    if p.returncode != 0:
        raise SystemExit(f"dgf_infer failed ({p.returncode}): {' '.join(cmd)}")
    proc = [int(v.split(",")[1]) for t, v in smp.proc if v and v.split(",")[0].strip() == str(pid)]
    dev = [(t, int(v)) for t, v in smp.dev if v.isdigit()]
    base = statistics.median(v for t, v in dev if t < t0) if any(t < t0 for t, _ in dev) else None
    during = [v for t, v in dev if t0 <= t <= t1 + 0.2]
    ts = [t for t, _ in smp.dev]
    step = float(np.median(np.diff(ts))) * 1000 if len(ts) > 2 else None
    return dict(wall_s=round(t1 - t0, 3), process_peak_mib=max(proc) if proc else None, process_samples=len(proc),
                device_baseline_mib=base, device_peak_mib=max(during) if during else None,
                device_rise_mib=int(round(max(during) - base)) if during and base is not None else None,
                sample_step_ms=round(step, 1) if step else None)


def configs():
    rt = json.load(open(os.path.join(PAPER_ROOT, "data", "cami", "runtime_short.json")))["sets"]
    out = []
    for cset in ("gsa", "megahit"):
        out.append((f"released, {cset}", rt[cset]["DGF v3"]["cmd"]))
        for v in ("c048", "c016w24", "c004w16"):
            m = json.loads(str(np.load(os.path.join(PAPER_ROOT, "data", "cami", "maxthreads", "variants", "calls", cset,
                                                    f"dgf_cpp_lean_cl1_edge_fast_{v}_v3.npz"))["meta"]))
            out.append((f"{v}, {cset}", m["cmd"]))
    if REP_GENOME:
        c = shlex.split(rt["megahit"]["DGF v3"]["cmd"])
        fa = [i for i, x in enumerate(c) if x.endswith(".fa")][0]
        c[fa] = REP_GENOME[0]
        out.append(("released, 2.97 Mbp genome", " ".join(shlex.quote(x) for x in c)))
    return out


def main():
    if not idle():
        sys.exit("GPU not idle: stop other GPU processes first")
    res = dict(description=" ".join(__doc__.split("\n\n")[0].split()), step_ms=STEP_MS, reps=REPS, runs={})
    with tempfile.TemporaryDirectory(prefix="dgf_gpumem_") as td:
        for name, cmd in configs():
            c = local_cmd(cmd)
            c[-1] = os.path.join(td, "out.gff3")  # the output path (last argument of the recorded command)
            run_once(c)  # untimed first run
            reps = [run_once(c) for _ in range(REPS)]
            res["runs"][name] = dict(cmd=" ".join(c[:-1]) + " <tmp.gff3>", reps=reps,
                                     process_peak_mib=max(r["process_peak_mib"] or 0 for r in reps),
                                     device_rise_mib=max(r["device_rise_mib"] or 0 for r in reps))
            print(f"{name:28s} process peak {res['runs'][name]['process_peak_mib']:5d} MiB | device rise "
                  f"{res['runs'][name]['device_rise_mib']:5d} MiB | samples/run "
                  f"{[r['process_samples'] for r in reps]} | step {reps[0]['sample_step_ms']} ms", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {os.path.relpath(OUT, PAPER_ROOT)}")


if __name__ == "__main__":
    main()
