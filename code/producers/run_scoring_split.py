#!/usr/bin/env python
"""Split of the engine's scoring step into the upstream encoder and the per-candidate work (Extended Data Fig. 4).

Same inputs and command as run_runtime_profile.py (partial genes on), plus DGF_SP_PROFILE=1: the scorer then syncs its
stream after each phase and prints `[sp-profile] encode=<ms>  fusion(+gather+H2D)=<ms>` per scoring unit. The syncs
slow it down, so only the proportions are used. Lines before `[stage] clean_sequences` (warm-up) are ignored; one
untimed process per input, then REPS interleaved runs. Writes data/species_out/scoring_split.json.

    python code/producers/run_scoring_split.py   # GPU, otherwise idle
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile

_HD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HD)
sys.path.insert(0, os.path.dirname(_HD))
import run_runtime_profile as RP  # noqa: E402  (inputs, sidecar, command, environment of the process profile)

REPS = 5
OUT = os.path.join(RP.PAPER_ROOT if hasattr(RP, "PAPER_ROOT") else os.path.dirname(os.path.dirname(_HD)), "data",
                   "species_out", "scoring_split.json")
_NUM = r"([0-9.eE+-]+)"


def parse(stderr):
    lines = stderr.splitlines()
    try:
        k = next(i for i, l in enumerate(lines) if l.startswith("[stage] clean_sequences"))
    except StopIteration:
        raise SystemExit("no '[stage] clean_sequences' line: stage profile missing")
    enc = fus = score = prep = 0.0
    units = 0
    for l in lines[k:]:
        m = re.match(r"^\[sp-profile\] encode=" + _NUM + r" ms\s+fusion\(\+gather\+H2D\)=" + _NUM + r" ms", l)
        if m:
            enc += float(m.group(1))
            fus += float(m.group(2))
            units += 1
            continue
        m = re.match(r"^\[stage\+\] sp_prep_wait " + _NUM + r" ms\s+sp_score " + _NUM + r" ms", l)
        if m:
            prep += float(m.group(1))
            score += float(m.group(2))
    if not units or score <= 0:
        raise SystemExit("no [sp-profile] / sp_score lines after the warm-up")
    return dict(encode_ms=round(enc, 3), fusion_ms=round(fus, 3), sp_score_ms=round(score, 3),
                prep_wait_ms=round(prep, 3), units=units, encode_frac=enc / score, fusion_frac=fus / score)


def main():
    side = RP.sidecar()
    st = RP.gpu_state()
    if st.get("compute_apps"):
        sys.exit("GPU not idle (compute apps running) - aborting")
    env = RP.env_for({"DGF_STAGE_PROFILE": "1", "DGF_SP_PROFILE": "1"})
    tmp = tempfile.mkdtemp(prefix="dgf_scoring_split_")
    inputs = ["genome", "megahit"]
    runs = {i: [] for i in inputs}
    for i in inputs:  # one untimed warm-up process per input (page cache, driver)
        subprocess.run(RP.cmd_for(i, True, side, os.path.join(tmp, f"{i}.gff3")), env=env, capture_output=True,
                       text=True, check=True)
    for r in range(REPS):
        for i in (inputs if r % 2 == 0 else inputs[::-1]):
            p = subprocess.run(RP.cmd_for(i, True, side, os.path.join(tmp, f"{i}.gff3")), env=env,
                               capture_output=True, text=True)
            if p.returncode:
                raise SystemExit(f"dgf_infer failed on {i}: {p.stderr[-600:]}")
            runs[i].append(parse(p.stderr))
            print(f"  {i} rep {r + 1}: {runs[i][-1]}", flush=True)
    med = {i: {k: statistics.median(x[k] for x in runs[i]) for k in runs[i][0]} for i in inputs}
    out = dict(
        description="Scoring split: upstream encoder (encode) vs per-candidate work (fusion: upstream-slice gather, "
                    "attention pooling, start tower, head, transfers), [sp-profile] lines of dgf_infer with "
                    "DGF_SP_PROFILE=1 (stream syncs: proportions only), partial genes on, --pipelines 1",
        command=" ".join(["DGF_STAGE_PROFILE=1 DGF_SP_PROFILE=1"] + RP.cmd_for("<input>", True, "<sidecar>", "<gff3>")),
        binary_sha256=hashlib.sha256(open(RP.DGF_INFER, "rb").read()).hexdigest(),
        sidecar=side, gpu=st, platform_profile=st.get("platform_profile"),  # None without the ACPI platform profile
        date=datetime.date.today().isoformat(), reps=REPS, runs=runs, median=med,
        producer="code/producers/run_scoring_split.py")
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}: " + ", ".join(f"{i} encoder {100 * med[i]['encode_frac']:.0f}% / per-candidate "
                                         f"{100 * med[i]['fusion_frac']:.0f}% of scoring" for i in inputs))


if __name__ == "__main__":
    main()
