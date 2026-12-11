#!/usr/bin/env python
"""GeneLM on one genome (a library): genelm_preds() runs its released weights and parses the GFF into calls."""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import time

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
sys.path.insert(0, _HD)
sys.path.insert(0, os.path.dirname(_HD))  # code/ (paths)

import paths  # noqa: E402
from run_benchmark import norm  # noqa: E402

# the GeneLM checkout of install_genelm.sh
GENELM_DIR = os.environ.get("DGF_GENELM_DIR", os.path.join(paths.EXTERNAL, "GeneLM", "run-as-script"))
GENELM_PY = os.path.join(GENELM_DIR, ".genelm_env/bin/python")


def genelm_preds(name, fa, workdir):
    """Run GeneLM on one genome: ([(start0, stop, strand, prob)], wall seconds)."""
    outdir = os.path.join(workdir, name)
    os.makedirs(outdir, exist_ok=True)
    cmd = [GENELM_PY, "run_single.py", "--in_fasta", os.path.abspath(fa), "--format", "GFF",
           "--device", "cuda:0", "--out_dir", outdir, "--filename", name]
    t0 = time.time()
    subprocess.run(cmd, cwd=GENELM_DIR, check=True, capture_output=True, timeout=10800)
    wall = time.time() - t0
    gff = os.path.join(outdir, name + ".gff")
    if not os.path.exists(gff):
        cand = glob.glob(os.path.join(outdir, "*.gff"))
        gff = cand[0] if cand else gff
    preds = []
    with open(gff) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 7 and p[2] == "CDS":
                try:
                    sc = float(p[5])
                except ValueError:
                    sc = None
                preds.append((*norm(int(p[3]), int(p[4]), p[6]), sc))
    return preds, wall
