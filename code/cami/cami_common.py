"""Paths, strata and loaders shared by the CAMI II marine scripts (code/cami/*).

data/cami/: raw/ (downloads), work/ (ground-truth build intermediates) and contigs/<set>.fa (make_contigs.py) are not
in git; annotation/, <set>/frags.npz (scored contigs + contig-local ground truth: genes and neutral 'ign' genes),
calls/<set>/*.npz (per-caller calls), results/*.json (score_cami.py) and the build_tables.py outputs are.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(PAPER_ROOT, "code", "dgf_partial"))
import callsio  # noqa: E402

D = os.path.join(PAPER_ROOT, "data", "cami")
RAW = os.path.join(D, "raw")
WORK = os.path.join(D, "work")
CONTIGS = os.path.join(D, "contigs")
RES = os.path.join(D, "results")
SETS = ("gsa", "megahit")
STRATA = ["<1kb", "1-2kb", "2-5kb", "5-20kb", "20-100kb", ">=100kb"]
EDGES = [(0, 1000), (1000, 2000), (2000, 5000), (5000, 20000), (20000, 100000), (100000, 10**12)]


def stratum(L):
    return STRATA[next(i for i, (a, b) in enumerate(EDGES) if a <= L < b)]


def calls_dir(cset):
    return os.path.join(D, "calls", cset)


def contigs_fa(cset):
    return os.path.join(CONTIGS, f"{cset}.fa")


def save_frags(cset, frags):
    """Save frags (dicts from gt_03_build_gt.py: name, genome, acc, f1, src, genes, ign[, identity])."""
    os.makedirs(os.path.join(D, cset), exist_ok=True)
    np.savez_compressed(
        os.path.join(D, cset, "frags.npz"),
        name=np.array([f["name"] for f in frags]), genome=np.array([f["genome"] for f in frags]),
        acc=np.array([f["acc"] for f in frags]), f1=np.array([f["f1"] for f in frags], np.int64),
        src=np.array([f["src"] for f in frags], np.int64).reshape(-1, 3),
        identity=np.array([f.get("identity", np.nan) for f in frags], np.float64),
        **callsio.table([f["genes"] for f in frags], "g"), **callsio.table([f["ign"] for f in frags], "i"))


def load_frags(cset):
    """Load the frag dicts of a set, sorted by contig name."""
    z = np.load(os.path.join(D, cset, "frags.npz"), allow_pickle=False)
    n = len(z["f1"])
    genes, ign = callsio.untable(z, "g", n), callsio.untable(z, "i", n)
    name, genome, acc = z["name"].tolist(), z["genome"].tolist(), z["acc"].tolist()
    f1, src, ident = z["f1"].tolist(), z["src"].tolist(), z["identity"].tolist()
    out = []
    for i in range(n):
        f = dict(name=name[i], gname=name[i], contig=name[i], f0=0, f1=f1[i], genome=genome[i], acc=acc[i],
                 src=tuple(src[i]), genes=genes[i], ign=ign[i])
        if ident[i] == ident[i]:  # not NaN (MEGAHIT only)
            f["identity"] = ident[i]
        out.append(f)
    return out


def training_overlap():
    return json.load(open(os.path.join(D, "annotation", "training_overlap.json")))["genomes"]


def read_fasta(fn, keep=None):
    import gzip
    op = gzip.open if fn.endswith(".gz") else open
    out, name, buf = {}, None, []
    with op(fn, "rt") as f:
        for line in f:
            if line[0] == ">":
                if name is not None and (keep is None or name in keep):
                    out[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            elif keep is None or name in keep:
                buf.append(line.strip())
    if name is not None and (keep is None or name in keep):
        out[name] = "".join(buf)
    return out
