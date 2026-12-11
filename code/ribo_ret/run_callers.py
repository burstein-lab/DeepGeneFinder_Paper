#!/usr/bin/env python3
"""Run every CPU caller on the Ribo-RET genome (E. coli BW25113, NZ_CP009273.1) for the experimental start benchmark.

Writes data/ribo_ret/calls/<caller>.tsv.gz (strand, start, stop; 1-based closed in gene orientation, start > stop on
'-'). Baselines use the genus-panel runners of code/producers/run_benchmark.py unchanged; GeneLM needs the GPU.
DGF: lean_cl1_edge.pt via the Python backend on CPU (fp32), default predict pipeline; DGF_network_argmax is the network
alone (best start per stop); the speed variants DGF_c048 / DGF_c016w24 / DGF_c004w16 run exactly as DGF.

    python code/ribo_ret/run_callers.py [caller ...]      # default: all; CPU (GeneLM: GPU), run under nice -n 19
"""
import gzip
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", ".."))
GENES = os.environ.get("DGF_REPO", os.path.join(os.path.dirname(PAPER), "DeepGeneFinder"))  # the code repo
sys.path.insert(0, os.path.join(PAPER, "code", "producers"))
os.environ.setdefault("DGF_GMS2", os.path.join(os.environ.get("DGF_EXTERNAL", os.path.join(PAPER, "external")), "gms2_linux_64", "gms2.pl"))
os.environ.setdefault("DGF_MGM2", os.path.join(os.environ.get("DGF_EXTERNAL", os.path.join(PAPER, "external")), "MetaGeneMark2_linux", "run_mgm2.pl"))
sys.path.insert(0, os.path.join(PAPER, "code"))
import paths  # noqa: E402
SRC = paths.RIBORET  # DGF_RIBORET_DIR (code/paths.py)
FNA = os.path.join(SRC, "ref", "genomic.fna")
OUT = os.path.join(PAPER, "data", "ribo_ret", "calls")
PY = os.environ.get("DGF_VENV", sys.executable)
GENELM_DIR = os.environ.get("DGF_GENELM_DIR", os.path.join(os.environ.get("DGF_EXTERNAL", os.path.join(PAPER, "external")), "GeneLM", "run-as-script"))
CKPT = os.path.join(os.environ.get("DGF_MODELS", os.path.join(GENES, "models", "genemodel")), "lean_cl1_edge.pt")

DGF_COMMON = ["--device", "cpu", "--precision", "fp32", "--no-tensor-cores",
              "--genetic-code", "11", "--out-format", "tsv", "--no-report", "--no-tqdm"]
DGF_ARMS = {"DGF": [], "DGF_network_argmax": ["--no-gbm", "--no-wis", "--threshold", "0"]}
DGF_VARIANTS = {f"DGF_{v}": os.path.join(os.path.dirname(CKPT), f"lean_cl1_edge_fast_{v}.pt")
                for v in ("c048", "c016w24", "c004w16")}  # the speed variants of Table 2, run as the 'DGF' arm


def write(name, rows):
    """rows: (strand, start, stop) 1-based, start/stop in gene orientation."""
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, f"{name}.tsv.gz"), "wt") as f:
        f.write("strand\tstart\tstop\n")
        for r in sorted(set(rows), key=lambda r: (min(r[1], r[2]), r[0])):
            f.write("%s\t%d\t%d\n" % r)
    print(f"{name}: {len(set(rows)):,} calls", flush=True)


def from_norm(preds):
    """run_benchmark tuples (start0, stop, strand(+1/-1), score) -> (strand, start, stop) in gene orientation."""
    out = []
    for s0, e, st, _ in preds:
        lo, hi = s0 + 1, e
        out.append(("+", lo, hi) if st == 1 else ("-", hi, lo))
    return out


def run_dgf(arm, ckpt=CKPT):
    with tempfile.TemporaryDirectory() as td:
        cmd = [PY, "-m", "gene_finder", "predict", FNA, "--ckpt", ckpt, *DGF_COMMON, *DGF_ARMS[arm], "-o", td]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        subprocess.run(cmd, check=True, cwd=GENES, env=env, stdout=subprocess.DEVNULL)
        import pandas as pd

        p = pd.read_csv(os.path.join(td, "predictions.tsv"), sep="\t")
    if arm == "DGF_network_argmax":  # best start per (strand, stop)
        p["stopc"] = p["stop"].where(p.strand == "+", p["start"])
        p = p.sort_values("score", ascending=False).groupby(["strand", "stopc"], as_index=False).first()
    return [("+", int(r.start), int(r.stop)) if r.strand == "+" else ("-", int(r.stop), int(r.start))
            for r in p.itertuples()]


def run_genelm(norm):
    """GeneLM's released weights on the genome -> run_benchmark tuples, as code/producers/run_genelm.genelm_preds."""
    with tempfile.TemporaryDirectory() as td:
        cmd = [os.path.join(GENELM_DIR, ".genelm_env", "bin", "python"), "run_single.py", "--in_fasta", FNA,
               "--format", "GFF", "--device", "cuda:0", "--out_dir", td, "--filename", "riboret"]
        subprocess.run(cmd, cwd=GENELM_DIR, check=True, capture_output=True, timeout=4 * 3600)
        gff = os.path.join(td, "riboret.gff")
        if not os.path.exists(gff):
            raise SystemExit(f"GeneLM wrote no GFF in {td}: {os.listdir(td)}")
        preds = []
        for line in open(gff):
            p = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(p) < 7 or p[2] != "CDS":
                continue
            try:
                sc = float(p[5])
            except ValueError:
                sc = None
            preds.append((*norm(int(p[3]), int(p[4]), p[6]), sc))
    return preds


def main():
    import run_benchmark as B

    runners = {
        "DGF": lambda: run_dgf("DGF"),
        "DGF_network_argmax": lambda: run_dgf("DGF_network_argmax"),
        **{k: (lambda c=c: run_dgf("DGF", c)) for k, c in DGF_VARIANTS.items()},
        "Prodigal_single": lambda: from_norm(B.run_prodigal(FNA, meta=False)),
        "Prodigal_meta": lambda: from_norm(B.run_prodigal(FNA, meta=True)),
        "GeneMarkS2": lambda: from_norm(B.run_gms2(FNA)),
        "MetaGeneMark2": lambda: from_norm(B.run_metagenemark2(FNA)),
        "Glimmer3": lambda: from_norm(B.run_glimmer3(FNA)),
        "FragGeneScan": lambda: from_norm(B.run_fraggenescan(FNA)),
        "Balrog": lambda: from_norm(B.run_balrog(FNA)),
        "GeneLM": lambda: from_norm(run_genelm(B.norm)),  # GPU
    }
    for name in sys.argv[1:] or runners:
        rows = runners[name]()
        if not rows:
            raise SystemExit(f"{name}: no calls (runner failed)")
        write(name, rows)


if __name__ == "__main__":
    main()
