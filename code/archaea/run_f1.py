#!/usr/bin/env python
"""Measurement producer (not run by the build; GPU): agreement of DGF with the NCBI annotation on a genome set.

Protocol of `benchmark-genome --cpp-sidecar --rerank` (table 11) plus a stop match (same stop and strand); predictions
on contigs shorter than MIN_CONTIG (20 kb) are dropped, their reference genes still count. An eval dir holds
<stem>.fasta + <stem>.gff per genome.

    python code/archaea/run_f1.py archaea175   # $DGF_ARCHAEA_GENOMES (default data/archaea/genomes):
                                               #   manifests/archaea_one_per_genus_175.csv -> data/archaea/f1_archaea175.json
    python code/archaea/run_f1.py <eval_dir> <out.json>

Needs the deployed lean_cl1_edge engine (or --sidecar / $DGF_SIDECAR), dgf_infer ($DGF_INFER) and, for a source
build, $DGF_LD_LIBRARY_PATH.
Writes <out stem>_pred/<i>.gff and the JSON (exact and stop P/R/F1, per genome); --rescore needs no GPU.
"""
import argparse
import glob
import json
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402

sys.path.insert(1, paths.REPO)
from gene_finder.data.ground_truth import gff_or_warn  # noqa: E402
from gene_finder.evaluation.metrics import prf  # noqa: E402
from gene_finder.evaluation.protocol import genome_files, gt_by_record  # noqa: E402
from gene_finder.inference.cpp_manifest import read_cds_calls, run_manifest  # noqa: E402
from gene_finder.preprocess.candidate_windows import MIN_CONTIG  # noqa: E402
from gene_finder.preprocess.fasta import read_fasta  # noqa: E402

STEM = "lean_cl1_edge"
A = os.path.join(paths.DATA, "archaea")
SETS = {"archaea175": os.environ.get("DGF_ARCHAEA_GENOMES", os.path.join(A, "genomes"))}
DGF_INFER = os.environ.get("DGF_INFER", os.path.join(paths.REPO, "gene_finder_cpp", "build", "dgf_infer"))
log = logging.getLogger("run_f1")


def default_sidecar() -> str:
    """$DGF_SIDECAR, else the one deployed engine of the default model under $DGF_REPO/outputs/rt_engines/."""
    if os.environ.get("DGF_SIDECAR"):
        return os.environ["DGF_SIDECAR"]
    hits = sorted(glob.glob(os.path.join(paths.REPO, "outputs", "rt_engines", "*", STEM, STEM + ".singlepass.json")))
    if len(hits) != 1:
        raise SystemExit(f"need exactly one deployed {STEM} engine under $DGF_REPO/outputs/rt_engines, found "
                         f"{len(hits)}: set DGF_SIDECAR or pass --sidecar")
    return hits[0]


def stop_key(c):
    """(record..., 3' coordinate, strand); strand is +1/-1 in both the predictions and the ground truth."""
    start0, stop, strand = c[-3:]
    fwd = strand in (1, "+", "+1")
    return (*c[:-3], stop if fwd else start0, strand)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", help="a genome dir, or a set name: " + ", ".join(SETS))
    ap.add_argument("out", nargs="?", help="output JSON (default for a set name: data/archaea/f1_<set>.json)")
    ap.add_argument("--n", type=int, default=10**6, help="only the first N genomes (sorted)")
    ap.add_argument("--sidecar", default=None, help="engine sidecar (default: $DGF_SIDECAR or the deployed one)")
    ap.add_argument("--rescore", action="store_true", help="score the saved predictions instead of running dgf_infer")
    a = ap.parse_args()
    label = a.eval_dir  # the env variable for a set, else the dir as given
    if a.eval_dir in SETS:
        label = {"archaea175": "$DGF_ARCHAEA_GENOMES"}[label]
        a.out = a.out or os.path.join(A, f"f1_{a.eval_dir}.json")
        a.eval_dir = SETS[a.eval_dir]
    elif not a.out:
        ap.error("out is required with an eval dir")
    files = genome_files(a.eval_dir)[: a.n]
    flags = ["--wis", "--length-threshold", "--keep-argmax-with-wis", "--genetic-code", "11", "-f", "gff3",
             "--pipelines", "auto"]  # = evaluate_cpp(rerank=True)
    pred_dir = os.path.splitext(a.out)[0] + "_pred"
    t0 = time.time()
    sidecar = a.sidecar or (None if a.rescore else default_sidecar())
    if a.rescore:  # saved <pred_dir>/<i>.gff, in genome_files order
        outs = [os.path.join(pred_dir, f"{i}.gff") for i in range(len(files))]
        assert all(os.path.exists(o) for o in outs), "missing saved predictions"
    else:
        os.environ.update(paths.ld_env())  # TensorRT / arrow libraries for the dgf_infer subprocess
        r, outs = run_manifest(DGF_INFER, sidecar, files, pred_dir, flags)
    rows, P, G, Ps, Gs = [], set(), set(), set(), set()
    for gi, fa in enumerate(files):
        gff = gff_or_warn(fa, log)
        if gff is None:
            continue
        seqs = read_fasta(fa)
        keep = {name.split()[0] for name, seq in seqs.items() if len(seq) >= MIN_CONTIG}
        pred = read_cds_calls(outs[gi], keep)
        gt = {(rid, *c) for rid, g in gt_by_record(fa, gff, None).items() for c in g}
        ps, gs = {stop_key(x) for x in pred}, {stop_key(x) for x in gt}
        e, s = prf(pred, gt), prf(ps, gs)
        rows.append({"genome": os.path.basename(fa)[:-6], "n_gt": len(gt), "n_pred": len(pred),
                     "bp": sum(len(v) for v in seqs.values()), "gc": float(np.mean([
                         (v.upper().count("G") + v.upper().count("C")) / max(len(v), 1) for v in seqs.values()])),
                     "exact": [round(x, 5) for x in e], "stop": [round(x, 5) for x in s]})
        P |= {(gi, *x) for x in pred}
        G |= {(gi, *x) for x in gt}
        Ps |= {(gi, *x) for x in ps}
        Gs |= {(gi, *x) for x in gs}
    res = {"eval_dir": label,
           "sidecar": os.path.relpath(sidecar, paths.REPO) if sidecar else "(rescored saved predictions)",
           "protocol": "evaluate_cpp(rerank=True) + stop match",
           "n": len(rows), "n_gt": len(G), "n_pred": len(P), "seconds": round(time.time() - t0, 1),
           "exact_micro": prf(P, G), "exact_macro": [float(np.mean([g["exact"][i] for g in rows])) for i in range(3)],
           "stop_micro": prf(Ps, Gs), "stop_macro": [float(np.mean([g["stop"][i] for g in rows])) for i in range(3)],
           "per_genome": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{a.eval_dir}: {len(rows)} genomes | exact micro P/R/F1 {[round(x, 4) for x in res['exact_micro']]} "
          f"macro F1 {res['exact_macro'][2]:.4f} | stop micro F1 {res['stop_micro'][2]:.4f} macro {res['stop_macro'][2]:.4f}")


if __name__ == "__main__":
    main()
