#!/usr/bin/env python
"""Dataset composition: train / tune / eval split sizes and coding vs non-coding ORF lengths.

Split sizes come from the code repository's genome lists (the only part the paper uses); gene lengths from the RefSeq
GFFs and candidate lengths from the shared ORF finder on the 98 development genomes ($DGF_EVAL_V3). Writes
data/species_out/data_dist.json.

    python code/producers/data_dist.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
PAPER_ROOT = os.path.abspath(os.path.join(_HD, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, _HD)
sys.path.insert(0, os.path.dirname(_HD))  # code/ (paths)

import numpy as np  # noqa: E402

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from gene_finder.preprocess.candidate_windows import genome_candidates  # noqa: E402
import paths  # noqa: E402
from run_benchmark import read_fasta  # noqa: E402

OUT = os.environ.get("DGF_OUTDIR", os.path.join(PAPER_ROOT, "data", "species_out"))
# genome lists of the code repository: 684 training (role "train") and validation genomes, 98 development genomes
TRAIN_LIST = os.path.join(REPO, "scripts", "data", "genome_sets", "train_684.tsv")
EVAL_LIST = os.path.join(REPO, "scripts", "data", "genome_sets", "eval_98.tsv")
MINLEN = 90
N_CAND_GENOMES = 15  # candidate enumeration is heavy; sample for the non-gene length distribution


def genomes():
    """(name, fasta, gff) of the 98 development genomes ($DGF_EVAL_V3), in GFF-path order."""
    gffs = sorted(glob.glob(os.path.join(paths.EVAL_V3, "*.gff")))
    if not gffs:
        raise SystemExit(f"no .gff in {paths.EVAL_V3}: set DGF_EVAL_V3 to the 98 development genomes")
    return [(os.path.basename(g)[:-4], g[:-4] + ".fasta", g) for g in gffs]


def split_counts():
    def rows(path):
        with open(path) as f:
            return list(csv.DictReader((line for line in f if not line.startswith("#")), delimiter="\t"))

    train = rows(TRAIN_LIST)
    n_train = sum("train" in r["roles"].split(",") for r in train)
    return {"train": n_train, "eval": len(train) - n_train, "test": len(rows(EVAL_LIST))}


def main():
    gs = genomes()
    # gene lengths over all eval genomes
    gene_lens = []
    for _n, _fa, gff in gs:
        for (s, e, _st) in load_ground_truth_gff(gff):
            gene_lens.append(e - s)
    # candidate and negative lengths on the first N_CAND_GENOMES genomes
    cand_lens, neg_lens = [], []
    n_pos_in_cand = 0
    for _n, fa, gff in gs[:N_CAND_GENOMES]:
        gt = load_ground_truth_gff(gff)
        for seq in read_fasta(fa).values():
            cands, _f, _r, _nn = genome_candidates(seq, MINLEN)
            for (a, b, st) in cands:
                cand_lens.append(b - a)
                if (a, b, st) in gt:
                    n_pos_in_cand += 1
                else:
                    neg_lens.append(b - a)

    gene_lens = np.array(gene_lens)
    cand_lens = np.array(cand_lens)
    neg_lens = np.array(neg_lens)

    def summary(x):
        x = np.asarray(x, float)
        return {"n": int(x.size), "median": float(np.median(x)), "mean": float(x.mean()),
                "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))}

    def sample_sorted(x, k=20000):
        x = np.sort(np.asarray(x, float))
        if x.size > k:
            x = x[np.linspace(0, x.size - 1, k).astype(int)]
        return [round(v, 1) for v in x.tolist()]

    result = {
        "splits": split_counts(),
        "gene_len": summary(gene_lens),
        "candidate_len": summary(cand_lens),
        "negative_len": summary(neg_lens),
        "n_cand_genomes_sampled": N_CAND_GENOMES,
        "pos_frac_of_candidates": round(n_pos_in_cand / max(cand_lens.size, 1), 5),
        "gene_len_cdf": sample_sorted(gene_lens),
        "negative_len_cdf": sample_sorted(neg_lens),
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "data_dist.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("splits:", result["splits"])
    print("gene_len:", result["gene_len"])
    print("candidate_len:", result["candidate_len"], "pos_frac", result["pos_frac_of_candidates"])
    print(f"saved -> {OUT}/data_dist.json")


if __name__ == "__main__":
    main()
