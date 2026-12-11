#!/usr/bin/env python3
"""Experimental translation-initiation-site (TIS) truth from retapamulin ribosome profiling (Ribo-RET).

Uses only the genome and the RET P-site counts, never an annotation: per stop (both strands, table 11) the in-frame
ATG/GTG/TTG candidates with ORF >= MIN_AA codons are scored by the P-sites within +/-WIN nt of their first base; a stop
with >= 2 candidates is resolved when one carries >= min_reads reads and >= dominance of the summed signal (headline
20 reads, 0.70). Reads $DGF_RIBORET_DIR (riboret_process.py output); writes data/ribo_ret/truth_candidates.tsv.gz
(every stop resolvable at some grid point) and data/ribo_ret/inputs.json.
"""
import gzip
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", ".."))
GENES = os.environ.get("DGF_REPO", os.path.join(os.path.dirname(PAPER), "DeepGeneFinder"))  # the code repo (code/paths.py)
import sys
sys.path.insert(0, os.path.join(PAPER, "code"))
import paths  # noqa: E402
SRC = paths.RIBORET  # DGF_RIBORET_DIR (code/paths.py)
OUT = os.path.join(PAPER, "data", "ribo_ret")
CONTIG = "NZ_CP009273.1"
MIN_AA, WIN = 30, 1
GRID_READS, GRID_DOM = (10, 20, 40), (0.6, 0.7, 0.8)
HEADLINE = (20, 0.70)
STOPS = {"TAA", "TAG", "TGA"}
STARTS = {"ATG", "GTG", "TTG"}
COMP = str.maketrans("ACGTN", "TGCAN")


def rc(s):
    return s.translate(COMP)[::-1]


def read_fasta(p):
    seqs, name, buf = {}, None, []
    for line in open(p):
        if line.startswith(">"):
            if name:
                seqs[name] = "".join(buf)
            name, buf = line[1:].split()[0], []
        else:
            buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def candidates(g):
    """(strand, stopc) -> list of 1-based start coordinates (first base of the start codon), 5'->3'.
    stopc = last base of the stop codon on '+', its first (lowest) base on '-'."""
    L = len(g)
    out = {}
    for strand in "+-":
        s = g if strand == "+" else rc(g)
        for frame in range(3):
            seg = frame
            i = frame
            while i + 3 <= L:
                if s[i:i + 3] in STOPS:
                    st = [j for j in range(seg, i, 3) if s[j:j + 3] in STARTS and (i - j) // 3 >= MIN_AA]
                    if st:
                        if strand == "+":
                            out[(strand, i + 3)] = [x + 1 for x in st]
                        else:
                            out[(strand, L - (i + 3) + 1)] = [L - x for x in st]
                    seg = i + 3
                i += 3
    return out


def resolved(rows, min_reads, dom):
    return [r for r in rows if r["best_reads"] >= min_reads and r["best_reads"] / r["total_reads"] >= dom]


def main():
    fna, gff = os.path.join(SRC, "ref", "genomic.fna"), os.path.join(SRC, "ref", "genomic.gff")
    pf, pr = os.path.join(SRC, "ribo", "ret", "psite_fwd.npy"), os.path.join(SRC, "ribo", "ret", "psite_rev.npy")
    g = read_fasta(fna)[CONTIG].upper()
    L = len(g)
    rf, rr = np.load(pf).astype(np.int64), np.load(pr).astype(np.int64)
    cs_f, cs_r = np.concatenate([[0], np.cumsum(rf)]), np.concatenate([[0], np.cumsum(rr)])

    def ret_at(pos, strand):
        cs = cs_f if strand == "+" else cs_r
        lo, hi = max(0, pos - 1 - WIN), min(L, pos + WIN)
        return int(cs[hi] - cs[lo])

    cands = candidates(g)
    rows, multi = [], 0
    for (strand, stopc), coords in cands.items():
        if len(coords) < 2:
            continue
        multi += 1
        vals = np.array([ret_at(c, strand) for c in coords])
        k = int(vals.argmax())
        if vals[k] < min(GRID_READS):
            continue
        start = coords[k]
        codon = g[start - 1:start + 2] if strand == "+" else rc(g[start - 3:start])
        nt = (stopc - start + 1) if strand == "+" else (start - stopc + 1)
        rows.append(dict(strand=strand, stop=stopc, true_start=start, codon=codon, n_cand=len(coords),
                         best_reads=int(vals[k]), total_reads=int(vals.sum()), protein_aa=nt // 3 - 1))
    rows.sort(key=lambda r: (r["stop"], r["strand"]))
    os.makedirs(OUT, exist_ok=True)
    cols = ["strand", "stop", "true_start", "codon", "n_cand", "best_reads", "total_reads", "protein_aa"]
    with gzip.open(os.path.join(OUT, "truth_candidates.tsv.gz"), "wt") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    grid = {f"{m}_{d}": len(resolved(rows, m, d)) for m in GRID_READS for d in GRID_DOM}
    info = {
        "description": "Ribo-RET experimental TIS truth inputs (build_truth.py)",
        "contig": CONTIG, "genome_length": L,
        "bioproject": "PRJNA503765", "library": "RET_BWK (retapamulin), E. coli BW25113",
        "files": {k: {"path": os.path.relpath(p, SRC), "sha256": sha256(p)}
                  for k, p in (("genome", fna), ("gff", gff), ("psite_fwd", pf), ("psite_rev", pr),
                               ("offsets", os.path.join(SRC, "ribo", "ret", "offsets.tsv")))},
        "ret_psites_total": int(rf.sum() + rr.sum()),
        "definition": {"min_aa": MIN_AA, "window_nt": WIN, "headline_min_reads": HEADLINE[0],
                       "headline_dominance": HEADLINE[1], "grid_min_reads": list(GRID_READS),
                       "grid_dominance": list(GRID_DOM)},
        "n_stops_with_candidate": len(cands), "n_stops_multi_candidate": multi,
        "n_resolved_headline": len(resolved(rows, *HEADLINE)), "n_resolved_grid": grid,
    }
    with open(os.path.join(OUT, "inputs.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("n_stops_multi_candidate", "n_resolved_headline", "n_resolved_grid")}))


if __name__ == "__main__":
    main()
