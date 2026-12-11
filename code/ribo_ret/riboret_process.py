#!/usr/bin/env python3
"""Build an initiation-site P-site signal from retapamulin ribosome profiling (Ribo-RET).

    python riboret_process.py --fastq READS --ref GENOME.fna --gff GENOME.gff --out DIR

Trims adapters (cutadapt, 22-45 nt), maps with mappy (primary, MAPQ >= 3) and calibrates the 5'-end P-site offset per
read length (lengths with >= 20,000 reads) by maximizing the fraction on annotated start codons.
Writes psite_fwd.npy, psite_rev.npy and offsets.tsv to DIR.
"""
import argparse
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import mappy as mp

# most specific first: protocol linkers precede the generic Illumina adapter in the reads
ADAPTERS = ["CACTCGGGCACCAAGG", "CTGTAGGCACCATCAAT", "TGGAATTCTCGGGTGCCAAGG",
            "AGATCGGAAGAGCACACGTCT", "AGATCGGAAGAGC"]


def detect_adapter(fq, n=200000):
    """pick the adapter whose prefix is most often present in the reads"""
    import gzip
    counts = Counter()
    op = gzip.open if fq.endswith(".gz") else open
    with op(fq, "rt") as f:
        for i, line in enumerate(f):
            if i >= n * 4:
                break
            if i % 4 != 1:
                continue
            s = line.strip()
            for a in ADAPTERS:
                if a[:12] in s:
                    counts[a] += 1
    if not counts:
        return None, 0
    a, c = counts.most_common(1)[0]
    return a, c / (n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fastq", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--gff", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lmin", type=int, default=22)
    ap.add_argument("--lmax", type=int, default=45)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ad, frac = detect_adapter(a.fastq)
    print(f"adapter: {ad} (in {frac:.1%} of sampled reads)", file=sys.stderr)
    trimmed = a.fastq.replace(".fastq.gz", "_trim.fq.gz")
    if not os.path.exists(trimmed):
        cmd = [os.environ.get("DGF_CUTADAPT", os.path.join(os.path.dirname(sys.executable), "cutadapt")), "-m", str(a.lmin), "-M", str(a.lmax),
               "--quiet", "-j", "8", "-o", trimmed]
        if ad:
            cmd[1:1] = ["-a", ad]
        subprocess.run(cmd + [a.fastq], check=True)
    print(f"trimmed -> {trimmed}", file=sys.stderr)

    contigs = {n: s.upper() for n, s, q in mp.fastx_read(a.ref)}
    main_c = max(contigs, key=lambda k: len(contigs[k]))
    GL = len(contigs[main_c])
    print(f"reference {main_c} {GL} bp", file=sys.stderr)
    al = mp.Aligner(a.ref, preset="sr", k=14, w=2, n_threads=8, best_n=1)

    nL = a.lmax - a.lmin + 1
    f5 = np.zeros((nL, GL), np.int32)
    r5 = np.zeros((nL, GL), np.int32)
    nr = nm = 0
    for rn, rs, rq in mp.fastx_read(trimmed):
        nr += 1
        L = len(rs)
        if L < a.lmin or L > a.lmax:
            continue
        for h in al.map(rs):
            if h.is_primary and h.mapq >= 3 and h.ctg == main_c:
                nm += 1
                if h.strand == 1:
                    f5[L - a.lmin, h.r_st] += 1
                else:
                    r5[L - a.lmin, h.r_en - 1] += 1
            break
        if nr % 5_000_000 == 0:
            print(f"  {nr/1e6:.0f}M reads {nm/1e6:.1f}M mapped", file=sys.stderr, flush=True)
    print(f"total {nr} reads, {nm} mapped ({100*nm/max(nr,1):.1f}%)", file=sys.stderr)

    starts, cds = [], []
    for line in open(a.gff):
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 9 or p[2] != "CDS" or p[0] != main_c:
            continue
        at = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
        if at.get("pseudo") == "true":
            continue
        lo, hi, st = int(p[3]), int(p[4]), p[6]
        starts.append((lo if st == "+" else hi, st))
        cds.append((lo, hi, st))
    print(f"{len(starts)} annotated start codons for calibration", file=sys.stderr)

    pf = np.zeros(GL, np.int64)
    pr = np.zeros(GL, np.int64)
    rep = []
    for li in range(nL):
        L = li + a.lmin
        tf, tr = f5[li], r5[li]
        tot = tf.sum() + tr.sum()
        if tot < 20000:
            continue
        best, bv = None, -1
        for off in range(4, 22):
            hit = 0
            for s, st in starts:
                if st == "+":
                    j = s - 1 - off
                    if 0 <= j < GL:
                        hit += tf[j]
                else:
                    j = s - 1 + off
                    if 0 <= j < GL:
                        hit += tr[j]
            v = hit / tot
            if v > bv:
                best, bv = off, v
        rep.append((L, int(tot), best, round(bv, 4)))
        print(f"  len {L}: {tot:>9} reads, offset {best}, fraction on annotated starts {bv:.4f}",
              file=sys.stderr, flush=True)
        # every length with enough reads is kept
        pf[best:] += tf[:GL - best]
        pr[:GL - best] += tr[best:]

    np.save(f"{a.out}/psite_fwd.npy", pf)
    np.save(f"{a.out}/psite_rev.npy", pr)
    with open(f"{a.out}/offsets.tsv", "w") as w:
        w.write("read_len\treads\toffset\tfrac_on_starts\n")
        for x in rep:
            w.write("\t".join(map(str, x)) + "\n")

    # quality readout: how concentrated is the signal on annotated starts?
    on = 0
    for s, st in starts:
        arr = pf if st == "+" else pr
        on += arr[max(0, s - 2):s + 1].sum()
    tot = pf.sum() + pr.sum()
    print(f"\nsaved {tot:,} P-sites; {100*on/max(tot,1):.2f}% within +/-1 nt of an annotated start codon",
          file=sys.stderr)
    print("(retapamulin data should concentrate strongly here; untreated data should not)", file=sys.stderr)


if __name__ == "__main__":
    main()
