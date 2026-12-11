# Ground truth, step 2: stratified subsample of the CAMI II pooled MEGAHIT assembly (paths via cami_common).
"""Stratified random subsample (seed 0) of the CAMI II marine pooled MEGAHIT assembly, contigs >= 1 kb.

Caps per contig-length stratum in CAPS. Writes data/cami/work/megahit/sub.fa (input of the alignment step).
"""
import os, random

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cami_common as CC  # noqa: E402

SRC = os.path.join(CC.RAW, "CAMI2_MEGAHIT", "Marine_MA", "marmgCAMI2_short_read_pooled_megahit_assembly_f1k_clean.fasta")
OUT = os.path.join(CC.WORK, "megahit")
CAPS = [(1000, 2000, 40000), (2000, 5000, 30000), (5000, 10**12, None)]


def read_fasta(fn):
    name, buf = None, []
    with open(fn) as f:
        for line in f:
            if line[0] == ">":
                if name:
                    yield name, "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        yield name, "".join(buf)


def main():
    os.makedirs(OUT, exist_ok=True)
    names = {i: [] for i in range(len(CAPS))}
    for n, s in read_fasta(SRC):
        L = len(s)
        for i, (a, b, _) in enumerate(CAPS):
            if a <= L < b:
                names[i].append(n)
    rng = random.Random(0)
    keep = set()
    for i, (a, b, cap) in enumerate(CAPS):
        v = sorted(names[i])
        if cap and len(v) > cap:
            v = rng.sample(v, cap)
        keep |= set(v)
        print(a, b, len(names[i]), "->", len(v))
    with open(f"{OUT}/sub.fa", "w") as f:
        for n, s in read_fasta(SRC):
            if n in keep:
                f.write(f">{n}\n{s}\n")


if __name__ == "__main__":
    main()
