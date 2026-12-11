"""Rebuild the scored CAMI contig FASTAs from the raw downloads (fetch_cami.sh) and the cached contig lists.

    python code/cami/make_contigs.py [gsa,megahit]    -> data/cami/contigs/<set>.fa

Contigs are written in source-file order and md5-checked against data/cami/<set>/contigs.md5.json.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402

SRC = {"gsa": os.path.join(CC.RAW, "simulation_short_read", "2018.08.15_09.49.32_sample_0", "contigs",
                           "anonymous_gsa.fasta.gz"),
       "megahit": os.path.join(CC.RAW, "CAMI2_MEGAHIT", "Marine_MA",
                               "marmgCAMI2_short_read_pooled_megahit_assembly_f1k_clean.fasta")}


def stream(fn, keep):
    import gzip
    op = gzip.open if fn.endswith(".gz") else open
    name, buf = None, []
    with op(fn, "rt") as f:
        for line in f:
            if line[0] == ">":
                if name is not None and name in keep:
                    yield name, "".join(buf)
                name, buf = line[1:].split()[0], []
            elif name in keep:
                buf.append(line.strip())
    if name is not None and name in keep:
        yield name, "".join(buf)


def main():
    sets = sys.argv[1].split(",") if len(sys.argv) > 1 else list(CC.SETS)
    os.makedirs(CC.CONTIGS, exist_ok=True)
    bad = 0
    for cset in sets:
        names = {f["name"] for f in CC.load_frags(cset)}
        out = CC.contigs_fa(cset)
        h, n = hashlib.md5(), 0
        with open(out + ".part", "w") as fo:
            for name, seq in stream(SRC[cset], names):
                rec = f">{name}\n{seq}\n"
                fo.write(rec)
                h.update(rec.encode())
                n += 1
        os.replace(out + ".part", out)
        ref = json.load(open(os.path.join(CC.D, cset, "contigs.md5.json")))
        ok = h.hexdigest() == ref["contigs.fa"] and n == ref["n_contigs"]
        bad += not ok
        print(f"{cset}: {n} contigs -> {os.path.relpath(out, CC.PAPER_ROOT)}  md5 {h.hexdigest()} "
              f"{'== study' if ok else '!= study ' + ref['contigs.fa']}", flush=True)
    if bad:
        raise SystemExit("contig FASTA differs from the study's")


if __name__ == "__main__":
    main()
