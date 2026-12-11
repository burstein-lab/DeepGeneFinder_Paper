#!/usr/bin/env python
"""Run GeneLM on sanitized copies (IUPAC codes -> A, coordinates kept) of the g100 genomes it failed on.

Usage: sanitize_genelm_g100.py <genome> ...; env DGF_EVAL_DIR, DGF_OUTDIR (writes genelm_cache/), DGF_PRODUCERS.
"""
import os
import sys
import tempfile

REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
sys.path.insert(0, os.environ["DGF_PRODUCERS"])

from run_genelm import genelm_preds  # noqa: E402

GEN = os.environ["DGF_EVAL_DIR"]
CACHE = os.path.join(os.environ["DGF_OUTDIR"], "genelm_cache")
KEEP = set("ACGTacgt")


def sanitize(src, dst):
    n = 0
    with open(src) as f, open(dst, "w") as w:
        for line in f:
            if line.startswith(">"):
                w.write(line)
                continue
            out = []
            for ch in line.rstrip("\n"):
                if ch in KEEP:
                    out.append(ch)
                else:
                    out.append("A")
                    n += 1
            w.write("".join(out) + "\n")
    return n


def main():
    os.makedirs(CACHE, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for name in sys.argv[1:]:
            fa = os.path.join(GEN, name + ".fasta")
            cp = os.path.join(CACHE, name + ".tsv")
            if os.path.exists(cp):
                print(f"  {name}: cached, skip", flush=True)
                continue
            if not os.path.exists(fa):
                print(f"  {name}: no FASTA, skip", flush=True)
                continue
            san = os.path.join(work, name + ".fasta")
            n = sanitize(fa, san)
            try:
                preds, wall = genelm_preds(name, san, work)
            except Exception as e:  # noqa: BLE001
                print(f"  {name}: FAILED even sanitized ({type(e).__name__}: {e})", flush=True)
                continue
            with open(cp, "w") as w:
                for a, b, st, sc in preds:
                    w.write(f"{a}\t{b}\t{st}\t{'' if sc is None else sc}\n")
            print(f"  {name}: {len(preds)} preds ({wall:.0f}s), {n} ambiguity->A", flush=True)
    print(f"done -> {CACHE} ({len(os.listdir(CACHE))} cached)")


if __name__ == "__main__":
    main()
