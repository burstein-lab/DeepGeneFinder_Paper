#!/usr/bin/env python
"""Run GeneLM over every genome of the held-out panel, scored against the same RefSeq GT as every other method.

Resumable: each genome's predictions are cached under out/genelm_cache/{name}.tsv, and out/genelm_full.json is
rewritten after every genome. Genomes and out/ are run_benchmark's DGF_EVAL_DIR / DGF_OUTDIR (default: genus panel).

    python code/producers/run_genelm_full.py            # all held-out genomes
    python code/producers/run_genelm_full.py --limit 90
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
sys.path.insert(0, _HD)

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from run_benchmark import EVAL_DIR, OUT, run_prodigal, score_method  # noqa: E402
from run_benchmark import genomes as panel_genomes  # noqa: E402
from run_genelm import genelm_preds  # noqa: E402

CACHE = os.path.join(OUT, "genelm_cache")  # overridden in main() via --cache


def cache_load(name):
    p = os.path.join(CACHE, name + ".tsv")
    if not os.path.exists(p):
        return None
    preds = []
    for ln in open(p):
        a, b, st, sc = ln.rstrip("\n").split("\t")
        preds.append((int(a), int(b), int(st), None if sc == "" else float(sc)))  # strand is int, not str
    return preds


def cache_save(name, preds):
    p = os.path.join(CACHE, name + ".tsv")
    with open(p, "w") as f:
        for a, b, st, sc in preds:
            f.write(f"{a}\t{b}\t{st}\t{'' if sc is None else sc}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="cap number of genomes (default: all)")
    ap.add_argument("--out", default="genelm_full.json", help="output json under out/")
    ap.add_argument("--cache", default="genelm_cache", help="per-genome pred cache dir under out/")
    args = ap.parse_args()
    global CACHE
    CACHE = os.path.join(OUT, args.cache)
    os.makedirs(CACHE, exist_ok=True)

    # small to large: quick wins first
    genomes = sorted(panel_genomes(), key=lambda g: os.path.getsize(g[1]))
    if args.limit:
        genomes = genomes[: args.limit]
    print(f"GeneLM full run: {len(genomes)} genomes (basis {EVAL_DIR})", flush=True)

    gl_pg, ps_pg, pm_pg, done = [], [], [], []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as work:
        for i, (name, fa, gff) in enumerate(genomes):
            gt = load_ground_truth_gff(gff)
            preds = cache_load(name)
            if preds is None:
                try:
                    preds, wall = genelm_preds(name, fa, work)
                except Exception as e:  # noqa: BLE001 - GeneLM sometimes emits no GFF / times out; skip genome
                    print(f"  [{i+1}/{len(genomes)}] {name}: FAILED ({type(e).__name__}); skipped", flush=True)
                    continue
                cache_save(name, preds)
                print(f"  [{i+1}/{len(genomes)}] {name}: {len(preds)} preds ({wall:.0f}s), GT {len(gt)}", flush=True)
            else:
                print(f"  [{i+1}/{len(genomes)}] {name}: cached ({len(preds)} preds)", flush=True)
            gl_pg.append((gt, preds))
            ps_pg.append((gt, run_prodigal(fa, meta=False)))
            pm_pg.append((gt, run_prodigal(fa, meta=True)))
            done.append(name)
            # incremental checkpoint after every genome
            out = {
                "basis": EVAL_DIR, "n_genomes": len(done), "wall_s": round(time.time() - t0, 1),
                "subset": done,
                "GeneLM": score_method("GeneLM", gl_pg),
                "Prodigal single": score_method("Prodigal single", ps_pg),
                "Prodigal meta": score_method("Prodigal meta", pm_pg),
            }
            json.dump(out, open(os.path.join(OUT, args.out), "w"), indent=2)
    print(f"\nGeneLM {out['GeneLM']['micro_F1']} micro / {out['GeneLM']['macro_F1']} macro "
          f"over {len(done)} genomes -> out/{args.out}", flush=True)


if __name__ == "__main__":
    main()
