#!/usr/bin/env python
"""Score the baseline callers on the 100-genome held-out set against RefSeq and the Swiss-Prot verified starts.

Each tool runs once per genome and its calls are cached (preds_cache/); writes bench100.json (RefSeq exact-match
P/R/F1), sp_panel.json (verified-start metrics) and per_genome.json. DGF's calls come from
code/heldout_g100/measure_reranker_all.py.

    python code/producers/run_heldout_all.py --tools "Prodigal single" "Prodigal meta" Glimmer3 FragGeneScan \
        GeneMarkS2 MetaGeneMark2                       # classical tools
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
import time

_HD = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
PAPER_ROOT = os.path.abspath(os.path.join(_HD, "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, _HD)
import run_benchmark as RB  # noqa: E402
from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402
from gene_finder.evaluation.metrics import prf  # noqa: E402

# verified-start GFFs (default: the genus-disjoint panel's)
SPGFF = os.environ.get("DGF_SPGFF", os.path.join(PAPER_ROOT, "data", "heldout_g100", "sp_gff"))
CACHE = os.path.join(RB.OUT, "preds_cache")
MIN_VERIFIED = 20  # verified starts a genome needs to join the panel
os.makedirs(CACHE, exist_ok=True)


def cache_path(tool, name):
    return os.path.join(CACHE, tool.replace(" ", "_"), f"{name}.tsv")


def load_cached(tool, name):
    p = cache_path(tool, name)
    if not os.path.exists(p):
        return None
    out = []
    for line in open(p):
        a, b, st, sc = line.rstrip("\n").split("\t")
        out.append((int(a), int(b), int(st), None if sc == "" else float(sc)))
    return out


def save_cached(tool, name, preds):
    p = cache_path(tool, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as w:
        for (a, b, st, sc) in preds:
            w.write(f"{a}\t{b}\t{st}\t{'' if sc is None else sc}\n")


def verified_metrics(pset, verified):
    """verified: set of (a,b,strand). Returns (detected, exact, n) for this genome.
    detected = verified genes whose (stop,strand) the tool also predicts;
    exact    = verified genes predicted with the exact (start,stop,strand)."""
    pred_stops = {(b if st == 1 else a, st) for (a, b, st) in pset}
    detected = exact = 0
    for (a, b, st) in verified:
        stopkey = (b if st == 1 else a, st)
        if stopkey in pred_stops:
            detected += 1
        if (a, b, st) in pset:
            exact += 1
    return detected, exact, len(verified)


def sp_genomes():
    out = []
    for g in sorted(glob.glob(f"{SPGFF}/*.gff")):
        name = os.path.basename(g)[:-4]
        v = load_ground_truth_gff(g)
        if len(v) >= MIN_VERIFIED:
            out.append((name, v))
    return out


def _f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def add_verified(store, method, per_genome_verified, subset=False):
    """Store the verified-start metric (Table 1) of a method, micro and macro.

    per_genome_verified: [(name, detected, exact, n)]; precision = exact / detected, recall = exact / n."""
    D = sum(d for _, d, _, _ in per_genome_verified)
    E = sum(e for _, _, e, _ in per_genome_verified)
    N = sum(n for _, _, _, n in per_genome_verified)
    micro_p = E / D if D else 0.0
    micro_r = E / N if N else 0.0
    macro_f1 = [_f1(e / d if d else 0.0, e / n if n else 0.0) for _, d, e, n in per_genome_verified if n]
    store[method] = {
        "method": method,
        "start_F1_micro": round(_f1(micro_p, micro_r), 4),        # headline
        "start_F1_macro": round(sum(macro_f1) / len(macro_f1), 4) if macro_f1 else None,
        "start_acc_micro": round(micro_p, 4) if D else None,      # precision: exact | detected
        "exact_recall_micro": round(micro_r, 4) if N else None,   # recall: exact | verified
        "detection_recall_micro": round(D / N, 4) if N else None,
        "n_verified": N, "n_detected": D, "n_exact": E, "n_genomes": len(per_genome_verified),
        "subset": subset,
        "per_genome": {name: [d, e, n] for name, d, e, n in per_genome_verified},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="+", default=["Prodigal single", "Prodigal meta", "Glimmer3",
                                                   "FragGeneScan", "GeneMarkS2", "MetaGeneMark2"])
    ap.add_argument("--allow-failures", action="store_true",
                    help="score a genome whose runner failed as 0 predictions (never cached) instead of stopping")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8, help="parallel genomes per tool")
    args = ap.parse_args()

    gs = RB.genomes(args.limit)
    spg = dict(sp_genomes())
    print(f"{len(gs)} genomes; {len(spg)} with >={MIN_VERIFIED} verified starts "
          f"(total {sum(len(v) for v in spg.values())})", flush=True)

    bench = json.load(open(os.path.join(RB.OUT, "bench100.json"))) if os.path.exists(
        os.path.join(RB.OUT, "bench100.json")) else {}
    panel = json.load(open(os.path.join(RB.OUT, "sp_panel.json"))) if os.path.exists(
        os.path.join(RB.OUT, "sp_panel.json")) else {}
    pgpath = os.path.join(RB.OUT, "per_genome.json")   # method -> {genome: RefSeq exact-match F1}
    pergenome = json.load(open(pgpath)) if os.path.exists(pgpath) else {}

    for tool in args.tools:
        runner = RB.BASELINES[tool]
        t0 = time.time()

        failed, ran = [], []

        def get(item, _tool=tool, _runner=runner):
            name, fa, gff = item
            preds = load_cached(_tool, name)
            if preds is None:
                ran.append(name)
                try:
                    preds = _runner(fa)
                except Exception as e:  # noqa: BLE001
                    # not cached, so a later run retries the genome
                    print(f"  [{_tool}] {name} FAILED (not cached): {e}", flush=True)
                    failed.append(name)
                    return name, gff, []
                save_cached(_tool, name, preds)
            return name, gff, preds

        per_ref, per_ver, done, pgf1 = [], [], 0, {}
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            results = list(ex.map(get, gs))
        if failed and not args.allow_failures:
            raise SystemExit(f"{tool}: {len(failed)} genome(s) failed ({', '.join(sorted(failed)[:10])}"
                             f"{' ...' if len(failed) > 10 else ''}); nothing written for this tool. Fix the "
                             "cause and rerun (cached genomes are skipped), or pass --allow-failures")
        for name, gff, preds in results:
            pset = {(a, b, st) for (a, b, st, _) in preds}
            gt = load_ground_truth_gff(gff)
            per_ref.append((gt, preds))
            pgf1[name] = round(prf(pset, gt)[2], 4)     # per_genome.json (not used by the paper)
            if name in spg:
                d, e, n = verified_metrics(pset, spg[name])
                per_ver.append((name, d, e, n))
            done += 1
            if done % 25 == 0:
                print(f"  [{tool}] {done}/{len(gs)}", flush=True)
        prev_wall = bench.get(tool, {}).get("wall_s")
        bench[tool] = RB.score_method(tool, per_ref)
        # an all-cached rescore keeps the recorded run time
        bench[tool]["wall_s"] = prev_wall if (not ran and prev_wall is not None) else round(time.time() - t0, 1)
        if failed:
            bench[tool]["failed_genomes_scored_as_empty"] = sorted(failed)
        pergenome[tool] = pgf1
        add_verified(panel, tool, per_ver)
        print(f"  == {tool}: RefSeq micro {bench[tool]['micro_F1']} macro {bench[tool]['macro_F1']} "
              f"AP {bench[tool]['AP']} | verified start-acc {panel[tool]['start_acc_micro']} "
              f"(exact-rec {panel[tool]['exact_recall_micro']}) ({bench[tool]['wall_s']}s)", flush=True)
        json.dump(bench, open(os.path.join(RB.OUT, "bench100.json"), "w"), indent=2)
        json.dump(panel, open(os.path.join(RB.OUT, "sp_panel.json"), "w"), indent=2)
        json.dump(pergenome, open(pgpath, "w"), indent=2)
    print("saved -> bench100.json + sp_panel.json + per_genome.json")


if __name__ == "__main__":
    main()
