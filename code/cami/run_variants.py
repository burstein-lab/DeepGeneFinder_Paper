"""CAMI II for every shipped DGF variant, partial genes off (v0) and on (v3) -> data/cami/variants/.

    python code/cami/run_variants.py run [--sets gsa,megahit] [--reps 3]
    python code/cami/run_variants.py score [--sets gsa,megahit] [--boot 1000] [--jobs 7] [--subset novel_genus]
    python code/cami/run_variants.py summary

run: run_callers.main() with one 'DGF <variant> <v0|v3>' tool per variant and mode (same flags and timing protocol).
Engines: $DGF_VARIANT_ENGINES, else outputs/rt_engines/$DGF_GPU_KEY, else the one GPU dir that holds all seven.
score: score_cami.main() over these calls (P0 / P1 / P2); the paper's speed-variant F1 use --subset novel_genus, their
timings come from run_maxthreads.py. summary: data/cami/variants/summary.md, with a check against data/cami/calls.
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402,I001  (first: puts code/dgf_partial on sys.path)
import callsio  # noqa: E402
import run_callers as RC  # noqa: E402
import score_cami as SC  # noqa: E402

VARIANTS = ["lean_cl1_edge"] + [f"lean_cl1_edge_fast_{s}" for s in
                                ("c048", "c032", "c016w24", "c008w24", "c008w12", "c004w16")]
ENGINE_ROOT = os.path.join(RC.repo.REPO, "outputs", "rt_engines")  # gene-finder deploy: <root>/<gpu key>/<stem>/
MODES = ("v0", "v3")
OUT = os.path.join(CC.D, "variants")
DISPLAY = {"v3": "DGF {} + v3 bundle", "v0": "DGF {} v0 (partial off)"}  # as score_cami.CURRENT


def key(v, m):
    return f"dgf_cpp_{v}_{m}"


def engines_dir():
    """The GPU's engine directory (see the module docstring)."""
    if os.environ.get("DGF_VARIANT_ENGINES"):
        return os.environ["DGF_VARIANT_ENGINES"]
    if os.environ.get("DGF_GPU_KEY"):
        return os.path.join(ENGINE_ROOT, os.environ["DGF_GPU_KEY"])
    hits = [d for d in sorted(glob.glob(os.path.join(ENGINE_ROOT, "*")))
            if all(os.path.exists(os.path.join(d, v, f"{v}.singlepass.json")) for v in VARIANTS)]
    if len(hits) != 1:
        raise SystemExit(f"{len(hits)} GPU directories under {ENGINE_ROOT} hold the engines of all seven variants "
                         "(gene-finder deploy --ckpt <model> for each); set DGF_VARIANT_ENGINES (that directory) or "
                         "DGF_GPU_KEY (its name)")
    return hits[0]


def engine(v):
    return os.path.join(engines_dir(), v, f"{v}.singlepass.json")


def assets(v):
    return RC.DGF_ASSETS if v == "lean_cl1_edge" else os.path.join(engines_dir(), v, f"{v}.partial")


def calls_dir(cset):
    return os.path.join(OUT, "calls", cset)


def redirect():
    """Point the shared calls dir / results dir at data/cami/variants/ (this process only)."""
    CC.calls_dir = calls_dir
    CC.RES = os.path.join(OUT, "results")


def cmd_run(a):
    redirect()
    names = []
    for v in VARIANTS:
        for m in MODES:
            for f in (engine(v),) + ((assets(v),) if m == "v3" else ()):
                if not os.path.exists(f):
                    raise SystemExit(f"missing {f}")
            t = f"DGF {v} {m}"
            RC.TOOLS[t] = (key(v, m), RC.t_dgf(m, engine(v), assets(v)), RC.OMP_CAP, True)
            names.append((t, v, m))
    info = {key(v, m): (v, m) for _, v, m in names}
    save0 = RC.save

    def save(cset, k, nms, calls, meta):
        v, m = info[k]
        meta = dict(meta, model=v, variant_mode=m, engine=engine(v), partial_assets=assets(v) if m == "v3" else None,
                    driver="code/cami/run_variants.py (run_callers.main, calls dir data/cami/variants/calls)",
                    timing_not_used_by_paper=True)
        return save0(cset, k, nms, calls, meta)

    RC.save = save
    for cset in a.sets.split(","):
        sys.argv = ["run_callers.py", cset, "--tools", ",".join(t for t, _, _ in names), "--reps", str(a.reps),
                    "--keep-dir", a.keep_dir]
        RC.main()


def rows(cset):
    out = []
    for v in VARIANTS:
        for m in ("v3", "v0"):
            if os.path.exists(os.path.join(calls_dir(cset), f"{key(v, m)}.npz")):
                out.append((DISPLAY[m].format(v), key(v, m)))
    return out


def cmd_score(a):
    redirect()
    SC.callers = rows
    for cset in a.sets.split(","):
        sys.argv = ["score_cami.py", cset, "--boot", str(a.boot), "--jobs", str(a.jobs), "--subset", a.subset]
        SC.main()


def iupac_end(seq, c):
    """Does call c = (lo, hi, strand, kind) have a terminal codon (start or stop) touching a non-ACGT base?"""
    return any(set(seq[p:p + 3].upper()) - set("ACGT") for p in (c[0], c[1] - 3))


def cmd_summary(a):
    L = ["# CAMI II: every shipped DGF variant (the Table 3 / Fig. 2 speed-variant F1 come from these calls, scored "
         "with --subset novel_genus; the paper's timings come from run_maxthreads.py)", "",
         "Producer: `code/cami/run_variants.py` (run_callers.py's DGF v0 / v3 tools and timing protocol, score_cami.py "
         "scoring). C++/TensorRT engine (`dgf_infer`, fp16), `--genetic-code 11 --no-gbm`; v3 adds `--partial-genes "
         "--partial-assets` (lean_cl1_edge: data/dgf_partial/lean_cl1_edge; presets: the engine's `.partial/`). "
         "F1 = exact-match F1 over all contig-length strata (`results/<set>.json`, stratum `all`). Wall = median "
         "process wall of 3 interleaved timed runs on the whole contig FASTA; Mbp/s = input bp / wall.", "",
         "| variant | mode | set | P0 F1 | P1 F1 | P2 F1 | wall s | Mbp/s |", "|---|---|---|---|---|---|---|---|"]
    J = {c: json.load(open(os.path.join(OUT, "results", f"{c}.json"))) for c in CC.SETS}
    gpu_s, dates = 0.0, set()
    for v in VARIANTS:
        for m in MODES:
            for c in CC.SETS:
                _, meta = callsio.load_calls(os.path.join(calls_dir(c), f"{key(v, m)}.npz"))
                f = J[c]["strata"]["all"]["callers"][DISPLAY[m].format(v)]["full"]
                gpu_s += sum(r["wall_s"] for r in meta["timing"]["runs"])
                dates.add(meta["date"])
                L.append(f"| {v} | {m} | {c} | " + " | ".join(f"{f[p]['F1']:.4f}" for p in ("P0", "P1", "P2"))
                         + f" | {meta['seconds']:.2f} | {meta['mbp_per_s']:.1f} |")
    L += ["", f"Timed GPU runs: {gpu_s:.0f} s of process wall in total (all reps); run date(s): {', '.join(sorted(dates))}.",
          "", "## Sanity check (lean_cl1_edge)", ""]
    for c in CC.SETS:
        R = json.load(open(os.path.join(CC.D, "results", f"{c}.json")))["strata"]["all"]["callers"]
        names = [f["name"] for f in CC.load_frags(c)]
        seqs = None
        for m in MODES:
            new = callsio.load_calls(os.path.join(calls_dir(c), f"{key('lean_cl1_edge', m)}.npz"))[0]
            old = callsio.load_calls(os.path.join(CC.D, "calls", c, f"dgf_cpp_lean_cl1_edge_{m}.npz"))[0]
            same = "identical (same calls, same order)" if new == old else "DIFFERENT"
            dif = [i for i, (x, y) in enumerate(zip(new, old)) if Counter(x) != Counter(y)]
            if dif:
                if seqs is None:
                    seqs = CC.read_fasta(CC.contigs_fa(c), keep={names[i] for i in dif})
                n_old = sum(len(set(old[i]) - set(new[i])) for i in dif)
                n_iu = sum(iupac_end(seqs[names[i]], x) for i in dif for x in set(old[i]) - set(new[i]))
                same += (f" in {len(dif)} contigs ({', '.join(names[i] for i in dif)}; {n_old} cached-only calls, "
                         f"{n_iu} of them with a terminal codon touching an IUPAC base (the engine never uses such a "
                         "codon as a start / stop); "
                         f"other order {'same' if all(new[i] == old[i] for i in range(len(new)) if i not in dif) else 'differs'})")
            f = J[c]["strata"]["all"]["callers"][DISPLAY[m].format("lean_cl1_edge")]["full"]
            p = R[DISPLAY[m].format("lean_cl1_edge")]["full"]
            L.append(f"- {c} {m}: calls vs data/cami/calls/{c}/dgf_cpp_lean_cl1_edge_{m}.npz: {same}. F1 P0/P1/P2 "
                     + "/".join(f"{f[q]['F1']:.4f}" for q in ("P0", "P1", "P2")) + "; data/cami/results/" + c
                     + ".json row (Python-path calls dgf_lean_cl1_edge_" + m + "): "
                     + "/".join(f"{p[q]['F1']:.4f}" for q in ("P0", "P1", "P2")))
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["run", "score", "summary"])
    ap.add_argument("--sets", default=",".join(CC.SETS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--keep-dir", default=os.path.join(RC.repo.REPO, "work", "cami_variants", "runs"),
                    help="native outputs + logs (last rep); outside this repository")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--subset", default="all", choices=["all", "novel_genus"],
                    help="score: score_cami.py's contig subset (results/<set>[_<subset>].json)")
    a = ap.parse_args()
    t0 = time.time()
    {"run": cmd_run, "score": cmd_score, "summary": cmd_summary}[a.stage](a)
    print(f"{a.stage}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
