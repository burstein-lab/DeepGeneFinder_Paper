"""CAMI II run times with every CPU thread -> data/cami/maxthreads/.

    python code/cami/run_maxthreads.py run [--sets gsa,megahit] [--reps 3]
        [--groups fast,variants,gms2] [--gpu-warmup N] [--smoke N]

Re-times every caller that takes a thread count at os.cpu_count() threads with run_callers.main()'s protocol. Groups:
fast (DGF v0 / v3, Prodigal meta / single, FragGeneScan), variants (the speed variants, partial genes on), single
(MetaGeneMark-2, Glimmer3), gms2 (GeneMarkS-2, one rep), dgf (DGF v0 / v3 only). --gpu-warmup N: N untimed runs
before each timed DGF run. Writes data/cami/maxthreads/calls/<set>/ and .../variants/calls/<set>/ (timing in the npz
metadata); data/cami/calls is not touched. Run with the GPU and CPUs otherwise idle.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402,I001  (first: puts code/dgf_partial on sys.path)
import run_callers as RC  # noqa: E402
import run_variants as RV  # noqa: E402

N = os.cpu_count()
OUT = os.path.join(CC.D, "maxthreads")
KEEP = os.path.join(CC.WORK, "runs_maxthreads")
FAST = ["DGF v0", "DGF v3", "Prodigal meta", "Prodigal single", "FragGeneScan"]


def t_gms2_threads(fa, td, n):
    spec = RC.t_gms2(fa, td, n)
    spec["cmd"] = spec["cmd"] + ["--threads", str(n)]
    spec.update(threads=n, threads_note=f"gms2.pl --threads {n} (only biogem's motif search in each training iteration "
                                         "is multi-threaded; gmhmmp2 prediction is 1 thread)")
    return spec


def calls_dir(cset):
    return os.path.join(OUT, "calls", cset)


def setup(variants=None):
    """Every threaded tool at N threads; the speed variants (partial genes on) registered as run_variants.py does."""
    for t in FAST:
        key, build, _, takes = RC.TOOLS[t]
        assert takes, t
        RC.TOOLS[t] = (key, build, N, True)
    RC.TOOLS["GeneMarkS2"] = (RC.TOOLS["GeneMarkS2"][0], t_gms2_threads, N, True)
    RV.OUT = os.path.join(OUT, "variants")  # RV.calls_dir -> data/cami/maxthreads/variants/calls/<set>/
    info = {}
    for v in variants or RV.VARIANTS:
        for f in (RV.engine(v), RV.assets(v)):
            if not os.path.exists(f):
                raise SystemExit(f"missing {f}")
        RC.TOOLS[f"DGF {v} v3"] = (RV.key(v, "v3"), RC.t_dgf("v3", RV.engine(v), RV.assets(v)), N, True)
        info[RV.key(v, "v3")] = v
    save0 = RC.save

    def save(cset, k, nms, calls, meta):  # run_variants.cmd_run's metadata for the variant runs
        if k in info:
            v = info[k]
            meta = dict(meta, model=v, variant_mode="v3", engine=RV.engine(v), partial_assets=RV.assets(v),
                        driver="code/cami/run_maxthreads.py (run_callers.main, calls dir data/cami/maxthreads/variants/calls)")
        return save0(cset, k, nms, calls, meta)

    RC.save = save
    return [f"DGF {v} v3" for v in variants or RV.VARIANTS]


def run_tools(sets, tools, reps, smoke, cdir):
    CC.calls_dir = cdir
    for cset in sets:
        sys.argv = ["run_callers.py", cset, "--tools", ",".join(tools), "--reps", str(reps), "--keep-dir", KEEP]
        if smoke:
            sys.argv += ["--smoke", str(smoke)]
        RC.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--sets", default="gsa,megahit")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--groups", default="fast,variants,single,gms2",
                    help="comma list of fast, dgf, variants, single, gms2 (run in order)")
    ap.add_argument("--variants", default="lean_cl1_edge_fast_c048,lean_cl1_edge_fast_c016w24,lean_cl1_edge_fast_c004w16",
                    help="comma list of speed variants for the variants group")
    ap.add_argument("--gpu-warmup", type=int, default=0, help="untimed runs before each timed DGF run (GPU warm-up)")
    ap.add_argument("--smoke", type=int, help="test: the first N contigs only; nothing is saved")
    a = ap.parse_args()
    variants = setup(a.variants.split(","))
    if a.gpu_warmup:
        RC.WARMUP.update({t: a.gpu_warmup for t in ["DGF v0", "DGF v3"] + variants})
    sets = a.sets.split(",")
    print(f"maxthreads: {N} threads, sets {sets}, groups {a.groups}, DGF warm-up runs {a.gpu_warmup}", flush=True)
    for g in a.groups.split(","):
        if g == "fast":
            run_tools(sets, FAST, a.reps, a.smoke, calls_dir)
        elif g == "dgf":  # DGF v0 / v3 only
            run_tools(sets, ["DGF v0", "DGF v3"], a.reps, a.smoke, calls_dir)
        elif g == "variants":
            run_tools(sets, variants, a.reps, a.smoke, RV.calls_dir)
        elif g == "single":
            run_tools(sets, ["MetaGeneMark2"], a.reps, a.smoke, calls_dir)
            run_tools(sets, ["Glimmer3"], 1, a.smoke, calls_dir)
        elif g == "gms2":
            run_tools(sets, ["GeneMarkS2"], 1, a.smoke, calls_dir)
        else:
            raise SystemExit(f"unknown group {g!r}")


if __name__ == "__main__":
    main()
