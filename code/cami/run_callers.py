"""Every caller on one CAMI contig set, timed, partial kinds kept -> data/cami/calls/<set>/<key>.npz.

    DGF_MGM2=.../MetaGeneMark2_linux/run_mgm2.pl DGF_GMS2=.../gms2_linux_64/gms2.pl DGF_GENELM_DIR=.../GeneLM/run-as-script \
    python code/cami/run_callers.py <gsa|megahit> [--tools "Prodigal meta,MetaGeneMark2,..."] [--reps 3] [--single-thread]

Each tool runs alone as one process, its own CLI on the whole contig FASTA, its native output parsed back into calls
(kinds from partial=XY or the terminal codons). Timing (timing.py): idle machine, warm page cache, --reps interleaved,
median wall, identical calls required; threads are each tool's own setting, capped at 12. Balrog runs via
balrog_shards.py (crashed contigs get no calls); off-edge calls are clamped with that end open; GeneLM gets IUPAC
bases as A. A rerun with the same calls per contig keeps the cached call order, else it goes to <key>.rerun.npz.
The DGF table rows come from code/dgf_partial/run_dgf.py; the DGF tools here give its runtime.
"""
import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import balrog_shards  # noqa: E402
import cami_common as CC  # noqa: E402
import callsio  # noqa: E402
import repo  # noqa: E402  (code/dgf_partial, path set by cami_common)
import timing  # noqa: E402

sys.path.insert(0, os.path.join(HERE, ".."))
import paths  # noqa: E402

EXT = paths.EXTERNAL  # third-party tools (DGF_EXTERNAL); per-tool env overrides below
MGM2 = os.environ.get("DGF_MGM2", f"{EXT}/MetaGeneMark2_linux/run_mgm2.pl")
GMS2 = os.environ.get("DGF_GMS2", f"{EXT}/gms2_linux_64/gms2.pl")
GENELM_DIR = os.environ.get("DGF_GENELM_DIR", f"{EXT}/GeneLM/run-as-script")
CONDA = os.path.join(paths.CONDA, "envs")
FGS = f"{CONDA}/dgfbase/bin/run_FragGeneScan.pl"
BALROG_ENV = f"{CONDA}/balrog2/bin"
PYRODIGAL = os.path.join(os.path.dirname(sys.executable), "pyrodigal")
DGF_INFER = os.environ.get("DGF_INFER", os.path.join(repo.REPO, "gene_finder_cpp", "build", "dgf_infer"))
DGF_ASSETS = os.path.join(CC.PAPER_ROOT, "data", "dgf_partial", "lean_cl1_edge")
OMP_CAP = 12

STARTS, STOPS = {"ATG", "GTG", "TTG"}, {"TAA", "TAG", "TGA"}
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")
KIND_FROM_PARTIAL = {(1, "00"): "c", (-1, "00"): "c", (1, "10"): "p5", (1, "01"): "p3", (-1, "01"): "p5",
                     (-1, "10"): "p3", (1, "11"): "p53", (-1, "11"): "p53"}  # Prodigal's partial=XY (left, right)


def dgf_engine():
    e = os.environ.get("DGF_ENGINE")
    if e:
        return e
    hits = sorted(glob.glob(os.path.join(repo.REPO, "outputs", "rt_engines", "*", "lean_cl1_edge",
                                         "lean_cl1_edge.singlepass.json")))
    if not hits:
        raise SystemExit("no lean_cl1_edge engine under outputs/rt_engines (gene-finder deploy; or set DGF_ENGINE)")
    return hits[0]


def omp_env(n):
    return dict(os.environ, OMP_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n))


# ------------------------------------------------------------------------------------------------ tool commands
# each -> dict(cmd, out, parse, threads, threads_note[, cwd, env, clip, starts, report, input_note])
def t_prodigal(fa, td, n):
    return dict(cmd=[PYRODIGAL, "-p", "meta", "-j", str(n), "-i", fa, "-o", f"{td}/prodigal.gff"],
                out=f"{td}/prodigal.gff", parse="gff_partial", threads=n, threads_note=f"pyrodigal -j {n}")


def t_prodigal_single(fa, td, n):
    """Prodigal single mode: one model trained on all contigs of the set, joined by TTAATTAATTAA linkers."""
    return dict(cmd=[PYRODIGAL, "-p", "single", "-j", str(n), "-i", fa, "-o", f"{td}/prodigal.gff"],
                out=f"{td}/prodigal.gff", parse="gff_partial", threads=n,
                threads_note=f"pyrodigal -p single -j {n} (training single-threaded)")


def t_mgm2(fa, td, n):
    return dict(cmd=[MGM2, "--seq", fa, "--out", f"{td}/mgm2.gff", "--format", "gff3"], cwd=td,
                out=f"{td}/mgm2.gff", parse="gff_codon", threads=1, threads_note="single-threaded")


def t_fgs(fa, td, n):
    return dict(cmd=[FGS, f"-genome={fa}", f"-out={td}/fgs", "-complete=1", "-train=complete", f"-thread={n}"],
                out=f"{td}/fgs.gff", parse="gff_codon", threads=n, threads_note=f"-thread={n}")


GMS2_THREADS = 10  # gms2.pl's own default (--threads)


def t_gms2(fa, td, n):
    return dict(cmd=[GMS2, "--seq", fa, "--genome-type", "bacteria", "--gcode", "11", "--output", f"{td}/gms2.gff",
                     "--format", "gff"], cwd=td, out=f"{td}/gms2.gff", parse="gff_codon", threads=GMS2_THREADS,
                threads_note="gms2.pl default --threads 10 (only biogem's motif search in each training iteration is "
                             "multi-threaded; gmhmmp2 prediction is 1 thread)")


G3_DRIVER = os.path.join(CC.PAPER_ROOT, "code", "producers", "glimmer3_iterated.py")


def t_glimmer3(fa, td, n):
    """Glimmer3 3.02 iterated protocol (glimmer3_iterated.py), one model on all contigs; off-end calls clamped."""
    return dict(cmd=[sys.executable, G3_DRIVER, "--in", fa, "--out", f"{td}/glimmer3.gff", "--contigs",
                     "--workdir", f"{td}/g3work", "--report", f"{td}/glimmer3_report.json"],
                out=f"{td}/glimmer3.gff", parse="gff_codon", clip=True, threads=1,
                threads_note="single-threaded (long-orfs, build-icm, ELPH and glimmer3 are serial)")


BALROG_SHARDS = 1  # concurrent Balrog processes collide in its hard-coded /tmp paths


def t_balrog(fa, td, n):
    """Balrog through code/cami/balrog_shards.py (50-contig chunks, crash-resume, one process at a time)."""
    tmp = os.path.join(CC.WORK, "balrog_tmp")
    os.makedirs(tmp, exist_ok=True)
    k = BALROG_SHARDS if n > 1 else 1
    per = max(1, n // k)
    return dict(cmd=[sys.executable, os.path.join(HERE, "balrog_shards.py"), "--in", fa, "--out", f"{td}/balrog.gff",
                     "--shards", str(k), "--threads", str(per), "--temp", tmp, "--report", f"{td}/balrog_report.json"],
                out=f"{td}/balrog.gff", parse="gff_codon", clip=True, threads=k * per, report=f"{td}/balrog_report.json",
                threads_note=f"OMP_NUM_THREADS={per}, one Balrog process at a time over 50-contig chunks (balrog_shards.py; "
                             "balrog2 env, CPU-only torch)")


def genelm_input(fa, td):
    """Copy of the FASTA with each non-ACGTUN base replaced by 'A' (GeneLM rejects them) -> (path, n_subs)."""
    import re
    bad = re.compile(r"[^ACGTUNacgtun\n]")
    txt = open(fa).read()
    n = 0
    out = []
    for ln in txt.splitlines(keepends=True):
        if ln.startswith(">"):
            out.append(ln)
        else:
            ln2, k = bad.subn("A", ln)
            n += k
            out.append(ln2)
    if n == 0:
        return fa, 0
    p = os.path.join(td, "genelm_input.fa")
    open(p, "w").write("".join(out))
    return p, n


def t_genelm(fa, td, n):
    fa, nsub = genelm_input(fa, td)
    return dict(cmd=[f"{GENELM_DIR}/.genelm_env/bin/python", "run_single.py", "--in_fasta", fa, "--format", "GFF",
                     "--device", "cuda:0", "--out_dir", td, "--filename", "genelm"], cwd=GENELM_DIR,
                env=omp_env(n), out=f"{td}/genelm.gff", parse="gff_codon", starts=STARTS | {"CTG"}, threads=n,
                threads_note=f"GPU (cuda:0) + OMP_NUM_THREADS={n}", input_note=f"{nsub} IUPAC bases -> A (GeneLM rejects them)")


def t_dgf(variant, engine=None, assets=None):
    """engine / assets: default dgf_engine() / DGF_ASSETS (lean_cl1_edge); code/cami/run_variants.py passes others."""
    def f(fa, td, n):
        cmd = [DGF_INFER, "-f", "gff3", "--genetic-code", "11", "--no-gbm"]  # one pipeline (the CLI default)
        if variant == "v3":
            cmd += ["--partial-genes", "--partial-assets", assets or DGF_ASSETS]
        cmd += [fa, engine or dgf_engine(), f"{td}/dgf.gff3"]
        sys.path.insert(0, os.path.dirname(HERE))  # code/
        import paths
        return dict(cmd=cmd, out=f"{td}/dgf.gff3", env=paths.ld_env(omp_env(n)), parse="gff_partial", threads=n,
                    threads_note=f"GPU (TensorRT fp16) + OMP_NUM_THREADS={n}, one pipeline (dgf_infer default)")
    return f


# name: (key, builder, default threads, takes a thread count)
TOOLS = {
    "Prodigal meta": ("prodigal_meta", t_prodigal, 5, True),
    "Prodigal single": ("prodigal_single", t_prodigal_single, 5, True),
    "MetaGeneMark2": ("metagenemark2", t_mgm2, 1, False),
    "FragGeneScan": ("fraggenescan", t_fgs, 4, True),
    "GeneMarkS2": ("genemarks2", t_gms2, GMS2_THREADS, False),
    "Balrog": ("balrog", t_balrog, OMP_CAP, True),
    "GeneLM": ("genelm", t_genelm, OMP_CAP, True),
    "Glimmer3": ("glimmer3", t_glimmer3, 1, False),
    "DGF v0": ("dgf_cpp_lean_cl1_edge_v0", t_dgf("v0"), OMP_CAP, True),
    "DGF v3": ("dgf_cpp_lean_cl1_edge_v3", t_dgf("v3"), OMP_CAP, True),
}
DEFAULT_TOOLS = ["DGF v0", "DGF v3", "Prodigal meta", "MetaGeneMark2", "FragGeneScan"]
WARMUP = {}  # tool name -> untimed runs before each timed run (set by run_maxthreads.py --gpu-warmup)


# ------------------------------------------------------------------------------------------------ parsing
def rc(s):
    return s.translate(_COMP)[::-1]


def codon_kind(seq, a, b, st, starts=STARTS, open5=False, open3=False):
    """Partial kind from the terminal codons; open5 / open3 force that end open (a clamped end)."""
    q = seq[a:b].upper()
    if st == -1:
        q = rc(q)
    return {(False, False): "c", (True, False): "p5", (False, True): "p3", (True, True): "p53"}[
        (open5 or q[:3] not in starts, open3 or q[-3:] not in STOPS)]


def parse_gff(path, how, seqs, starts=STARTS, clip=False, stats=None):
    """GFF -> {contig: [(lo, hi, strand, kind)]}, CDS/gene features de-duplicated in file order.

    how: 'gff_partial' = kinds from partial=XY, 'gff_codon' = from the terminal codons (`starts`). clip: clamp
    coordinates to the contig (count in stats['clipped']); a clamped end is open."""
    out, seen = {}, set()
    for line in open(path):
        if line[0] == "#" or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) < 9 or p[2] not in ("CDS", "gene"):
            continue
        a, b = sorted((int(p[3]), int(p[4])))
        st = -1 if p[6] == "-" else 1
        cut_lo = cut_hi = False
        if clip and p[0] in seqs and (a < 1 or b > len(seqs[p[0]])):
            cut_lo, cut_hi = a < 1, b > len(seqs[p[0]])
            a, b = max(a, 1), min(b, len(seqs[p[0]]))
            if stats is not None:
                stats["clipped"] = stats.get("clipped", 0) + 1
        c = (p[0], a - 1, b, st)
        if c in seen:
            continue
        seen.add(c)
        if p[0] not in seqs:
            raise RuntimeError(f"{path}: unknown contig {p[0]!r}")
        if how == "gff_partial":
            attrs = dict(kv.split("=", 1) for kv in p[8].split(";") if "=" in kv)
            k = KIND_FROM_PARTIAL[(st, attrs.get("partial", "00"))]
        else:
            k = codon_kind(seqs[p[0]], a - 1, b, st, starts, open5=cut_lo if st == 1 else cut_hi,
                           open3=cut_hi if st == 1 else cut_lo)
        out.setdefault(p[0], []).append((a - 1, b, st, k))
    return out


# ------------------------------------------------------------------------------------------------ driver
def save(cset, key, names, calls, meta):
    """Save, keeping the cached call order when the rerun's calls are the same per contig."""
    p = os.path.join(CC.calls_dir(cset), f"{key}.npz")
    status = "new"
    if os.path.exists(p):
        old, om = callsio.load_calls(p)
        if old == calls:
            status = "identical to the cached calls (same order)"
        elif all(Counter(o) == Counter(c) for o, c in zip(old, calls)):
            status, calls = "same calls per contig as the cached file; cached order kept", old
        else:
            nd = sum(Counter(o) != Counter(c) for o, c in zip(old, calls))
            only_old = sum(sum((Counter(o) - Counter(c)).values()) for o, c in zip(old, calls))
            only_new = sum(sum((Counter(c) - Counter(o)).values()) for o, c in zip(old, calls))
            status = f"DIFFERS from the cached calls: {nd} contigs, {only_old} only cached / {only_new} only rerun"
            p = p[:-4] + ".rerun.npz"
        keep = {k: v for k, v in om.items() if k in ("source", "producer_original", "date_original")}
        if "producer" in om and "producer_original" not in keep:
            keep["producer_original"] = om["producer"]
        meta = dict(keep, **meta)
    meta["calls_vs_cache"] = status
    callsio.save_calls(p, calls, meta)
    return p, status


def reparse(cset, tool, keep_dir):
    """Rebuild calls/<set>/<key>.npz from a finished run's saved output with the current parser (timing kept)."""
    key, build, n0, _ = TOOLS[tool]
    p = os.path.join(CC.calls_dir(cset), f"{key}.npz")
    old, meta = callsio.load_calls(p)
    wd = os.path.join(keep_dir, cset, key)
    fa = os.path.abspath(CC.contigs_fa(cset))
    names = [f["name"] for f in CC.load_frags(cset)]
    seqs = CC.read_fasta(fa)
    spec = build(fa, wd, n0)
    st = {}
    got = parse_gff(spec["out"], spec["parse"], seqs, spec.get("starts", STARTS), spec.get("clip", False), st)
    new = [got.get(nm, []) for nm in names]
    if any(Counter(c[:3] for c in o) != Counter(c[:3] for c in n) for o, n in zip(old, new)):
        raise SystemExit(f"{spec['out']} does not hold the calls of {p} (different coordinates): not reparsed")
    kind = {(i, c[:3]): c[3] for i, cl in enumerate(new) for c in cl}
    calls = [[c[:3] + (kind[(i, c[:3])],) for c in cl] for i, cl in enumerate(old)]  # the npz's order
    changed = Counter((o[3], c[3]) for ol, cl in zip(old, calls) for o, c in zip(ol, cl) if o[3] != c[3])
    meta.setdefault("reparsed", []).append(dict(
        date=time.strftime("%Y-%m-%dT%H:%M:%S"), source=os.path.relpath(spec["out"], CC.PAPER_ROOT),
        producer="code/cami/run_callers.py --reparse", parse=dict(st, kinds_from=spec["parse"]),
        kinds_changed={f"{a}->{b}": n for (a, b), n in sorted(changed.items())}))
    if meta.get("timing", {}).get("runs"):
        meta["timing"]["runs"][-1]["parse"] = dict(st, kinds_from=spec["parse"],
                                                    starts=sorted(spec.get("starts", STARTS)))
    callsio.save_calls(p, calls, meta)
    print(f"{tool} {cset}: {sum(map(len, calls))} calls, clipped {st.get('clipped', 0)}, kinds changed "
          f"{dict(changed) or 'none'} -> {os.path.relpath(p, CC.PAPER_ROOT)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("set", choices=list(CC.SETS))
    ap.add_argument("--tools", default=",".join(DEFAULT_TOOLS), help=f"comma list of {list(TOOLS)}")
    ap.add_argument("--reps", type=int, default=1, help="timed repeats (interleaved across --tools); median wall")
    ap.add_argument("--single-thread", action="store_true", help="also one 1-thread run of the threaded tools")
    ap.add_argument("--keep-dir", default=os.path.join(CC.WORK, "runs"), help="native outputs + logs (last rep)")
    ap.add_argument("--smoke", type=int, help="test: the first N contigs only; nothing is saved to the calls dir")
    ap.add_argument("--sample", type=float, help="test: a random fraction of the contigs (seed 0); nothing is saved")
    ap.add_argument("--reparse", action="store_true",
                    help="do not run: rebuild calls/<set>/<key>.npz of --tools from the finished run's saved output "
                         "in --keep-dir with the current parser (timing metadata kept)")
    a = ap.parse_args()
    tools = a.tools.split(",")
    for t in tools:
        if t not in TOOLS:
            raise SystemExit(f"unknown tool {t!r}; one of {list(TOOLS)}")
    if a.reparse:
        for t in tools:
            reparse(a.set, t, a.keep_dir)
        return
    fa = os.path.abspath(CC.contigs_fa(a.set))
    frs = CC.load_frags(a.set)
    names = [f["name"] for f in frs]
    seqs = CC.read_fasta(fa)
    if set(seqs) != set(names):
        raise SystemExit(f"{fa} does not hold exactly the {len(names)} scored contigs")
    if a.smoke or a.sample:
        import random
        names = names[:a.smoke] if a.smoke else sorted(random.Random(0).sample(names, round(a.sample * len(names))))
        seqs = {n: seqs[n] for n in names}
        tag = f"smoke{a.smoke}" if a.smoke else f"sample{a.sample:g}"
        a.smoke = a.smoke or len(names)
        a.keep_dir = os.path.join(a.keep_dir, tag)
        os.makedirs(a.keep_dir, exist_ok=True)
        fa = os.path.join(a.keep_dir, f"{a.set}.fa")
        print(f"{tag}: {len(names)} contigs, {sum(map(len, seqs.values())) / 1e6:.2f} Mbp", flush=True)
        with open(fa, "w") as f:
            for n in names:
                f.write(f">{n}\n{seqs[n]}\n")
    bp = sum(map(len, seqs.values()))
    print(f"{a.set}: {len(seqs)} contigs, {bp / 1e6:.1f} Mbp", flush=True)
    os.makedirs(CC.calls_dir(a.set), exist_ok=True)
    mach = timing.machine()
    print("machine", json.dumps(mach), flush=True)
    plan = [(t, TOOLS[t][2], r) for r in range(a.reps) for t in tools]
    if a.single_thread:
        plan += [(t, 1, 0) for t in tools if TOOLS[t][3] and TOOLS[t][2] != 1]
    runs, calls_of = {}, {}
    for t, n, r in plan:
        key, build, _, _ = TOOLS[t]
        wd = os.path.join(a.keep_dir, a.set, f"{key}{'' if n == TOOLS[t][2] else f'_t{n}'}")
        if balrog_shards.resumable(os.path.join(wd, "balrog.gff")):  # an unfinished journaled Balrog run: resume it
            print(f"    {wd}: unfinished Balrog run journalled there -> resumed, not deleted", flush=True)
        else:
            shutil.rmtree(wd, ignore_errors=True)
        os.makedirs(wd, exist_ok=True)
        spec = build(fa, wd, n)
        idle = timing.wait_idle([fa])
        warm = []
        for _ in range(WARMUP.get(t, 0)):  # untimed warm-up runs
            t0 = time.perf_counter()
            subprocess.run(spec["cmd"], cwd=spec.get("cwd"), env=spec.get("env"), stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=True)
            warm.append(round(time.perf_counter() - t0, 3))
        for _ in range(50):  # wait for the last warm-up's CUDA process to exit (else seen as foreign GPU load)
            if not (warm and timing.gpu_apps()):
                break
            time.sleep(0.1)
        print(f"[{time.strftime('%H:%M:%S')}] {t} threads={n} rep={r + 1}: {shlex.join(spec['cmd'])}", flush=True)
        m = timing.timed(spec["cmd"], cwd=spec.get("cwd"), env=spec.get("env"), stdin_yes=spec.get("stdin_yes", False),
                         log=os.path.join(wd, "run.log"))
        m.update(idle_before=idle, rep=r + 1, date=time.strftime("%Y-%m-%dT%H:%M:%S"))
        if warm:
            m["warmup"] = dict(runs=len(warm), walls_s=warm, note="untimed runs of the same command right after the idle "
                                                                  "check and before this timed run (GPU warm-up)")
        pstats = {}
        got = parse_gff(spec["out"], spec["parse"], seqs, spec.get("starts", STARTS), spec.get("clip", False), pstats)
        if spec.get("report"):
            rp = json.load(open(spec["report"]))
            m["driver_report"] = {k: v for k, v in rp.items() if k != "segments"}
            m["driver_report"]["n_segments"] = len(rp["segments"])
            if rp.get("previous_invocations_wall_s"):  # a resumed driver: the wall is the sum over its invocations
                m["resumed"] = dict(invocations=rp["invocations"], previous_wall_s=rp["previous_invocations_wall_s"],
                                    last_invocation_wall_s=m["wall_s"], contigs_done_before=rp["resumed_contigs_done"],
                                    note="wall_s = sum over the driver invocations (each up to its last finished "
                                         "segment); user_s / sys_s / RSS / CPU are of the last invocation only")
                m["wall_s"] = round(m["wall_s"] + rp["previous_invocations_wall_s"], 3)
        if spec.get("input_note"):
            m["input_note"] = spec["input_note"]
        m["parse"] = dict(pstats, kinds_from=spec["parse"], starts=sorted(spec.get("starts", STARTS)))
        cl = [got.get(nm, []) for nm in names]
        ref = calls_of.setdefault(t, cl)
        m["calls_identical_to_first_run"] = cl == ref
        m["n_calls"] = sum(map(len, cl))
        runs.setdefault((t, n), dict(spec=spec, runs=[]))["runs"].append(m)
        print(f"    wall {m['wall_s']:.1f}s  cpu {m['cpu_percent']:.0f}%  rss {m['max_rss_mb']:.0f} MB (tree "
              f"{m['tree_rss_peak_mb']:.0f})  gpu {m['gpu_used']}  calls {m['n_calls']}  same={cl == ref}", flush=True)
        if cl != ref:
            print(f"    WARNING: {t} gave different calls than its first run", flush=True)
    for t in tools:
        key, _, n0, _ = TOOLS[t]
        main_r = runs[(t, n0)]
        summ = timing.summarize(main_r["runs"])
        spec = main_r["spec"]
        meta = dict(caller=t, key=key, set=a.set, producer="code/cami/run_callers.py", date=time.strftime("%Y-%m-%d"),
                    input=dict(fasta=os.path.relpath(fa, CC.PAPER_ROOT), contigs=len(seqs), bp=bp),
                    seconds=summ["seconds"], threads=spec["threads"], threads_note=spec["threads_note"],
                    rss_mb=summ["rss_mb"], tree_rss_peak_mb=summ["tree_rss_peak_mb"], gpu=summ["gpu"],
                    cmd=shlex.join(spec["cmd"]), mbp_per_s=round(bp / 1e6 / summ["seconds"], 3),
                    timing=dict(summ, runs=main_r["runs"], machine=mach),
                    all_reps_identical=all(x["calls_identical_to_first_run"] for x in main_r["runs"]))
        if (t, 1) in runs and n0 != 1:
            s1 = timing.summarize(runs[(t, 1)]["runs"])
            meta["single_thread"] = dict(s1, cmd=shlex.join(runs[(t, 1)]["spec"]["cmd"]),
                                         calls_identical=all(x["calls_identical_to_first_run"]
                                                             for x in runs[(t, 1)]["runs"]),
                                         mbp_per_s=round(bp / 1e6 / s1["seconds"], 3))
        if a.smoke:
            print(f"{t}: smoke {summ['seconds']:.1f}s, {sum(map(len, calls_of[t]))} calls, kinds "
                  f"{dict(Counter(c[3] for cl in calls_of[t] for c in cl))}", flush=True)
            continue
        p, status = save(a.set, key, names, calls_of[t], meta)
        rel = os.path.relpath(p, CC.PAPER_ROOT)
        print(f"{t}: {summ['seconds']:.1f}s median of {summ['n_reps']} -> {rel}; {status}", flush=True)


if __name__ == "__main__":
    main()
