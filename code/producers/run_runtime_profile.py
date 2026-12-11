#!/usr/bin/env python
"""Runtime profile of the production C++/TensorRT engine: where the wall time of one `dgf_infer` process goes.

Inputs: a 2.97 Mbp genome (data/external/runtime_rep) and the CAMI II MEGAHIT assembly (data/cami/contigs/megahit.fa),
each with partial genes off and on; model role `cl1` of DGF_MODEL_SET, shipped sidecar, `--pipelines 1`, GFF3 output.

    python code/producers/run_runtime_profile.py --measure   # GPU, idle machine: -> data/species_out/runtime_profile_raw.json
    python code/producers/run_runtime_profile.py              # no GPU, deterministic: raw -> runtime_profile.json

--measure: one untimed run, then REPS interleaved reps per configuration, each on a released GPU, plus one nsys run
for the GPU-kernel split of scoring (--nsys off skips it).

How the wall time is split (every segment is on the main thread's critical path, so they sum to the process wall):
  * spawn -> reaped is the process wall (CLOCK_MONOTONIC; the startup trace uses the same clock).
  * start-up from the DGF_STARTUP_TRACE marks: spawn -> `main` (exec + dynamic libraries), `main` ->
    `ctx_warm_joined` (CUDA init + context, on a helper thread while the sidecar is read), `ctx_warm_joined` ->
    `pipeline_ctor_end` (TensorRT engine deserialisation, buffers, re-ranker), -> `run_start` (warm-up inference).
  * the run (`run_start` -> `run_end`) from the arrival time of each DGF_STAGE_PROFILE line on stderr (unbuffered;
    a stage prints when it ends): a segment is the time from the previous stage group's last line to this group's
    last line. The scoring segment (encoder + start tower, incl. prep/gaps) is one wall segment; the DGF
    pooling/projection kernels' share of GPU kernel time (nsys run) is reported beside it, not as a wall segment. The exposed wait on the stream
    worker (`scores_to_predictions`) is split by the worker's own component times (re-rank, partial genes, the rest =
    per-stop argmax + WIS + length thresholds). After it: post-processing finish (`[pp] post_processing_ms`: the
    partial-gene finish with partial genes on, the post-processing tail otherwise) and output writing (the rest).
  * `run_end` -> reaped = teardown (flush + `_Exit` + reaping; the engine releases the GPU driver after the reap,
    so a back-to-back next process overlaps it).
Work that overlaps the critical path (FASTA prefetch during start-up, the stream workers) is reported separately
under "overlapped" and is not part of the bar.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time

_HD = os.path.dirname(os.path.abspath(__file__))
PAPER_ROOT = os.path.abspath(os.path.join(_HD, "..", ".."))
sys.path.insert(0, os.path.dirname(_HD))  # code/ (dgf_models)
import dgf_models  # noqa: E402
import paths  # noqa: E402

REPO = dgf_models.REPO
OUT = os.environ.get("DGF_OUTDIR", os.path.join(PAPER_ROOT, "data", "species_out"))
RAW = os.path.join(OUT, "runtime_profile_raw.json")
RES = os.path.join(OUT, "runtime_profile.json")
DGF_INFER = os.environ.get("DGF_INFER", os.path.join(REPO, "gene_finder_cpp/build/dgf_infer"))
REP_DIR = os.path.join(PAPER_ROOT, "data", "external", "runtime_rep")
MEGAHIT = os.path.join(PAPER_ROOT, "data", "cami", "contigs", "megahit.fa")
REPS = 5

# Paper labels, in bar order (keys as produced by `split_rep`).
STAGES = [
    # key,               paper label,                              group (bar color family)
    ("startup_process", "Start-up: process + libraries", "startup"),
    ("startup_cuda", "Start-up: CUDA context", "startup"),
    ("startup_engines", "Start-up: TensorRT engines", "startup"),
    ("startup_warmup", "Start-up: warm-up", "startup"),
    ("fasta", "FASTA read + clean", "input"),
    ("classify", "Genetic-code classify", "input"),
    ("orf", "ORF finder", "input"),
    ("scoring", "Scoring (upstream and start encoders, incl. input preparation)", "network"),
    ("partial", "Partial genes", "post"),
    ("wis", "Post-processing (re-ranker, interval scheduling, threshold)", "post"),
    ("output", "Output writing", "output"),
    ("teardown", "Teardown", "output"),
]
LABEL = {k: lab for k, lab, _ in STAGES}
# The engine's stage names behind each paper label (written to the JSON).
CODE_STAGES = {
    "startup_process": "spawn -> [trace] main",
    "startup_cuda": "[trace] main -> ctx_warm_joined (cuInit, context; sidecar / re-ranker / partial bundle read meanwhile)",
    "startup_engines": "[trace] ctx_warm_joined -> pipeline_ctor_end (sp_runtime_created, sp_enc_deserialized, "
                       "sp_fus_deserialized, sp_engines_loaded, pipe_buffers, reranker_load)",
    "startup_warmup": "[trace] pipeline_ctor_end -> run_start (warmup_seq_built ... warmup_end: one encoder tile + 4 kb)",
    "fasta": "[stage] clean_sequences (exposed wait for the FASTA read + clean prefetched during start-up)",
    "classify": "[stage] classify (codon-table classifier, GPU) plus, when the engine classifies during start-up "
                "('classified in setup'), [trace] prefetch_joined -> preclassify_end, taken out of the warm-up",
    "orf": "[stage+] seq2bit_encode, orf_find_upload_d2h, [stage] n_filter, [stage+] canonical_sort (canon.*), "
           "sp_grouping",
    "scoring": "[stage+] sp_prep_wait + sp_score (score_single_pass_total): TensorRT encoder and start-tower/fusion "
               "engines, the DGF pooling/projection kernels, input prep, launches, GPU gaps",
    "partial": "share of the exposed scores_to_predictions wait: [partial] total_ms / worker wall; plus [pp] "
               "post_processing_ms (the partial-gene finish) with partial genes on",
    "wis": "rest of the exposed scores_to_predictions wait (per-stop argmax, WIS, length thresholds) plus its "
           "re-rank share (streamed post-processing: >= 512 contigs or 12 Mbp); plus [pp] post_processing_ms with "
           "partial genes off (unstreamed: re-rank, WIS, thresholds in one step, not split by the engine)",
    "output": "scores_to_predictions -> [trace] run_end minus post_processing_ms (GFF3 writer)",
    "teardown": "[trace] run_end -> reaped (flush, _Exit; driver release deferred)",
}
INPUTS = [("genome", "whole genome"), ("megahit", "metagenome (CAMI II MEGAHIT)")]
CONFIGS = [(i, p) for i, _ in INPUTS for p in (False, True)]

ORF_LINES = ("seq2bit_encode", "orf_find_upload_d2h", "n_filter", "canon.", "canonical_sort", "sp_grouping")
POOL_KERNEL = re.compile(r"pool_amortized|project_rows")


def rep_genome():
    cand = glob.glob(f"{REP_DIR}/*.fasta")
    return min(cand, key=lambda f: abs(os.path.getsize(f) - 3_000_000))


def fasta_path(inp):
    return rep_genome() if inp == "genome" else MEGAHIT


def fasta_stats(path):
    bp = n = 0
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                n += 1
            else:
                bp += len(line.strip())
    return dict(bp=bp, contigs=n)


def sidecar():
    from dgf_engines import sidecar as sc  # noqa: E402  (imports gene_finder for the GPU key)

    return sc("cl1")


def gpu_state():
    q = "name,power.draw,power.limit,enforced.power.limit,clocks.max.sm,clocks.sm,temperature.gpu,driver_version"
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True)
    d = dict(zip(q.split(","), [v.strip() for v in r.stdout.strip().split(",")]))
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    # "[Not Found]" is the previous dgf_infer's deferred driver teardown; anything else is another GPU user
    names = [a.split(",", 1)[-1].strip() for a in apps if a.strip()]
    d["compute_apps"] = sum(1 for n in names if n != "[Not Found]")
    d["compute_apps_dgf_teardown"] = len(names) - d["compute_apps"]
    try:
        d["platform_profile"] = open("/sys/firmware/acpi/platform_profile").read().strip()
    except OSError:
        d["platform_profile"] = None
    return d


def cmd_for(inp, partial, side, out):
    return [DGF_INFER, "-q", "--pipelines", "1", *(["--partial-genes"] if partial else []), fasta_path(inp), side, out]


def env_for(extra=None):
    env = paths.ld_env()
    for k in ("DGF_CLEAN_EXIT", "DGF_SP_PROFILE"):
        env.pop(k, None)
    env.update(extra or {})
    return env


def run_timed(cmd):
    """One process: stderr lines with their arrival time, spawn/reap on CLOCK_MONOTONIC (ms), peak RSS."""
    env = env_for({"DGF_STAGE_PROFILE": "1", "DGF_STARTUP_TRACE": "1"})
    lines = []
    t0 = time.monotonic() * 1e3
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)

    def reader():
        for raw in iter(p.stderr.readline, b""):
            lines.append((time.monotonic() * 1e3 - t0, raw.decode(errors="replace").rstrip("\n")))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    _, status, ru = os.wait4(p.pid, 0)
    t1 = time.monotonic() * 1e3
    p.returncode = os.waitstatus_to_exitcode(status)
    th.join(timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f"dgf_infer failed ({p.returncode}): {' '.join(cmd)}\n" +
                           "\n".join(l for _, l in lines[-30:]))
    from dgf_cpp import check_stderr  # noqa: E402  (a re-ranker that failed to load must fail the rep)

    check_stderr("\n".join(l for _, l in lines), cmd)
    tags = ("[trace]", "[stage", "[run]", "[pp]", "[partial]")
    keep = [(round(t, 3), l) for t, l in lines if l.startswith(tags)]
    return dict(spawn_ms=round(t0, 3), wall_ms=round(t1 - t0, 3), maxrss_mb=round(ru.ru_maxrss / 1024.0, 1),
                lines=keep)


def wait_gpu_released(timeout_s=15.0):
    """Wait until no compute app is listed (incl. a deferred driver teardown); return the wait in ms, or None."""
    t = time.monotonic()
    while time.monotonic() - t < timeout_s:
        if not subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                              text=True).stdout.strip():
            return round((time.monotonic() - t) * 1e3, 1)
        time.sleep(0.05)
    return None


def nsys_kernels(cmd, tmpdir, tag):
    """GPU kernel time per name (ms) of one run under nsys (DGF_CLEAN_EXIT=1 so CUPTI flushes)."""
    nsys = shutil.which("nsys")
    if not nsys:
        return None
    rep = os.path.join(tmpdir, f"prof_{tag}")
    for ext in (".nsys-rep", ".qdstrm", ".sqlite"):
        if os.path.exists(rep + ext):
            os.remove(rep + ext)
    wait_gpu_released()
    subprocess.run([nsys, "profile", "-t", "cuda", "--sample=none", "--cpuctxsw=none", "--force-overwrite", "true",
                    "-o", rep, *cmd], env=env_for({"DGF_CLEAN_EXIT": "1"}), stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True)
    if not os.path.exists(rep + ".nsys-rep") and os.path.exists(rep + ".qdstrm"):
        # some nsys installs do not run their importer: run it directly
        imp = sorted(glob.glob(os.path.join(os.path.dirname(os.path.realpath(nsys)), "..", "lib", "nsight-systems*",
                                            "host-linux-x64", "QdstrmImporter")) +
                     glob.glob("/usr/lib/nsight-systems*/host-linux-x64/QdstrmImporter") +
                     glob.glob("/opt/nvidia/nsight-systems/*/host-linux-x64/QdstrmImporter"))
        if not imp:
            return None
        subprocess.run([imp[0], "-i", rep + ".qdstrm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    subprocess.run([nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "-o", rep + ".sqlite",
                    rep + ".nsys-rep"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    c = sqlite3.connect(rep + ".sqlite")
    try:
        S = dict(c.execute("select id, value from StringIds"))
        rows = c.execute("select shortName, sum(end - start), count(*) from CUPTI_ACTIVITY_KIND_KERNEL "
                         "group by shortName").fetchall()
    except sqlite3.OperationalError:  # no kernel table: nothing recorded
        return None
    finally:
        c.close()
    out = {}
    for n, t, k in rows:
        name = S.get(n, str(n))
        out[name] = dict(ms=round(t / 1e6, 4), n=k)
    return out


def measure(args):
    side = sidecar()
    st = gpu_state()
    print(f"[profile] {st}", flush=True)
    if st.get("compute_apps"):
        sys.exit("GPU not idle (compute apps running) - aborting")
    tmp = tempfile.mkdtemp(prefix="dgf_rt_profile_")
    sha = hashlib.sha256(open(DGF_INFER, "rb").read()).hexdigest()
    try:
        commit = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = None
    raw = dict(binary=DGF_INFER, binary_sha256=sha, repo_commit=commit, sidecar=side,
               model=dgf_models.stem("cl1"), model_set=dgf_models.MODEL_SET, reps=args.reps,
               flags="-q --pipelines 1 [--partial-genes], genetic code auto, GFF3 output",
               started=time.strftime("%Y-%m-%d %H:%M:%S"), gpu_at_start=st,
               inputs={k: dict(fasta=os.path.relpath(fasta_path(k), PAPER_ROOT), **fasta_stats(fasta_path(k)))
                       for k, _ in INPUTS},
               runs={}, nsys={})
    keys = [f"{i}_{'on' if p else 'off'}" for i, p in CONFIGS]
    outs = {k: os.path.join(tmp, f"{k}.gff3") for k in keys}
    cmds = {k: cmd_for(i, p, side, outs[k]) for k, (i, p) in zip(keys, CONFIGS)}
    try:
        for k in keys:  # untimed warm-up (page cache, clocks)
            wait_gpu_released()
            run_timed(cmds[k])
        for k in keys:
            raw["runs"][k] = []
        for r in range(args.reps):
            order = keys[r % len(keys):] + keys[:r % len(keys)]
            if r % 2:
                order = order[::-1]
            for k in order:
                waited = wait_gpu_released()
                g = gpu_state()
                res = run_timed(cmds[k])
                res["gpu_before"] = g
                res["waited_for_gpu_release_ms"] = waited
                raw["runs"][k].append(res)
                print(f"[profile] rep {r} {k}: wall {res['wall_ms']:.0f} ms, power limit "
                      f"{g.get('enforced.power.limit')}, profile {g.get('platform_profile')}, apps "
                      f"{g.get('compute_apps')}", flush=True)
        if args.nsys != "off":
            for k in keys:
                kk = nsys_kernels(cmds[k], tmp, k)
                raw["nsys"][k] = kk
                print(f"[profile] nsys {k}: {'no kernels recorded' if not kk else f'{len(kk)} kernel names'}",
                      flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    raw["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    raw["gpu_at_end"] = gpu_state()
    with open(RAW, "w") as f:
        json.dump(raw, f, indent=1)
    print(f"wrote {RAW}")


_NUM = r"([-0-9.eE+]+)"


def _f(pat, s, default=0.0):
    m = re.search(pat, s)
    return float(m.group(1)) if m else default


def split_rep(run, kern):
    """One rep -> {segment key: ms} (critical path, sums to the wall) + overlapped work."""
    lines = run["lines"]
    t0 = run["spawn_ms"]
    trace = {}
    for _, l in lines:
        if l.startswith("[trace] "):
            p = l.split()
            if len(p) == 3 and p[1] not in trace:
                trace[p[1]] = float(p[2]) - t0
    vals = {}
    for _, l in lines:
        m = re.match(r"^\[(run|pp|partial)\] (\S+) " + _NUM + r"$", l)
        if m:
            vals[f"{m.group(1)}.{m.group(2)}"] = float(m.group(3))
    wall = run["wall_ms"]
    seg = {}
    seg["startup_process"] = trace["main"]
    seg["startup_cuda"] = trace["ctx_warm_joined"] - trace["main"]
    seg["startup_engines"] = trace["pipeline_ctor_end"] - trace["ctx_warm_joined"]
    seg["startup_warmup"] = trace["run_start"] - trace["pipeline_ctor_end"]
    pre_cls = (trace["preclassify_end"] - trace["prefetch_joined"]
               if "preclassify_end" in trace and "prefetch_joined" in trace else 0.0)
    seg["startup_warmup"] -= pre_cls

    # stage groups of the real run (after run_start); a group ends at its last line's arrival
    i0 = next(i for i, (_, l) in enumerate(lines) if l.startswith("[trace] run_start"))
    groups = {"fasta": None, "classify": None, "orf": None, "score": None, "join": None}
    join_line = ""
    for t, l in lines[i0 + 1:]:
        m = re.match(r"^\[stage\+?\] (\S+)", l)
        if not m:
            continue
        name = m.group(1)
        g = ("fasta" if name == "clean_sequences" else "classify" if name == "classify" else
             "orf" if name.startswith(ORF_LINES) else
             "score" if name in ("sp_prep_wait", "score_single_pass_total") else
             "join" if name == "scores_to_predictions" else None)
        if g:
            groups[g] = t
            if g == "join":
                join_line = l
    cur = trace["run_start"]
    dur = {}
    for g in ("fasta", "classify", "orf", "score", "join"):
        if groups[g] is not None:
            dur[g] = max(0.0, groups[g] - cur)
            cur = groups[g]
        else:
            dur[g] = 0.0
    seg["fasta"], seg["classify"], seg["orf"] = dur["fasta"], dur["classify"] + pre_cls, dur["orf"]

    # pooling kernels overlap the encoder and host: reported as a GPU-time share (pooling_gpu), not carved out
    seg["scoring"] = dur["score"]

    # exposed stream-worker wait, split by the worker's component times
    partial_on = ("partial-gene stream" in join_line
                  or "partial.total_ms" in vals)  # unstreamed (one genome): the [partial] lines only
    worker = _f(r"worker " + _NUM + " ms", join_line)
    if partial_on:
        rr = _f(r"streamed rerank \w+: \d+ contigs, " + _NUM + " ms", join_line) + _f(r"prepare " + _NUM + " ms",
                                                                                     join_line)
        rr += _f(r"\[rerank " + _NUM, join_line)
        part = vals.get("partial.total_ms", 0.0)
    else:
        rr = _f(r"re-rank " + _NUM + " ms", join_line)
        part = 0.0
    tot = max(worker, rr + part, 1e-9)
    f_rr, f_part = rr / tot, part / tot
    j = dur["join"]
    seg["wis"] = j * f_rr  # re-rank counts as post-processing
    seg["partial"] = j * f_part
    seg["wis"] += j * (1.0 - f_rr - f_part)

    pp = vals.get("pp.post_processing_ms", 0.0)
    after = max(0.0, trace["run_end"] - cur)
    pp = min(pp, after)
    if partial_on:
        seg["partial"] += pp
    else:
        seg["wis"] += pp
    seg["output"] = after - pp
    seg["teardown"] = wall - trace["run_end"]

    over = dict(worker_wall_ms=worker, worker_rerank_ms=rr, worker_partial_ms=part,
                pp_stream_worker_ms=vals.get("pp.stream_worker_ms"),
                v3_stream_worker_ms=vals.get("partial.stream_worker_ms"),  # v3 = the partial-gene stream
                fasta_clean_on_helper_ms=_f(r"clean_sequences " + _NUM, next(
                    (l for _, l in lines[i0 + 1:] if l.startswith("[stage] clean_sequences")), "")))
    chk = dict(run_ms=vals.get("run.run_ms"), load_ms=vals.get("run.load_ms"),
               run_from_trace_ms=trace["run_end"] - trace["run_start"], sum_ms=sum(seg.values()), wall_ms=wall)
    return seg, over, chk


def reduce_():
    raw = json.load(open(RAW))
    configs = {}
    for k, runs in raw["runs"].items():
        kern = (raw.get("nsys") or {}).get(k)
        per = [split_rep(r, kern) for r in runs]
        segs = [p[0] for p in per]
        wall = statistics.median(r["wall_ms"] for r in runs)
        med = {s: statistics.median(x[s] for x in segs) for s, _, _ in STAGES}
        stages = [dict(key=s, label=LABEL[s], group=g, code=CODE_STAGES[s], ms=round(med[s], 2),
                       pct_wall=round(100.0 * med[s] / wall, 2), min_ms=round(min(x[s] for x in segs), 2),
                       max_ms=round(max(x[s] for x in segs), 2)) for s, _, g in STAGES]
        ov = {o: round(statistics.median(p[1][o] or 0.0 for p in per), 2) for o in per[0][1]}
        inp, setting = k.rsplit("_", 1)
        pool_k = {n: v for n, v in (kern or {}).items() if POOL_KERNEL.search(n)}
        pool_ms = sum(v["ms"] for v in pool_k.values())
        kern_ms = sum(v["ms"] for v in (kern or {}).values())
        pooling_gpu = dict(ms=round(pool_ms, 2), pct_of_gpu_kernel_time=round(100.0 * pool_ms / kern_ms, 2),
                           gpu_kernel_ms=round(kern_ms, 2),
                           basis="nsys GPU time of pool_amortized_* + project_rows_* / all kernels, one nsys run"
                           ) if kern_ms > 0 else None
        top = sorted((kern or {}).items(), key=lambda kv: -kv[1]["ms"])[:12]
        configs[k] = dict(
            input=inp, input_label=dict(INPUTS)[inp], partial_genes=setting == "on", n_runs=len(runs),
            pooling_gpu=pooling_gpu,
            wall_ms=round(wall, 2), wall_min_ms=round(min(r["wall_ms"] for r in runs), 2),
            run_ms=round(statistics.median(r_[2]["run_ms"] for r_ in per), 2),
            sum_of_stage_medians_ms=round(sum(med.values()), 2),
            mbp_per_s_wall=round(raw["inputs"][inp]["bp"] / 1e6 / (wall / 1e3), 2),
            peak_rss_mb=statistics.median(r["maxrss_mb"] for r in runs),
            stages=stages, overlapped_ms=ov,
            nsys=dict(recorded=bool(kern), pooling_kernels=pool_k,
                      top_kernels=[dict(name=n[:90], ms=v["ms"], n=v["n"]) for n, v in top]) if kern else
            dict(recorded=False),
            power=[dict(enforced_power_limit=r["gpu_before"].get("enforced.power.limit"),
                        platform_profile=r["gpu_before"].get("platform_profile"),
                        compute_apps=r["gpu_before"].get("compute_apps")) for r in runs])
    pw = [p for c in configs.values() for p in c["power"]]
    res = dict(
        description="Wall-time breakdown of one dgf_infer process (production C++/TensorRT engine), medians of "
                    f"{raw['reps']} interleaved reps; % = stage median / median process wall. "
                    "Extended Data Fig. 4 draws megahit_on (MEGAHIT assembly, partial genes on; "
                    "code/figures/fig_runtime_ed.py --megahit-only).",
        method=__doc__.split("How the wall time is split")[1].split("\n\n")[0].strip(),
        reps=raw["reps"], model=raw["model"], model_set=raw["model_set"], binary=raw["binary"][raw["binary"].index("gene_finder_cpp"):] if "gene_finder_cpp" in raw["binary"] else raw["binary"],
        binary_sha256=raw["binary_sha256"], repo_commit=raw["repo_commit"], flags=raw["flags"],
        measured=dict(started=raw["started"], finished=raw["finished"]),
        power=dict(platform_profile=sorted({p["platform_profile"] for p in pw}),
                   enforced_power_limit=sorted({p["enforced_power_limit"] for p in pw}),
                   max_compute_apps_other=max(p["compute_apps"] for p in pw),
                   gpu=raw["gpu_at_start"].get("name"), driver=raw["gpu_at_start"].get("driver_version")),
        inputs=raw["inputs"], stage_labels=[dict(key=s, label=lab, group=g, code=CODE_STAGES[s])
                                            for s, lab, g in STAGES],
        configs=configs)
    with open(RES, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {RES}")
    for k, c in configs.items():
        print(f"  {k}: wall {c['wall_ms']:.0f} ms; " + ", ".join(
            f"{s['key']} {s['ms']:.0f} ({s['pct_wall']:.0f} %)" for s in c["stages"] if s["pct_wall"] >= 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measure", action="store_true", help="time on the GPU (idle machine) and write the raw file")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--nsys", choices=("auto", "off"), default="auto", help="nsys kernel split (needs nsys)")
    a = ap.parse_args()
    if a.measure:
        measure(a)
    reduce_()


if __name__ == "__main__":
    main()
