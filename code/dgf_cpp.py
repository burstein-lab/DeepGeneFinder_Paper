"""C++/TensorRT adapter: the paper's genome-level DGF protocol through the deployed engine (``dgf_infer``, fp16).

Runs ``dgf_infer --manifest --wis --length-threshold --keep-argmax-with-wis --genetic-code 11`` with the sidecar's
length-bin thresholds (no re-tuning), as the repo's ``benchmark-genome --cpp-sidecar``. Arms: "no" = re-ranker off
(--no-gbm); "gb" = the shipped default (re-ranker on contigs >= 100 kb). ``all_orfs=True`` returns every per-stop
survivor before WIS and thresholds (the AP / ROC population). Every record is scored by default (min_contig 0).
Calls are 0-based half-open ``(start, end, strand, score)``.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import tempfile

import dgf_models as M
import paths

MIN_CONTIG = 0                           # score every record, as the baselines do
DGF_INFER = os.environ.get("DGF_INFER", os.path.join(M.REPO, "gene_finder_cpp", "build", "dgf_infer"))
ENGINE_ROOT = os.path.join(M.REPO, "outputs", "rt_engines")
PIPELINES = os.environ.get("DGF_CPP_PIPELINES", "auto")
LOG = []                                 # one record per dgf_infer call, for provenance
# libthrift is found only via LD_LIBRARY_PATH: paths.ld_env() prepends $DGF_LD_LIBRARY_PATH (TensorRT + arrow).


def _env():
    return paths.ld_env()


def gpu_key(stem: str | None = None) -> str:
    """$DGF_GPU_KEY, else the engine dir that holds this stem (unique), else gene_finder's gpu_info(0)."""
    if os.environ.get("DGF_GPU_KEY"):
        return os.environ["DGF_GPU_KEY"]
    if stem:
        hits = sorted(glob.glob(os.path.join(ENGINE_ROOT, "*", stem, stem + ".singlepass.json")))
        if len(hits) == 1:
            return hits[0].split(os.sep)[-3]
    from gene_finder.inference.deploy import gpu_info  # needs tensorrt + nvidia-smi

    return gpu_info(0)["key"]


def sidecar_path(key: str) -> str:
    s = M.stem(key)
    return os.path.join(ENGINE_ROOT, gpu_key(s), s, s + ".singlepass.json")


def check_engine(key: str) -> dict:
    """Exit on a missing or stale engine (checkpoint, age, fp16, length bins, re-ranker file); return provenance."""
    s = M.stem(key)
    sc = sidecar_path(key)
    ck = M.ckpt(key)
    if not os.path.exists(sc):
        raise SystemExit(f"{sc} missing: run `gene-finder deploy --ckpt {os.path.relpath(ck, M.REPO)}` in the repo")
    side = json.load(open(sc))
    prec = side.get("export_config", {}).get("precision")
    if prec != "fp16":
        raise SystemExit(f"{sc}: precision {prec!r}, expected fp16 (the paper's engine protocol): redeploy")
    problem = M.sidecar_reranker_problem(side, sc)
    if problem:
        raise SystemExit(f"{sc}: {problem}")
    if os.path.basename(side.get("export_config", {}).get("checkpoint", s + ".pt")) != s + ".pt":
        raise SystemExit(f"{sc} was exported from {side['export_config']['checkpoint']}, not {s}.pt")
    if os.path.exists(ck) and os.path.getmtime(ck) > os.path.getmtime(sc) + 1:
        raise SystemExit(f"{sc} is older than {ck}: redeploy the engine")
    thr = json.load(open(M.thresholds(key)))
    for f in ("length_threshold_bins", "length_threshold_bins_gbm"):
        if f in thr and thr[f] != side.get(f):
            raise SystemExit(f"{sc}: {f} {side.get(f)} != {M.thresholds(key)} {thr[f]} (stale sidecar: redeploy)")
    if not os.path.exists(DGF_INFER):
        raise SystemExit(f"dgf_infer not found at {DGF_INFER} (set DGF_INFER)")
    return {"stem": s, "engine": os.path.relpath(sc, M.REPO), "precision": side.get("export_config", {}).get("precision"),
            "cpp_fidelity": side.get("cpp_fidelity"), "gbm_tuning": side.get("gbm_tuning"),
            "has_reranker": bool(side.get("reranker"))}


# dgf_infer only warns when the re-ranker fails to load; these stderr messages fail the call.
FATAL_STDERR = ("failed to load re-ranker",)


def check_stderr(stderr: str, cmd=()) -> None:
    """Raise on a dgf_infer warning listed in FATAL_STDERR."""
    low = (stderr or "").lower()
    bad = [m for m in FATAL_STDERR if m in low]
    if bad:
        raise RuntimeError(f"dgf_infer stderr reports {bad}: {' '.join(map(str, cmd))}\n{stderr[-3000:]}")


def _contig_names(fasta: str, min_contig: int) -> set:
    names, cur, n = set(), None, 0
    with open(fasta) as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None and n >= min_contig:
                    names.add(cur)
                cur, n = line[1:].split()[0], 0
            else:
                n += len(line.strip())
    if cur is not None and n >= min_contig:
        names.add(cur)
    return names


def cmd_for(key: str, arm: str, all_orfs: bool = False, genetic_code: int = 11, extra=()) -> list:
    if arm not in ("no", "gb"):
        raise ValueError(arm)
    cmd = [DGF_INFER, "--wis", "--length-threshold", "--keep-argmax-with-wis", "--genetic-code", str(genetic_code),
           "-f", "gff3", "--pipelines", PIPELINES, "-q"]
    if arm == "no":
        cmd.append("--no-gbm")
    if all_orfs:
        cmd += ["--all-orfs", "--no-wis", "--no-length-threshold"]
    return cmd + list(extra)


def parse_gff3(path: str, keep=None, with_contig: bool = False) -> list:
    out = []
    with open(path) as f:
        for line in f:
            if line[0] == "#" or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "CDS" or (keep is not None and p[0] not in keep):
                continue
            sc = next((float(kv[6:]) for kv in p[8].split(";") if kv.startswith("score=")), float(p[5]) / 1000.0)
            rec = (int(p[3]) - 1, int(p[4]), -1 if p[6] == "-" else 1, sc)
            out.append((p[0], *rec) if with_contig else rec)
    return out


def run(key: str, fastas: list, arm: str = "gb", min_contig: int = MIN_CONTIG, all_orfs: bool = False,
        genetic_code: int = 11, extra=(), with_contig: bool = False):
    """Yield ``(index, calls)`` per FASTA from one dgf_infer run; calls = [(start, end, strand, score)], each
    prefixed by the contig with ``with_contig``."""
    import time

    check_engine(key)
    sc = sidecar_path(key)
    with tempfile.TemporaryDirectory(prefix="dgf_cpp_") as td:
        man = os.path.join(td, "jobs.tsv")
        with open(man, "w") as f:
            for i, fa in enumerate(fastas):
                f.write(f"{os.path.abspath(fa)}\t{os.path.join(td, f'{i}.gff3')}\n")
        cmd = cmd_for(key, arm, all_orfs, genetic_code, extra) + ["--manifest", man, sc]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, env=_env())
        if r.returncode != 0:
            raise RuntimeError(f"dgf_infer failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-3000:]}")
        check_stderr(r.stderr, cmd)
        LOG.append({"key": key, "stem": M.stem(key), "arm": arm, "all_orfs": all_orfs, "n_inputs": len(fastas),
                    "seconds": round(time.time() - t0, 1), "stderr_tail": r.stderr[-2000:],
                    "cmd": " ".join(os.path.relpath(c, M.REPO) if c.startswith(M.REPO) else c for c in cmd
                                    if not c.startswith(td))})
        for i, fa in enumerate(fastas):
            keep = _contig_names(fa, min_contig) if min_contig > 0 else None
            yield i, parse_gff3(os.path.join(td, f"{i}.gff3"), keep, with_contig)


def run_both(key: str, fastas: list, **kw):
    """Yield ``(index, {"no": calls, "gb": calls})``, one engine pass per arm."""
    no = dict(run(key, fastas, "no", **kw))
    for i, gb in run(key, fastas, "gb", **kw):
        yield i, {"no": no.pop(i), "gb": gb}


def write_fasta(path: str, records) -> list:
    """records: iterable of (name, seq). Writes a FASTA with ids s0..sN (safe for any name); returns the names."""
    names = []
    with open(path, "w") as f:
        for j, (name, seq) in enumerate(records):
            f.write(f">s{j}\n")
            for k in range(0, len(seq), 100000):
                f.write(seq[k:k + 100000] + "\n")
            names.append(name)
    return names


if __name__ == "__main__":
    import sys

    keys = sys.argv[1:] or list(M.KEYS)
    print(M.describe())
    print(f"dgf_infer: {DGF_INFER} ({'present' if os.path.exists(DGF_INFER) else 'MISSING'})")
    for k in keys:
        rec = check_engine(k)
        print(f"  {k:8s} {rec['engine']}  precision={rec['precision']} fidelity_ok="
              f"{(rec['cpp_fidelity'] or {}).get('ok')} gbm_tuning={rec['gbm_tuning']}")
        print("           no: " + " ".join(cmd_for(k, "no")[1:]))
        print("           gb: " + " ".join(cmd_for(k, "gb")[1:]))
