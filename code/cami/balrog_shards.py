"""Run Balrog on a large multi-FASTA with crash handling, resume and optional shards (used by run_callers.py).

    python code/cami/balrog_shards.py --in contigs.fa --out balrog.gff [--threads T] --temp DIR [--report J]

Balrog runs over chunks of --chunk contigs. A contig that crashes Balrog (or never gives output) counts as no calls
and the rest of its chunk is rerun; IUPAC codes Balrog cannot encode become N. Finished chunks are journalled in
<dir of --out>/balrog_shards/, so rerunning the same command resumes. Writes the merged GFF (input contig order) and
a report JSON. Do not use --shards > 1 on one machine: concurrent Balrog runs collide on their fixed /tmp files.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

BALROG_UNKNOWN = re.compile(r"[^ACGTNMRYWKacgtnmrywk]")  # characters Balrog's nuc_encode has no entry for
BALROG_ENV = os.environ.get("DGF_BALROG_BIN", os.path.join(os.environ.get(
    "DGF_CONDA", os.environ.get("CONDA_PREFIX") or os.path.expanduser("~/miniconda3")), "envs", "balrog2", "bin"))


def read_fasta(fn):
    out, name, buf = {}, None, []
    for line in open(fn):
        if line[0] == ">":
            if name is not None:
                out[name] = "".join(buf)
            name, buf = line[1:].split()[0], []
        else:
            buf.append(line.strip())
    if name is not None:
        out[name] = "".join(buf)
    return out


def _append(path, data):
    """Append and fsync, so the journal survives a kill."""
    with open(path, "a") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def journal_paths(wd, si):
    return os.path.join(wd, f"s{si}.done.gff"), os.path.join(wd, f"s{si}.journal.jsonl")


def read_journal(wd, si):
    """Segment records of shard si; drops a torn last line and truncates done.gff to the last record."""
    gff, jn = journal_paths(wd, si)
    recs = []
    if os.path.exists(jn):
        for line in open(jn):
            try:
                recs.append(json.loads(line))
            except ValueError:
                break  # torn write at a kill
    end = max([r.get("gff_end", 0) for r in recs] or [0])
    if os.path.exists(gff) and os.path.getsize(gff) != end:
        with open(gff, "r+b") as f:
            f.truncate(end)
    with open(jn, "w") as f:  # rewrite without a torn tail
        f.writelines(json.dumps(r) + "\n" for r in recs)
    return recs


def run_shard(si, names, seqs, wd, a, rep, inv, seg0=0):
    """Run Balrog over one shard in chunks; a crash records its contig and requeues the rest. Journals each segment."""
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    env["PATH"] = BALROG_ENV + os.pathsep + env["PATH"]
    offline = os.path.join(os.path.dirname(os.path.abspath(__file__)), "balrog_offline")  # torch.hub without GitHub
    env["PYTHONPATH"] = offline + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    done_gff, jn = journal_paths(wd, si)
    seg, retries = seg0, 0
    tmp_before = set(os.listdir(a.temp)) if os.path.isdir(a.temp) else set()
    queue = [names[i:i + a.chunk] for i in range(0, len(names), a.chunk)]
    while queue:
        todo = queue.pop(0)
        if not todo:
            continue
        fa, gff, log = (os.path.join(wd, f"s{si}_{seg}.{x}") for x in ("fa", "gff", "log"))
        if os.path.exists(gff):  # from a segment a killed run never journalled
            os.remove(gff)
        with open(fa, "w") as f:
            for n in todo:
                f.write(f">{n}\n{seqs[n]}\n")
        t0 = time.perf_counter()
        with open(log, "w") as lf:
            p = subprocess.Popen([f"{BALROG_ENV}/balrog", "-i", fa, "-o", gff, "--table", "11", "--temp", a.temp],
                                 env=env, stdin=subprocess.PIPE, stdout=lf, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    p.stdin.write(b"y\n" * 64)
                    p.stdin.flush()
                    time.sleep(0.2)
            except (BrokenPipeError, OSError):
                pass
            rc = p.wait()
        wall = time.perf_counter() - t0
        if a.shards == 1 and os.path.isdir(a.temp):  # remove balrog.tmpNNN left by a crashed Balrog
            for x in set(os.listdir(a.temp)) - tmp_before:
                if x.startswith("balrog.tmp"):
                    pth = os.path.join(a.temp, x)
                    if os.path.isdir(pth):
                        shutil.rmtree(pth, ignore_errors=True)
                    else:
                        os.remove(pth)
        sg = dict(shard=si, seg=seg, n_contigs=len(todo), rc=rc, wall_s=round(wall, 2))
        rep["segments"].append(sg)
        rec = dict(sg, inv=inv, t_end=round(time.time(), 1))
        logtxt = open(log, errors="replace").read()
        ran = re.search(r"^contig \d+ of \d+", logtxt, re.M) is not None  # a load failure comes before any contig
        if rc == 0 and not os.path.exists(gff) and "error running PyTorch" in logtxt and not ran and retries < 3:
            retries += 1  # transient model-load failure: rerun the same chunk
            rep.setdefault("load_retries", 0)
            rep["load_retries"] += 1
            _append(jn, json.dumps(dict(rec, load_retry=True, gff_end=os.path.getsize(done_gff)
                                        if os.path.exists(done_gff) else 0)) + "\n")
            queue.insert(0, todo)
            os.remove(fa)
            seg += 1
            time.sleep(a.retry_sleep)
            continue
        retries = 0
        if rc == 0 and "error running mmseqs" in logtxt:
            raise RuntimeError(f"balrog exited 0 without output (MMseqs2 error); see {log}")
        if rc == 0 and not os.path.exists(gff):  # still no output: bisect down to the contig that breaks Balrog
            gend = os.path.getsize(done_gff) if os.path.exists(done_gff) else 0
            if len(todo) > 1:
                h = len(todo) // 2
                rep["chunk_splits"] = rep.get("chunk_splits", 0) + 1
                _append(jn, json.dumps(dict(rec, split=True, gff_end=gend)) + "\n")
                queue[:0] = [todo[:h], todo[h:]]
            else:  # no calls, as for a crash
                cr = dict(contig=todo[0], length=len(seqs[todo[0]]), rc=rc, no_output=True)
                rep["crashed"].append(cr)
                _append(jn, json.dumps(dict(rec, crashed=cr, redone=0, gff_end=gend)) + "\n")
            for x in (fa, log):
                if os.path.exists(x):
                    os.remove(x)
            seg += 1
            continue
        if rc == 0:
            txt = "".join(line for line in open(gff) if line[0] != "#" and line.strip())
            _append(done_gff, txt)
            _append(jn, json.dumps(dict(rec, done=todo, gff_end=os.path.getsize(done_gff))) + "\n")
            os.remove(log)
        else:
            done = [int(m.group(1)) for m in re.finditer(r"^contig (\d+) of \d+", logtxt, re.M)]
            if not done:
                raise RuntimeError(f"balrog failed before its first contig (rc={rc}); see {log}")
            k = done[-1] - 1  # 0-based position of the contig it crashed on
            cr = dict(contig=todo[k], length=len(seqs[todo[k]]), rc=rc)
            rep["crashed"].append(cr)
            rep["contigs_redone"] += k
            _append(jn, json.dumps(dict(rec, crashed=cr, redone=k, gff_end=os.path.getsize(done_gff)
                                        if os.path.exists(done_gff) else 0)) + "\n")
            queue[:0] = [todo[:k], todo[k + 1:]]
        for x in (fa, gff):
            if os.path.exists(x):
                os.remove(x)
        seg += 1


def run_ident(a, seqs):
    """What a resumed run must match: the input content (not its mtime) and the run parameters."""
    import hashlib
    h = hashlib.sha256()
    with open(a.fa, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return dict(fa=os.path.abspath(a.fa), sha256=h.hexdigest(), n_contigs=len(seqs), shards=a.shards, chunk=a.chunk,
                threads=a.threads)


def shard_dir(out):
    return os.path.join(os.path.dirname(os.path.abspath(out)), "balrog_shards")


def resumable(out):
    """True if <dir of out>/balrog_shards holds an unfinished journalled run."""
    p = os.path.join(shard_dir(out), "run.json")
    try:
        return not json.load(open(p)).get("complete", False)
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="fa", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=1, help="only 1 is safe on one machine (see above)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=50, help="contigs per Balrog run (bounds what a crash loses)")
    ap.add_argument("--temp", required=True)
    ap.add_argument("--report")
    ap.add_argument("--retry-sleep", type=float, default=30.0, help=argparse.SUPPRESS)
    ap.add_argument("--fresh", action="store_true", help="ignore an unfinished journalled run and start over")
    a = ap.parse_args()
    seqs = read_fasta(a.fa)
    order = list(seqs)
    n_san = 0  # Balrog dies on S, D, H, B, V: write them as N
    for n, s in seqs.items():
        t = BALROG_UNKNOWN.sub("N", s)
        if t is not s and t != s:
            n_san += sum(1 for x, y in zip(s, t) if x != y)
            seqs[n] = t
    wd = shard_dir(a.out)
    os.makedirs(wd, exist_ok=True)
    hdr_p, ident = os.path.join(wd, "run.json"), run_ident(a, seqs)
    hdr = None
    if not a.fresh and os.path.exists(hdr_p):
        try:
            hdr = json.load(open(hdr_p))
        except ValueError:
            hdr = None
        if hdr and (hdr.get("complete") or hdr.get("ident") != ident):
            hdr = None
    if hdr is None:  # fresh run: drop the journal of an earlier run
        for x in os.listdir(wd):
            if re.match(r"s\d+(\.done\.gff|\.journal\.jsonl|_\d+\.(fa|gff|log))$", x) or x == "run.json":
                os.remove(os.path.join(wd, x))
        hdr = dict(ident=ident, invocations=[], complete=False)
    inv = len(hdr["invocations"])
    hdr["invocations"].append(dict(start=round(time.time(), 1)))
    with open(hdr_p, "w") as f:
        json.dump(hdr, f, indent=1)
    by_len = sorted(order, key=lambda n: -len(seqs[n]))
    shards = [[] for _ in range(a.shards)]
    for i, n in enumerate(by_len):
        shards[i % a.shards].append(n)
    pos = {n: i for i, n in enumerate(order)}
    shards = [sorted(s, key=pos.get) for s in shards]  # input order within a shard
    rep = dict(shards=a.shards, threads_per_shard=a.threads, chunk=a.chunk, segments=[], crashed=[], contigs_redone=0,
               invocations=inv + 1, bases_set_to_n=n_san)
    prev, seg0 = [], {}
    for si in range(a.shards):  # earlier invocations: their segments count, their contigs are done
        recs = read_journal(wd, si)
        prev += recs
        seg0[si] = max([r["seg"] + 1 for r in recs] or [0])
        finished = {n for r in recs for n in r.get("done", [])} | {r["crashed"]["contig"] for r in recs if r.get("crashed")}
        shards[si] = [n for n in shards[si] if n not in finished]
    for r in prev:
        rep["segments"].append({k: r[k] for k in ("shard", "seg", "n_contigs", "rc", "wall_s")})
        if r.get("crashed"):
            rep["crashed"].append(r["crashed"])
            rep["contigs_redone"] += r.get("redone", 0)
        if r.get("load_retry"):
            rep["load_retries"] = rep.get("load_retries", 0) + 1
        if r.get("split"):
            rep["chunk_splits"] = rep.get("chunk_splits", 0) + 1
    if inv:  # earlier invocations: start to their last journalled segment
        ends = {}
        for r in prev:
            ends[r["inv"]] = max(ends.get(r["inv"], 0), r["t_end"])
        rep["previous_invocations_wall_s"] = round(sum(ends.get(i, x["start"]) - x["start"]
                                                       for i, x in enumerate(hdr["invocations"][:inv])), 1)
        rep["resumed_contigs_done"] = len(seqs) - sum(map(len, shards))
        print(f"resuming invocation {inv + 1}: {rep['resumed_contigs_done']} of {len(seqs)} contigs already done", flush=True)
    errs = []

    def go(i):
        try:
            run_shard(i, shards[i], seqs, wd, a, rep, inv, seg0[i])
        except Exception:  # noqa: BLE001
            import traceback
            errs.append(traceback.format_exc())
    t0 = time.perf_counter()
    ths = [threading.Thread(target=go, args=(i,)) for i in range(a.shards)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    rep["wall_s"] = round(time.perf_counter() - t0, 2)
    if errs:
        raise SystemExit("; ".join(errs) + f"\n(resumable: rerun the same command; journal in {wd})")
    lines = {}
    for si in range(a.shards):
        p = journal_paths(wd, si)[0]
        if os.path.exists(p):
            for line in open(p):
                lines.setdefault(line.split("\t", 1)[0], []).append(line)
    with open(a.out, "w") as f:
        f.write("##gff-version 3\n")
        for n in order:
            f.writelines(lines.get(n, []))
    rep["segment_wall_sum_s"] = round(sum(s["wall_s"] for s in rep["segments"]), 2)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)
    hdr["complete"] = True
    hdr["invocations"][-1]["end"] = round(time.time(), 1)
    with open(hdr_p, "w") as f:
        json.dump(hdr, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "segments"}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
