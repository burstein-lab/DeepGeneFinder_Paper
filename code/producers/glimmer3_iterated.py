#!/usr/bin/env python
"""Glimmer3 in its authors' iterated protocol (g3-iterated.csh, Glimmer 3.02), for one genome or a contig set.

    python code/producers/glimmer3_iterated.py --in seqs.fa --out calls.gff [--contigs] [--workdir DIR] [--report J]

Binaries from $DGF_DGFBASE (ELPH 1.0.1 built from source). Multi-record input is trained on all records joined by
TTAATTAATTAA; the second pass's upstream regions and start-codon proportions are computed per record in Python
(--selftest checks them against the tools); ELPH gets a fixed seed; --contigs runs linear (-l) with -X.
Output: GFF3 in glimmer3 order, score = glimmer3 raw score; under --contigs coordinates may lie past a contig end.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

DGFBASE = os.environ.get("DGF_DGFBASE", os.path.join(os.environ.get("DGF_CONDA", os.environ.get("CONDA_PREFIX") or os.path.expanduser("~/miniconda3")), "envs", "dgfbase", "bin"))
SPACER = "TTAATTAATTAA"
ELPH_SEED = 1
UP_LEN, UP_SEP, MAX_GENE_LEN = 25, 0, 100000   # g3-iterated: upstream-coords.awk 25 0 (its MAX_GENE_LEN default)
G3_OPTS = ["-o50", "-g110", "-t30"]
LONGORFS_OPTS = ["-n", "-t", "1.15"]
_COMP = str.maketrans("ACGTacgtNnRYKMSWBDHVrykmswbdhv", "TGCAtgcaNnYRMKSWVHDByrmkswvhdb")


def rc(s):
    return s.translate(_COMP)[::-1]


def read_fasta(path):
    recs, name, buf = [], None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    recs.append((name, "".join(buf)))
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name is not None:
        recs.append((name, "".join(buf)))
    if not recs:
        raise RuntimeError(f"{path}: no FASTA records")
    return recs


def write_fasta(path, recs, width=60):
    with open(path, "w") as fh:
        for n, s in recs:
            fh.write(f">{n}\n")
            for i in range(0, len(s), width):
                fh.write(s[i:i + width] + "\n")


def run(cmd, stdin=None, stdout=None):
    """One step; a non-zero exit raises with the tool's stderr (never a silent empty result)."""
    r = subprocess.run(cmd, stdin=stdin, stdout=stdout if stdout is not None else subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"{os.path.basename(cmd[0])} exited {r.returncode}: "
                           f"{r.stderr.decode(errors='replace')[-800:]}")
    return r


def parse_predict(path):
    """glimmer3 .predict -> {record: [(start, end, frame, score)]}, 1-based; start > end on the minus strand."""
    out, cur = {}, None
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                cur = line[1:].split()[0]
                out.setdefault(cur, [])
            elif line.strip():
                p = line.split()
                out[cur].append((int(p[1]), int(p[2]), int(p[3]), float(p[4])))
    return out


def _region(seq, a, b, circular):
    """extract's semantics: inclusive 1-based (a, b), a > b = reverse complement; None if outside a linear record."""
    lo, hi, rev = (a, b, False) if a <= b else (b, a, True)
    n = len(seq)
    if lo < 1 or hi > n:
        if not circular:
            return None
        s = "".join(seq[(i - 1) % n] for i in range(lo, hi + 1))
    else:
        s = seq[lo - 1:hi]
    return rc(s) if rev else s


def upstream_and_starts(recs, preds, circular):
    """From the first-pass calls: the upstream FASTA records (for ELPH) and the atg/gtg/ttg counts."""
    seqs, ups, counts = dict(recs), [], {"atg": 0, "gtg": 0, "ttg": 0}
    for name, _ in recs:
        for k, (s, e, _f, _sc) in enumerate(preds.get(name, [])):
            seq = seqs[name]
            d = 1 if s < e else -1                       # upstream-coords.awk
            if 1 + abs(e - s) > MAX_GENE_LEN:            # a gene wrapping the origin of a circular record
                d = -d
            u = _region(seq, s - d * (UP_SEP + UP_LEN), s - d * (UP_SEP + 1), circular)
            if u is not None:
                ups.append((f"{name}.{k}", "".join(b if b in "ACGTacgt" else "N" for b in u)))
            c = _region(seq, s, s + 2 * d, circular)     # start-codon-distrib: the first codon of the gene
            if c is not None and c.lower() in counts:
                counts[c.lower()] += 1
    return ups, counts


def start_proportions(counts):
    """start-codon-distrib -3: comma-separated atg,gtg,ttg proportions (its %.3f format)."""
    tot = sum(counts.values())
    if not tot:
        raise RuntimeError("no first-pass start codons")
    return ",".join(f"{counts[c] / tot:.3f}" for c in ("atg", "gtg", "ttg"))


def glimmer3_iterated(fasta, workdir, contigs=False, first_pass_only=False):
    """Run the protocol in `workdir`; returns (predict path, record list, report dict)."""
    G = lambda b: os.path.join(DGFBASE, b)  # noqa: E731
    recs = read_fasta(fasta)
    t = os.path.join(workdir, "g3")
    lin = ["-l"] if contigs else []
    rep = dict(records=len(recs), bp=sum(len(s) for _, s in recs), mode="contigs (-l -X)" if contigs else
               "genome (circular)", elph_seed=ELPH_SEED, dgfbase=DGFBASE)
    t0 = time.time()
    # 1. training set from all records (one joined sequence; long-orfs / extract read only the first record)
    if len(recs) == 1:
        train_fa = fasta
    else:
        train_fa = t + ".train.fa"
        write_fasta(train_fa, [("train", SPACER.join(s for _, s in recs))])
    run([G("long-orfs"), *LONGORFS_OPTS, *lin, train_fa, t + ".longorfs"])
    with open(t + ".train", "w") as fh:
        run([G("extract"), "-t", train_fa, t + ".longorfs"], stdout=fh)
    with open(t + ".train") as fh:
        run([G("build-icm"), "-r", t + ".icm"], stdin=fh)
    # 2. first pass
    x = ["-X"] if contigs else []
    run([G("glimmer3"), *G3_OPTS, *lin, *x, fasta, t + ".icm", t + ".run1"])
    if first_pass_only:
        rep["seconds"] = round(time.time() - t0, 2)
        return t + ".run1.predict", recs, rep
    # 3-4. RBS PWM (ELPH) and start-codon proportions from the first pass
    ups, counts = upstream_and_starts(recs, parse_predict(t + ".run1.predict"), circular=not contigs)
    write_fasta(t + ".upstream", ups)
    with open(t + ".elph", "w") as fh:
        run([G("elph"), t + ".upstream", "LEN=6", "-s", str(ELPH_SEED)], stdout=fh)
    with open(t + ".elph") as src, open(t + ".motif", "w") as dst:
        run(["awk", "-f", G("get-motif-counts.awk")], stdin=src, stdout=dst)
    if os.path.getsize(t + ".motif") == 0:
        raise RuntimeError("ELPH gave no motif counts")
    startuse = start_proportions(counts)
    # 5. second pass
    run([G("glimmer3"), *G3_OPTS, *lin, *x, "-b", t + ".motif", "-P", startuse, fasta, t + ".icm", t])
    rep.update(seconds=round(time.time() - t0, 2), start_proportions=startuse, start_counts=counts,
               upstream_regions=len(ups), motif=open(t + ".motif").read().split("\n"))
    return t + ".predict", recs, rep


def write_gff(predict, recs, out):
    preds = parse_predict(predict)
    n = 0
    with open(out, "w") as fh:
        fh.write("##gff-version 3\n")
        for name, _ in recs:
            for k, (s, e, f, sc) in enumerate(preds.get(name, [])):
                lo, hi = (s, e) if s <= e else (e, s)
                fh.write(f"{name}\tGlimmer3\tCDS\t{lo}\t{hi}\t{sc}\t{'+' if f > 0 else '-'}\t0\tID={name}_{k + 1}\n")
                n += 1
    return n


def selftest(fasta, workdir):
    """On a single-record genome, check upstream regions and start proportions against the Glimmer3 tools."""
    recs = read_fasta(fasta)
    assert len(recs) == 1, "selftest needs a single-record FASTA"
    pred, recs, _ = glimmer3_iterated(fasta, workdir, first_pass_only=True)
    G = lambda b: os.path.join(DGFBASE, b)  # noqa: E731
    coords = os.path.join(workdir, "coords")
    with open(pred) as src, open(coords, "w") as dst:
        dst.writelines(l for l in src if not l.startswith(">") and l.strip())
    up_tool = subprocess.run(f'awk -f "{G("upstream-coords.awk")}" {UP_LEN} {UP_SEP} "{coords}" | '
                             f'"{G("extract")}" "{fasta}" -', shell=True, check=True, capture_output=True,
                             executable="/bin/bash").stdout.decode()
    su_tool = run([G("start-codon-distrib"), "-3", fasta, coords]).stdout.decode().strip()
    ups, counts = upstream_and_starts(recs, parse_predict(pred), circular=True)
    tool_seqs = [l for l in up_tool.split("\n") if l and not l.startswith(">")]
    tool_seqs = "".join(tool_seqs)
    mine = "".join(s for _, s in ups)
    ok_up = tool_seqs.upper() == mine.upper() and up_tool.count(">") == len(ups)
    ok_su = su_tool == start_proportions(counts)
    print(f"selftest: upstream regions {len(ups)} (tool {up_tool.count('>')}), identical: {ok_up}; "
          f"start proportions tool {su_tool} / mine {start_proportions(counts)}, identical: {ok_su}")
    return ok_up and ok_su


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", help="GFF3 of the calls")
    ap.add_argument("--contigs", action="store_true", help="linear contigs/fragments: -l -X")
    ap.add_argument("--workdir", help="keep the intermediate files here (default: a temporary directory)")
    ap.add_argument("--report", help="JSON report (mode, seconds, start proportions, PWM)")
    ap.add_argument("--first-pass-only", action="store_true", help="steps 1-2 only (g3-from-scratch)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    wd = a.workdir or tempfile.mkdtemp(prefix="g3it_")
    os.makedirs(wd, exist_ok=True)
    try:
        if a.selftest:
            sys.exit(0 if selftest(a.inp, wd) else 1)
        pred, recs, rep = glimmer3_iterated(a.inp, wd, contigs=a.contigs, first_pass_only=a.first_pass_only)
        rep["calls"] = write_gff(pred, recs, a.out) if a.out else None
        if a.report:
            json.dump(rep, open(a.report, "w"), indent=1)
        print(f"glimmer3_iterated: {rep['mode']}, {rep['records']} records, {rep['calls']} calls, {rep['seconds']} s")
    finally:
        if not a.workdir:
            shutil.rmtree(wd, ignore_errors=True)


if __name__ == "__main__":
    main()
