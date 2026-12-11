"""Ground truth, step 3: scored contig sets and contig-local ground truth for both assemblies.

Eligible: sequences with an identical NCBI annotation (gt_01) that uses table 11 only; GT = its CDSs (0-based
half-open, strand +/-1). GSA: contigs are exact substrings of their source, stratified subsample (seed 1, GSA_CAPS).
MEGAHIT: placements from gt_03b_megahit_align.py, genes lifted through the cs string; a gene touching an indel, a
start/stop-codon substitution, a new in-frame stop or a clipped end is 'ign' (neutral in scoring).
Run: python gt_03_build_gt.py [gsa,megahit]. Writes data/cami/contigs/<set>.fa, data/cami/<set>/{frags.npz,
build_log.json}.
"""
import bisect, gzip, json, os, random, re, sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cami_common as CC  # noqa: E402

GSA = os.path.join(CC.RAW, "simulation_short_read", "2018.08.15_09.49.32_sample_0", "contigs")
MH_WORK = os.path.join(CC.WORK, "megahit")     # sub.fa + pass2.paf (gt_02 / gt_03b), git-ignored


def gff_path(p):
    """Resolve a manifest 'gff' path: repo-relative, or absolute mapped to data/cami/work/asm/<assembly>/<file>."""
    if not os.path.isabs(p):
        return os.path.join(CC.PAPER_ROOT, p)
    return os.path.join(CC.WORK, "asm", *p.split("/")[-2:])
STRATA = [(0, 1000, "<1kb"), (1000, 2000, "1-2kb"), (2000, 5000, "2-5kb"), (5000, 20000, "5-20kb"),
          (20000, 100000, "20-100kb"), (100000, 10**12, ">=100kb")]
GSA_CAPS = {"<1kb": 30000, "1-2kb": 20000, "2-5kb": 15000}


def stratum(L):
    return next(n for a, b, n in STRATA if a <= L < b)


def eligible():
    man = json.load(open(os.path.join(CC.D, "annotation", "manifest.json")))
    genes, tt_bad, info = {}, set(), {}
    cache = {}
    for acc, m in man.items():
        key = gff_path(m["gff"])
        if key not in cache:
            g, tt = defaultdict(set), defaultdict(Counter)
            with gzip.open(key, "rt") as f:
                for line in f:
                    if line[0] == "#":
                        continue
                    p = line.rstrip("\n").split("\t")
                    if len(p) >= 9 and p[2] == "CDS":
                        g[p[0]].add((int(p[3]) - 1, int(p[4]), -1 if p[6] == "-" else 1))
                        t = re.search(r"transl_table=(\d+)", p[8])
                        tt[p[0]][t.group(1) if t else "NA"] += 1
            cache[key] = (g, tt)
        g, tt = cache[key]
        sid = m["annot_seqid"]
        tabs = set(tt[sid]) - {"NA"}
        if tabs - {"11"}:
            tt_bad.add(acc)
            continue
        genes[acc] = g[sid]
        info[acc] = m
    # a genome with any non-11 sequence is dropped entirely
    bad_files = {man[a]["genome_file"] for a in tt_bad}
    for a in list(genes):
        if info[a]["genome_file"] in bad_files:
            del genes[a], info[a]
    return genes, info, sorted(bad_files)


def local_genes(gs_sorted, starts, a, b):
    lo = bisect.bisect_left(starts, a - 100000)
    hi = bisect.bisect_left(starts, b)
    return [(s - a, e - a, st) for (s, e, st) in gs_sorted[lo:hi] if e > a]


def read_fasta_gz(fn, keep=None):
    op = gzip.open if fn.endswith(".gz") else open
    name, buf = None, []
    with op(fn, "rt") as f:
        for line in f:
            if line[0] == ">":
                if name is not None and (keep is None or name in keep):
                    yield name, "".join(buf)
                name, buf = line[1:].split()[0], []
            elif keep is None or name in keep:
                buf.append(line.strip())
    if name is not None and (keep is None or name in keep):
        yield name, "".join(buf)


def build_gsa(genes, info):
    out = os.path.join(CC.D, "gsa")
    os.makedirs(out, exist_ok=True)
    os.makedirs(CC.CONTIGS, exist_ok=True)
    idx = {a: (sorted(g), [x[0] for x in sorted(g)]) for a, g in genes.items()}
    rows, n_all, n_inel = defaultdict(list), Counter(), Counter()
    with gzip.open(f"{GSA}/gsa_mapping.tsv.gz", "rt") as f:
        for line in f:
            if line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            a, b = int(p[5]) - 1, int(p[6])
            s = stratum(b - a)
            n_all[s] += 1
            if p[3] in genes:
                rows[s].append((p[0], p[3], a, b))
            else:
                n_inel[s] += 1
    rng = random.Random(1)
    sel = {}
    for s in [x[2] for x in STRATA]:
        v = sorted(rows[s])
        if s in GSA_CAPS and len(v) > GSA_CAPS[s]:
            v = rng.sample(v, GSA_CAPS[s])
        for r in v:
            sel[r[0]] = r
    frags = {}
    with open(CC.contigs_fa("gsa"), "w") as fo:
        for name, seq in read_fasta_gz(f"{GSA}/anonymous_gsa.fasta.gz", keep=set(sel)):
            _, acc, a, b = sel[name]
            assert len(seq) == b - a
            gl, st = idx[acc]
            frags[name] = dict(name=name, gname=name, contig=name, f0=0, f1=b - a, genome=info[acc]["genome_file"],
                               acc=acc, src=(a, b, 1), genes=local_genes(gl, st, a, b), ign=[])
            fo.write(f">{name}\n{seq}\n")
    fr = [frags[n] for n in sorted(frags)]
    CC.save_frags("gsa", fr)
    log = dict(n_contigs_sample0=dict(n_all), excluded_not_eligible=dict(n_inel),
               eligible=dict({s: len(rows[s]) for s in rows}), selected=dict(Counter(stratum(f["f1"]) for f in fr)),
               genomes=len({f["genome"] for f in fr}), caps=GSA_CAPS, seed=1)
    json.dump(log, open(f"{out}/build_log.json", "w"), indent=1)
    print("GSA", json.dumps(log), flush=True)


COMP = str.maketrans("ACGTN", "TGCAN")
STOPS = {"TAA", "TAG", "TGA"}
CS_RE = re.compile(r"(:\d+|\*[a-z]{2}|[+-][a-z]+)")


def parse_paf(fn):
    by = defaultdict(list)
    with open(fn) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            tags = {t[:2]: t[5:] for t in p[12:]}
            by[p[0]].append(dict(qlen=int(p[1]), qs=int(p[2]), qe=int(p[3]), strand=p[4], t=p[5], tlen=int(p[6]),
                                 ts=int(p[7]), te=int(p[8]), nmatch=int(p[9]), blen=int(p[10]), mapq=int(p[11]),
                                 tp=tags.get("tp"), AS=int(tags.get("AS", 0)), cs=tags.get("cs", "")))
    return by


def lift_tables(h):
    """Walk cs in target order; return (blocks [(t0, q0, n)], sorted indel t-positions, sorted mismatch t-positions).

    q is in the reverse-complement query frame for strand '-'.
    """
    t = h["ts"]
    q = h["qs"] if h["strand"] == "+" else h["qlen"] - h["qe"]
    blocks, indel, mm = [], [], []
    for op in CS_RE.findall(h["cs"]):
        c = op[0]
        if c == ":":
            n = int(op[1:])
            blocks.append((t, q, n)); t += n; q += n
        elif c == "*":
            blocks.append((t, q, 1)); mm.append(t); t += 1; q += 1
        elif c == "+":  # insertion in query
            indel.append(t); q += len(op) - 1
        else:  # deletion from query
            n = len(op) - 1
            indel.extend(range(t, t + n)); t += n
    return blocks, indel, mm


def build_megahit(genes, info):
    out = os.path.join(CC.D, "megahit")
    os.makedirs(CC.CONTIGS, exist_ok=True)
    # placement filter + pass-2 cs alignments come from gt_03b_megahit_align.py
    sel = json.load(gzip.open(f"{out}/keep.json.gz", "rt"))
    p2 = parse_paf(f"{MH_WORK}/pass2.paf")
    keep = {}
    for name in sel:
        h = [x for x in p2[name] if x["tp"] == "P"][0]
        keep[name] = (h, h["t"].split("|", 1)[1])
    idx = {a: (sorted(g), [x[0] for x in sorted(g)]) for a, g in genes.items()}
    cseq = dict(read_fasta_gz(f"{MH_WORK}/sub.fa", keep=set(keep)))
    frags = []
    ngen = Counter()
    for name in sorted(keep):
        h, acc = keep[name]
        L = h["qlen"]
        blocks, indel, mm = lift_tables(h)
        bt = [b[0] for b in blocks]
        # q-frame aligned span (rc frame for '-')
        qa = h["qs"] if h["strand"] == "+" else L - h["qe"]
        qb = h["qe"] if h["strand"] == "+" else L - h["qs"]
        clip_lo, clip_hi = qa, L - qb  # clipped bases at the low / high end of the q-frame

        def t2q(x):
            if x < h["ts"]:
                return qa - (h["ts"] - x)
            if x >= h["te"]:
                return qb + (x - h["te"])
            i = bisect.bisect_right(bt, x) - 1
            t0, q0, n = blocks[i]
            return q0 + (x - t0) if x < t0 + n else None

        gl, stt = idx[acc]
        cand = local_genes(gl, stt, h["ts"] - 0, h["te"])  # relative to ts
        # also genes overlapping the contig through clipped / extrapolated ends
        cand = [(s + h["ts"], e + h["ts"], sd) for s, e, sd in cand]
        loc, ign = [], []
        cs_ = cseq[name].upper()
        rcs_ = None
        for s, e, sd in cand:
            bad = None
            i0, i1 = bisect.bisect_left(indel, s), bisect.bisect_left(indel, e)
            m0, m1 = bisect.bisect_left(mm, s), bisect.bisect_left(mm, e)
            if i1 > i0:
                bad = "indel"
            elif m1 > m0:
                cod = [s, s + 1, s + 2, e - 3, e - 2, e - 1]
                if any(mm[j] in cod for j in range(m0, m1)):
                    bad = "codon_snp"
            if bad is None and ((s < h["ts"] and clip_lo > 0) or (e > h["te"] and clip_hi > 0)):
                bad = "clipped_end"
            qs_, qe_ = t2q(s), t2q(e - 1)
            if qs_ is None or qe_ is None:
                bad = True
                qs_ = qs_ if qs_ is not None else t2q(max(s, h["ts"]))
                qe_ = qe_ if qe_ is not None else t2q(min(e, h["te"]) - 1)
                if qs_ is None or qe_ is None:
                    continue
            qe_ += 1
            if h["strand"] == "+":
                g = (qs_, qe_, sd)
            else:
                g = (L - qe_, L - qs_, -sd)
            if min(g[1], L) - max(g[0], 0) <= 0:
                continue
            if bad is None and m1 > m0:  # substitutions inside: is the ORF still open on the contig?
                if g[2] == 1:
                    sq, a0, b0 = cs_, g[0], g[1]
                else:
                    rcs_ = rcs_ or cs_.translate(COMP)[::-1]
                    sq, a0, b0 = rcs_, L - g[1], L - g[0]
                p = a0 if a0 >= 0 else a0 + 3 * ((-a0 + 2) // 3)
                while p + 3 <= min(b0 - 3, L):
                    if sq[p:p + 3] in STOPS:
                        bad = "internal_stop"
                        break
                    p += 3
            if bad is None and min(g[1], L) - max(g[0], 0) < 0:
                continue
            (ign if bad else loc).append(g)
            ngen[bad or ("ok_with_snps" if m1 > m0 else "ok_identical")] += 1
        frags.append(dict(name=name, gname=name, contig=name, f0=0, f1=L, genome=info[acc]["genome_file"], acc=acc,
                          src=(h["ts"], h["te"], 1 if h["strand"] == "+" else -1), genes=loc + ign, ign=ign,
                          identity=h["nmatch"] / h["blen"]))
    with open(CC.contigs_fa("megahit"), "w") as fo:
        kept = {f["name"] for f in frags}
        for name, seq in read_fasta_gz(f"{MH_WORK}/sub.fa", keep=kept):
            fo.write(f">{name}\n{seq}\n")
    CC.save_frags("megahit", frags)
    tab = json.load(open(f"{out}/filter_log.json"))
    log = dict(filter=tab, genes_lifted=dict(ngen), selected=dict(Counter(stratum(f["f1"]) for f in frags)),
               genomes=len({f["genome"] for f in frags}))
    json.dump(log, open(f"{out}/build_log.json", "w"), indent=1)
    print("MEGAHIT", json.dumps(log), flush=True)


def main():
    genes, info, bad = eligible()
    json.dump(dict(n_eligible_seqs=len(genes), n_eligible_genomes=len({m["genome_file"] for m in info.values()}),
                   excluded_non_table11_genomes=bad,
                   sources=dict(Counter(m["source"] for m in info.values()))),
              open(os.path.join(CC.D, "annotation", "eligible.json"), "w"), indent=1)
    what = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gsa", "megahit"]
    if "gsa" in what:
        build_gsa(genes, info)
    if "megahit" in what:
        build_megahit(genes, info)


if __name__ == "__main__":
    main()
