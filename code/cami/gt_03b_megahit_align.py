"""Ground truth, step 3b: placement filter for MEGAHIT contigs on their source genomes.

Reads pass1.paf (minimap2 -x asm5 -c -N 5 -I 1G --split-prefix against all 977 CAMI marine genomes, run beforehand).
Keeps contigs with one primary alignment, mapq >= 30, no secondary with AS >= 0.98 x primary, an eligible target,
>= 90% aligned with clipped ends <= 100 bp and >= 99% identity; pass 2 re-aligns them with --cs to their own genome
and requires the same target. Writes data/cami/megahit/{keep.json.gz,filter_log.json}, work/megahit/pass2.paf.
"""
import importlib.util, json, os, subprocess, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cami_common as CC  # noqa: E402

D = os.path.join(CC.WORK, "megahit")              # sub.fa, pass1.paf, pass2.paf (git-ignored)
OUTD = os.path.join(CC.D, "megahit")              # filter_log.json (tracked), keep.json.gz (git-ignored: *.gz)
MM2 = os.environ.get("MINIMAP2", "minimap2")      # the study used the static minimap2 2.28-r1209 release binary
spec = importlib.util.spec_from_file_location("bgt", os.path.join(HERE, "gt_03_build_gt.py"))
bgt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bgt)


def main():
    genes, info, _bad = bgt.eligible()
    paf = bgt.parse_paf(f"{D}/pass1.paf")
    qlens = {n: len(s) for n, s in bgt.read_fasta_gz(f"{D}/sub.fa")}
    stats, keep = Counter(), {}
    for name, L in qlens.items():
        hs = paf.get(name, [])
        prim = [h for h in hs if h["tp"] == "P"]
        sec = [h for h in hs if h["tp"] == "S"]
        st = bgt.stratum(L)
        if not prim:
            stats[(st, "unaligned")] += 1; continue
        if len(prim) > 1:
            stats[(st, "chimeric_or_supplementary")] += 1; continue
        h = prim[0]
        acc = h["t"].split("|", 1)[1]
        if acc not in genes:
            stats[(st, "target_not_eligible")] += 1; continue
        if h["mapq"] < 30 or any(s["AS"] >= 0.98 * h["AS"] for s in sec):
            stats[(st, "ambiguous")] += 1; continue
        if h["qs"] > 100 or L - h["qe"] > 100 or (h["qe"] - h["qs"]) < 0.90 * L:
            stats[(st, "clipped")] += 1; continue
        if h["nmatch"] / h["blen"] < 0.99:
            stats[(st, "low_identity")] += 1; continue
        keep[name] = dict(t=h["t"], ts=h["ts"], te=h["te"], strand=h["strand"])
    # pass 2: per genome file
    by_file = defaultdict(list)
    for n, k in keep.items():
        by_file[k["t"].split("|", 1)[0]].append(n)
    tmp = os.path.join(CC.WORK, "tmp", "p2")
    os.makedirs(tmp, exist_ok=True)
    need = set(keep)
    seqs = dict(bgt.read_fasta_gz(f"{D}/sub.fa", keep=need))
    gen_dir = os.path.join(CC.RAW, "simulation_short_read", "genomes")
    out = open(f"{D}/pass2.paf", "w")
    for i, (gf, names) in enumerate(sorted(by_file.items())):
        ref = f"{tmp}/ref.fa"
        with open(ref, "w") as fo, open(f"{gen_dir}/{gf}.fasta") as fi:
            for line in fi:
                fo.write(f">{gf}|{line[1:].split()[0]}\n" if line[0] == ">" else line)
        q = f"{tmp}/q.fa"
        with open(q, "w") as fo:
            for n in names:
                fo.write(f">{n}\n{seqs[n]}\n")
        r = subprocess.run([MM2, "-x", "asm5", "-c", "--cs", "-t", "6", ref, q], capture_output=True, text=True,
                           check=True)
        out.write(r.stdout)
        if i % 50 == 0:
            print(i, len(by_file), flush=True)
    out.close()
    p2 = bgt.parse_paf(f"{D}/pass2.paf")
    final = {}
    for n, k in keep.items():
        prim = [h for h in p2.get(n, []) if h["tp"] == "P"]
        st = bgt.stratum(qlens[n])
        if len(prim) != 1 or prim[0]["t"] != k["t"] or prim[0]["strand"] != k["strand"] or \
                min(prim[0]["te"], k["te"]) - max(prim[0]["ts"], k["ts"]) <= 0:
            stats[(st, "pass2_mismatch")] += 1
            continue
        stats[(st, "kept")] += 1
        final[n] = k
    os.makedirs(OUTD, exist_ok=True)
    import gzip
    with gzip.open(f"{OUTD}/keep.json.gz", "wt") as fo:
        json.dump(final, fo)
    tab = defaultdict(dict)
    for (s, k), v in stats.items():
        tab[s][k] = v
    json.dump(tab, open(f"{OUTD}/filter_log.json", "w"), indent=1)
    print(json.dumps(tab, indent=1))


if __name__ == "__main__":
    main()
