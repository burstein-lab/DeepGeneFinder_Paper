"""Ground truth, step 1: match each CAMI II marine source sequence to an identical NCBI-annotated sequence.

Links each nuccore accession to its assemblies (elink, esummary) and downloads their GFF and FASTA (RefSeq preferred,
GenBank fallback); only exact sequence matches (md5 of the upper-cased sequence) are used.
Writes data/cami/annotation/manifest.json ({cami_accession: {genome_file, assembly, source, annot_seqid, n_cds,
species_taxid, taxid, species, gff}}) and unmatched.json (accessions without an identical sequence; excluded).
"""
import glob, gzip, hashlib, json, os, sys, time, urllib.request, urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cami_common as CC  # noqa: E402

GEN = os.path.join(CC.RAW, "simulation_short_read", "genomes")   # fetch_cami.sh --genomes
OUT = os.path.join(CC.D, "annotation")                           # small derived JSONs (cached in git)
ASM = os.path.join(CC.WORK, "asm")                               # NCBI downloads (git-ignored)
os.makedirs(ASM, exist_ok=True)
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # noqa
            last = e
            time.sleep(2 + 3 * i)
    raise last


def read_fasta(fn, opener=open):
    seqs, name, buf = {}, None, []
    with opener(fn, "rt") as f:
        for line in f:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


def md5(s):
    return hashlib.md5(s.upper().encode()).hexdigest()


def main():
    files = sorted(glob.glob(f"{GEN}/*_genomic.fasta"))
    cami = {}  # acc -> (file, md5, len)
    for fn in files:
        for acc, s in read_fasta(fn).items():
            cami[acc] = (os.path.basename(fn), md5(s), len(s))
    print("CAMI NCBI-genome sequences", len(cami), "files", len(files), flush=True)
    # elink nuccore -> assembly, per accession
    link_p = f"{OUT}/elink.json"
    links = json.load(open(link_p)) if os.path.exists(link_p) else {}
    todo = [a for a in cami if a not in links]
    for i in range(0, len(todo), 50):
        b = todo[i:i + 50]
        q = "&".join("id=" + urllib.parse.quote(a) for a in b)
        d = json.loads(get(f"{EU}/elink.fcgi?dbfrom=nuccore&db=assembly&retmode=json&{q}"))
        # linksets come back in input order, one per id
        for a, ls in zip(b, d["linksets"]):
            links[a] = [u for x in ls.get("linksetdbs", []) if x["linkname"] == "nuccore_assembly" for u in x["links"]]
        time.sleep(0.4)
        json.dump(links, open(link_p, "w"))
    uids = sorted({u for v in links.values() for u in v})
    sum_p = f"{OUT}/asm_summary.json"
    summ = json.load(open(sum_p)) if os.path.exists(sum_p) else {}
    todo = [u for u in uids if u not in summ]
    for i in range(0, len(todo), 100):
        b = todo[i:i + 100]
        d = json.loads(get(f"{EU}/esummary.fcgi?db=assembly&retmode=json&id={','.join(b)}"))["result"]
        for u in b:
            r = d.get(u, {})
            summ[u] = {k: r.get(k) for k in ("assemblyaccession", "speciestaxid", "taxid", "speciesname",
                                              "ftppath_refseq", "ftppath_genbank", "assemblystatus", "organism")}
        time.sleep(0.4)
        json.dump(summ, open(sum_p, "w"))
    print("assemblies", len(summ), flush=True)
    # download per assembly: RefSeq and GenBank (6 parallel fetches)
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for u, r in summ.items():
        for src, key in (("RefSeq", "ftppath_refseq"), ("GenBank", "ftppath_genbank")):
            if r.get(key):
                jobs.append((u, src, r[key]))

    def fetch(job):
        u, src, ftp = job
        base = ftp.replace("ftp://", "https://")
        nm = base.rstrip("/").split("/")[-1]
        d = f"{ASM}/{nm}"
        os.makedirs(d, exist_ok=True)
        for suf in ("_genomic.gff.gz", "_genomic.fna.gz"):
            p = f"{d}/{nm}{suf}"
            if not os.path.exists(p):
                try:
                    data = get(f"{base}/{nm}{suf}", tries=3)
                    open(p + ".tmp", "wb").write(data)
                    os.replace(p + ".tmp", p)
                except Exception as e:  # noqa
                    print("missing", nm, suf, e, flush=True)
                    return None
        return (u, src, nm, d)

    with ThreadPoolExecutor(6) as ex:
        got = [g for g in ex.map(fetch, jobs) if g]
    print("downloaded", len(got), "of", len(jobs), flush=True)
    by_md5 = {}  # md5 -> list of candidate annotated sequences
    for u, src, nm, d in got:
        gff = f"{d}/{nm}_genomic.gff.gz"
        ncds = {}
        with gzip.open(gff, "rt") as f:
            for line in f:
                if line[0] != "#":
                    p = line.split("\t", 3)
                    if len(p) > 2 and p[2] == "CDS":
                        ncds[p[0]] = ncds.get(p[0], 0) + 1
        for sid, s in read_fasta(f"{d}/{nm}_genomic.fna.gz", gzip.open).items():
            by_md5.setdefault(md5(s), []).append(dict(source=src, assembly=nm, seqid=sid, gff=gff, uid=u,
                                                      n_cds=ncds.get(sid, 0)))
    man, unmatched = {}, {}
    for acc, (fn, h, n) in cami.items():
        cands = [c for c in by_md5.get(h, []) if c["n_cds"] > 0]
        cands.sort(key=lambda c: (c["source"] != "RefSeq", c["seqid"] != acc))
        if not cands:
            unmatched[acc] = dict(genome_file=fn, length=n, linked=links.get(acc, []),
                                  reason="no identical annotated sequence" if h in by_md5 else "no identical sequence")
            continue
        c = cands[0]
        r = summ[c["uid"]]
        man[acc] = dict(genome_file=fn, length=n, assembly=c["assembly"], source=c["source"], annot_seqid=c["seqid"],
                        n_cds=c["n_cds"], gff=os.path.relpath(c["gff"], CC.PAPER_ROOT), species_taxid=r["speciestaxid"], taxid=r["taxid"],
                        species=r["speciesname"])
    json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
    json.dump(unmatched, open(f"{OUT}/unmatched.json", "w"), indent=1)
    from collections import Counter
    print("matched", len(man), Counter(v["source"] for v in man.values()), "unmatched", len(unmatched),
          Counter(v["reason"] for v in unmatched.values()), flush=True)


if __name__ == "__main__":
    main()
