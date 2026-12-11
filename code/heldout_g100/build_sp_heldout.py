#!/usr/bin/env python
"""Build the Swiss-Prot start-site reference of the 100-genome held-out set (Table 1).

Per genome: tblastn the species' reviewed Swiss-Prot proteins against it and keep full-length hits >= 98% identical
whose ORF is translation-verified and enumerated by gene_finder, one start per stop; writes one CDS GFF per genome.
DGF_TAXIDS (required): the batch to build, name<TAB>taxid<TAB>species_taxid per line (code/REPRODUCE_G100.md step 3).

    DGF_TAXIDS=code/heldout_g100/taxids_g100.tsv python code/heldout_g100/build_sp_heldout.py --workers 8 --threads 4
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
import gene_finder.preprocess.candidate_windows as _cw  # noqa: E402
from gene_finder.preprocess.candidate_windows import genome_candidates  # noqa: E402
from gene_finder.preprocess.fasta import read_fasta  # noqa: E402

# DGF_FORCE_CPU_ORF=1: enumerate ORFs on the CPU even if CuPy imports (to run beside a GPU job)
if os.environ.get("DGF_FORCE_CPU_ORF"):
    import numpy as _np  # noqa: E402
    from gene_finder.preprocess.find_orf_cpu import ORFFinder as _CPUORF  # noqa: E402

    def _cpu_enumerate(seq, min_len=_cw.MINLEN):
        res = _CPUORF(min_len=min_len).find(seq)
        out = []
        for strand, sr in ((1, res.forward), (-1, res.reverse)):
            st = _np.asarray(sr.starts.get() if hasattr(sr.starts, "get") else sr.starts)
            sp = _np.asarray(sr.stops.get() if hasattr(sr.stops, "get") else sr.stops)
            out.extend((int(a), int(b), strand) for a, b in zip(st, sp))
        return out

    _cw.enumerate_candidates = _cpu_enumerate  # genome_candidates (same module) picks this up

HERE = os.path.dirname(os.path.abspath(__file__))
# defaults: this directory; the caches are keyed by genome name, so use a fresh DGF_SP_CACHE per genome set
GEN = os.environ.get("DGF_EVAL_DIR", os.path.join(HERE, "genomes100"))
_CACHE = os.environ.get("DGF_SP_CACHE", HERE)
FAA = os.path.join(_CACHE, "sp_faa")
DB = os.path.join(_CACHE, "sp_db")
TB = os.path.join(_CACHE, "sp_tblastn")
GFF = os.environ.get("DGF_SPGFF", os.path.join(HERE, "sp_gff"))
for d in (FAA, DB, TB, GFF):
    os.makedirs(d, exist_ok=True)

COMP = str.maketrans("ACGTN", "TGCAN")
_BASES = "TCAG"
_AA11 = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_CODON2AA = {b1 + b2 + b3: _AA11[i * 16 + j * 4 + k]
             for i, b1 in enumerate(_BASES) for j, b2 in enumerate(_BASES) for k, b3 in enumerate(_BASES)}


def revcomp(s):
    return s.translate(COMP)[::-1]


def translate11(dna):
    return "".join(_CODON2AA.get(dna[i:i + 3], "X") for i in range(0, len(dna) - 2, 3))


def cand_protein(seq, a, b, strand):
    coding = seq[a:b - 3] if strand == 1 else revcomp(seq[a + 3:b])
    p = translate11(coding)
    return ("M" + p[1:]) if p else p


def identity(p, q):
    return 0.0 if (len(p) != len(q) or not q) else sum(x == y for x, y in zip(p, q)) / len(q)


def parse_faa_lengths(path):
    out, pid, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if pid is not None:
                    out[pid] = "".join(buf)
                pid, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if pid is not None:
        out[pid] = "".join(buf)
    return {k: len(v) for k, v in out.items()}, {k: v for k, v in out.items()}


def best_hits(tsv):
    best = {}
    with open(tsv) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 15:
                continue
            q, pident = f[0], float(f[2])
            qstart, qend = int(f[6]), int(f[7])
            sstart, send = int(f[8]), int(f[9])
            bits, qlen, sframe, sseqid = float(f[11]), int(f[12]), int(f[14]), f[1]
            if pident < 98.0 or qstart != 1 or qend != qlen:
                continue
            if q not in best or bits > best[q][0]:
                best[q] = (bits, sseqid, sstart, send, sframe, qlen, pident)
    return best


def blast_to_orf(sstart, send, sframe):
    if sframe > 0:
        return sstart - 1, send + 3, 1
    return send - 4, sstart, -1


def acc_of(sseqid, keys):
    for tok in sseqid.split("|"):
        if tok in keys:
            return tok
    t = sseqid.strip("|").split("|")[-1]
    return t if t in keys else None


def species_taxid(taxid, cache):
    """Resolve the species-rank taxid via UniProt taxonomy (so we pull all strains' reviewed set)."""
    if taxid in cache:
        return cache[taxid]
    sp = taxid
    try:
        url = f"https://rest.uniprot.org/taxonomy/{taxid}.json"
        with urllib.request.urlopen(url, timeout=60) as r:
            d = json.load(r)
        if d.get("rank") == "species":
            sp = str(taxid)
        else:
            for anc in d.get("lineage", []):
                if anc.get("rank") == "species":
                    sp = str(anc.get("taxonId"))
                    break
    except Exception:
        pass
    cache[taxid] = sp
    return sp


def _next_link(header):
    for part in (header or "").split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def download_reviewed(sp_taxid, out_faa):
    """Download a species' reviewed UniProtKB proteins (paginated search, following the Link: rel=next cursor)."""
    if os.path.exists(out_faa) and os.path.getsize(out_faa) > 0:
        return
    q = urllib.parse.quote(f"reviewed:true AND taxonomy_id:{sp_taxid}")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=fasta&size=500"
    tmp = out_faa + ".tmp"
    with open(tmp, "wb") as w:
        while url:
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(url, timeout=300) as r:
                        w.write(r.read())
                        nxt = _next_link(r.headers.get("Link", ""))
                    break
                except Exception:
                    if attempt == 3:
                        raise
            url = nxt
    os.replace(tmp, out_faa)


def build_one(name, taxid, sp_taxid, threads):
    fa = os.path.join(GEN, f"{name}.fasta")
    faa = os.path.join(FAA, f"{name}.faa")
    tsv = os.path.join(TB, f"{name}.tsv")
    db = os.path.join(DB, name)
    ogff = os.path.join(GFF, f"{name}.gff")
    try:
        download_reviewed(sp_taxid, faa)
    except Exception as e:
        return {"name": name, "error": f"download: {e}", "accepted": 0}
    nq = sum(1 for l in open(faa) if l.startswith(">")) if os.path.exists(faa) else 0
    if nq == 0:
        open(ogff, "w").write("##gff-version 3\n")
        return {"name": name, "reviewed": 0, "accepted": 0}
    if not (os.path.exists(tsv) and os.path.getsize(tsv) > 0):
        if not os.path.exists(db + ".nsq"):
            subprocess.run(["makeblastdb", "-in", fa, "-dbtype", "nucl", "-out", db, "-parse_seqids"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) \
                or subprocess.run(["makeblastdb", "-in", fa, "-dbtype", "nucl", "-out", db],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["tblastn", "-query", faa, "-db", db, "-db_gencode", "11", "-evalue", "1e-10",
                        "-seg", "no", "-num_threads", str(threads), "-max_target_seqs", "5", "-outfmt",
                        "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue "
                        "bitscore qlen slen sframe"], stdout=open(tsv, "w"),
                       stderr=open(tsv + ".err", "w"), check=False)

    contigs = read_fasta(fa)
    qlens, _seqs = parse_faa_lengths(faa)
    hits = best_hits(tsv)
    groups = {}
    for cid, seq in contigs.items():
        cands, _f, _r, _n = genome_candidates(seq)
        g = {}
        for (a, b, s) in cands:
            g.setdefault((s, b if s == 1 else a), set()).add((int(a), int(b), int(s)))
        groups[cid] = g
    keys = set(contigs)
    verified = []
    for q, (bits, sseqid, sstart, send, sframe, qlen, pident) in hits.items():
        cid = acc_of(sseqid, keys)
        if cid is None:
            continue
        seq = contigs[cid]
        a, b, strand = blast_to_orf(sstart, send, sframe)
        if a < 0 or b > len(seq) or (b - a) != 3 * qlen + 3:
            continue
        grp = groups[cid].get((strand, b if strand == 1 else a))
        if not grp or (a, b, strand) not in grp:
            continue
        if identity(cand_protein(seq, a, b, strand), _seqs[q].upper()) < 0.98:
            continue
        verified.append((cid, a, b, strand, len(grp)))
    # de-dup by (contig, stop, strand): keep one true start per gene
    seen, uniq = set(), []
    for cid, a, b, strand, nalt in verified:
        k = (cid, strand, b if strand == 1 else a)
        if k in seen:
            continue
        seen.add(k)
        uniq.append((cid, a, b, strand, nalt))
    with open(ogff, "w") as w:
        w.write("##gff-version 3\n")
        for i, (cid, a, b, strand, nalt) in enumerate(uniq):
            w.write(f"{cid}\tSwissProt\tCDS\t{a + 1}\t{b}\t.\t{'+' if strand == 1 else '-'}\t0\t"
                    f"ID=sp{i};n_alt={nalt}\n")
    return {"name": name, "reviewed": nq, "hits": len(hits), "accepted": len(uniq),
            "multistart": sum(1 for r in uniq if r[4] >= 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    genomes = []
    taxids = os.environ.get("DGF_TAXIDS")
    if not taxids:  # no default: the panel was built in batches
        sys.exit("set DGF_TAXIDS to the batch to build, e.g. " + os.path.join(HERE, "taxids_g100.tsv"))
    for line in open(taxids):
        name, taxid, sptx = line.rstrip("\n").split("\t")
        genomes.append((name, taxid, sptx))
    print(f"{len(genomes)} genomes; resolving species taxids...", flush=True)
    cache = {}
    for name, taxid, sptx in genomes:
        # a row whose species_taxid equals its taxid may hold a strain taxid: resolve the species via UniProt
        if sptx == taxid:
            sptx2 = species_taxid(taxid, cache)
        else:
            sptx2 = sptx
        cache.setdefault("_map", {})[name] = sptx2
    results = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(build_one, n, tx, cache["_map"][n], args.threads): n for n, tx, _ in genomes}
        for fut in cf.as_completed(futs):
            r = fut.result()
            results[r["name"]] = r
            print(f"  {r['name']:45s} reviewed={r.get('reviewed', 0):5d} "
                  f"accepted={r.get('accepted', 0):5d} multistart={r.get('multistart', 0):5d}"
                  f"{'  ERR ' + r['error'] if 'error' in r else ''}", flush=True)
    tot = sum(r.get("accepted", 0) for r in results.values())
    ng = sum(1 for r in results.values() if r.get("accepted", 0) >= 30)
    json.dump(results, open(os.path.join(_CACHE, "sp_summary.json"), "w"), indent=2)
    print(f"\nTOTAL verified starts={tot}  genomes with >=30={ng}  (of {len(genomes)})")


if __name__ == "__main__":
    main()
