#!/usr/bin/env python
"""Extra genus-disjoint candidates below the sp>=20 proxy floor, to fill the code-11 SwissProt panel to 100 genomes.

Rules of select_genus_multi.py, but with a lower proxy floor (DGF_SP_FLOOR, default 8), already-built genomes excluded,
and candidates sorted by their actual species-subtree reviewed-protein count from UniProt (the exact-OX proxy
undercounts multi-strain species). Reads data/heldout_g100/ref/ ($DGF_G100_REF); writes new_candidates.tsv and
taxids_new.tsv. UniProt is queried serially (the API blocks parallel requests).
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import time
import urllib.parse
import urllib.request

W = os.environ.get("DGF_WORK", os.path.join(os.environ.get("DGF_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "DeepGeneFinder")), "work"))   # (code/paths.py) training corpus (fallback only; genus list normally from manifests/)
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("DGF_G100_REF", os.path.normpath(os.path.join(HERE, "..", "..", "data", "heldout_g100", "ref")))
ASM = os.path.join(REF, "asm_refrep.tsv")
OX = os.path.join(REF, "all_ox.txt")
FLOOR = int(os.environ.get("DGF_SP_FLOOR", "8"))
WEIRD = {"sodalis", "buchnera", "wigglesworthia", "blochmannia", "carsonella", "sulcia", "hodgkinia",
         "tremblaya", "nasuia", "zinderia", "portiera", "baumannia", "riesia"}
DROP = {"gillisella_vitis"}


def gs(n):
    t = re.findall(r"[a-z0-9]+", n.lower())
    return (t[0], t[1]) if len(t) > 1 else ((t[0] if t else ""), "")


def sanitize(org):
    toks = re.findall(r"[a-z0-9]+", org.lower())
    drop = {"subsp", "str", "serovar", "pv", "substr", "sp"}
    return "_".join([t for t in toks if t not in drop][:4])


def resolve_species_taxid(taxid, cache):
    if taxid in cache:
        return cache[taxid]
    sp = taxid
    try:
        with urllib.request.urlopen(f"https://rest.uniprot.org/taxonomy/{taxid}.json", timeout=60) as r:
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


def reviewed_count(sp_taxid):
    """Actual reviewed-protein count for the whole species subtree via the search total header."""
    q = urllib.parse.quote(f"reviewed:true AND taxonomy_id:{sp_taxid}")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&format=list&size=0"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=120) as r:
                n = r.headers.get("x-total-results")
                return int(n) if n is not None else 0
        except Exception:
            if attempt == 3:
                return -1
            time.sleep(2)
    return -1


def main():
    counts = collections.Counter()
    for line in open(OX):
        t = line.strip()
        if t:
            counts[t] += 1
    # training genera: the committed manifest, else the train/eval corpus ($DGF_WORK)
    csvp = os.path.normpath(os.path.join(HERE, "..", "..", "manifests", "training_genera.csv"))
    if os.path.exists(csvp):
        import csv as _csv
        excl = {r[0] for i, r in enumerate(_csv.reader(open(csvp))) if i and r}
    else:
        union = set()
        for d in ["ncbi_train_v3", "ncbi_train_v5", "ncbi_train", "ncbi_eval_v3", "ncbi_eval_v5", "ncbi_eval"]:
            union |= {os.path.basename(f)[:-6] for f in glob.glob(f"{W}/{d}/*.fasta")}
        excl = {gs(n)[0] for n in union}

    built_names = {os.path.basename(f)[:-6] for f in glob.glob(os.path.join(HERE, "genomes", "*.fasta"))}
    built_acc = {p["accession"] for p in json.load(open(os.path.join(HERE, "genomes_g100.json")))}
    print(f"training genera: {len(excl)}; already built: {len(built_names)} names / {len(built_acc)} acc", flush=True)

    rows = []
    for line in open(ASM):
        p = line.rstrip("\n").split("\t")
        if len(p) < 8 or p[7] != "bacteria":
            continue
        acc, refcat, taxid, sptx, org, level, ftp, grp = p
        g, s = gs(org)
        if not s or g in WEIRD or g in excl or ftp in ("", "na") or acc in built_acc:
            continue
        proxy = counts.get(taxid, 0) + (counts.get(sptx, 0) if sptx != taxid else 0)
        if proxy < FLOOR:
            continue
        rows.append(dict(acc=acc, refcat=refcat, taxid=taxid, sptx=sptx, org=org, level=level, ftp=ftp, proxy=proxy))

    def qual(r):
        return (0 if r["level"] == "Complete Genome" else (1 if r["level"] == "Chromosome" else 2),
                0 if r["refcat"] == "reference genome" else 1)
    rows.sort(key=lambda r: (-r["proxy"], qual(r)))

    # de-dup by sanitized name; drop names already built
    seen = collections.Counter()
    cand = []
    for r in rows:
        nm = sanitize(r["org"])
        if nm in DROP:
            continue
        base = nm
        if seen[base]:
            nm = f"{base}_{r['acc'].split('_')[1].split('.')[0]}"
        seen[base] += 1
        if nm in built_names:
            continue
        r["name"] = nm
        cand.append(r)
    print(f"new genus-disjoint candidates (proxy>={FLOOR}, not built): {len(cand)}", flush=True)

    # actual species-subtree reviewed counts (serial)
    cache = {}
    for i, r in enumerate(cand):
        sp = r["sptx"] if r["sptx"] != r["taxid"] else resolve_species_taxid(r["taxid"], cache)
        r["species_taxid"] = sp
        r["actual_reviewed"] = reviewed_count(sp)
        time.sleep(0.4)
        if (i + 1) % 10 == 0:
            print(f"  prefetched {i+1}/{len(cand)}", flush=True)

    cand.sort(key=lambda r: (-(r["actual_reviewed"] if r["actual_reviewed"] >= 0 else r["proxy"]), qual(r)))
    with open(os.path.join(HERE, "new_candidates.tsv"), "w") as fh:
        fh.write("#name\taccession\ttaxid\tspecies_taxid\tftp_path\tproxy\tactual_reviewed\torganism\tlevel\n")
        for r in cand:
            fh.write(f"{r['name']}\t{r['acc']}\t{r['taxid']}\t{r['species_taxid']}\t{r['ftp']}\t"
                     f"{r['proxy']}\t{r['actual_reviewed']}\t{r['org']}\t{r['level']}\n")
    with open(os.path.join(HERE, "taxids_new.tsv"), "w") as fh:
        for r in cand:
            fh.write(f"{r['name']}\t{r['taxid']}\t{r['species_taxid']}\n")
    likely = sum(1 for r in cand if r["actual_reviewed"] >= 25)
    print(f"\nwrote {len(cand)} candidates. actual_reviewed>=25 (likely to clear >=20 verified): {likely}")
    print("top 20 by actual reviewed:")
    for r in cand[:20]:
        print(f"  {r['name'][:42]:42s} proxy={r['proxy']:4d} actual_reviewed={r['actual_reviewed']:5d}  {r['level']}")


if __name__ == "__main__":
    main()
