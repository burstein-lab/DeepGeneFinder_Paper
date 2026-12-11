#!/usr/bin/env python
"""Look up the NCBI lineage of each genome genus: the producer of data/species_out/taxonomy_cache.json.

The genus is the first underscore-delimited token of a FASTA file name; it is searched by name within Bacteria and
Archaea (NCBI E-utilities), as many genus names also exist outside them. The cache is resumable: genera already in
--out are kept. The committed cache (the paper's input) was built partly by other lookups and NCBI revises its
taxonomy, so a rebuild from scratch can differ.

    python code/producers/lookup_taxonomy.py                        # add missing genera to the committed file
    python code/producers/lookup_taxonomy.py --out /tmp/tax.json    # rebuild from scratch (network, ~10 min)
    python code/producers/lookup_taxonomy.py DIR [DIR ...]          # the genera of other genome directories

Env: NCBI_EMAIL and NCBI_API_KEY (both optional). Network only, no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/
import paths  # noqa: E402

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SCOPE = '("Bacteria"[Subtree] OR "Archaea"[Subtree])'
FASTA_SUFFIXES = (".fasta", ".fa", ".fna", ".fas")
API_KEY = os.environ.get("NCBI_API_KEY", "")
PAUSE = 0.12 if API_KEY else 0.4  # seconds between requests: under NCBI's 10 / 3 requests per second


def request(endpoint: str, params: dict, tries: int = 5) -> str:
    q = dict(params, tool="dgf_paper_taxonomy")
    if os.environ.get("NCBI_EMAIL"):
        q["email"] = os.environ["NCBI_EMAIL"]
    if API_KEY:
        q["api_key"] = API_KEY
    url = BASE + endpoint + "?" + urllib.parse.urlencode(q)
    last = None
    for i in range(tries):
        try:
            time.sleep(PAUSE)
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode()
        except Exception as e:  # network errors: back off and retry
            last = e
            time.sleep(1.5 * (i + 1))
    raise last


def parse_taxon(el: ET.Element) -> dict:
    """The taxon's own name / rank / taxid and the genus .. phylum names of its lineage."""
    ranks = {}
    lineage = el.find("LineageEx")
    if lineage is not None:
        for t in lineage.findall("Taxon"):
            if t.findtext("Rank"):
                ranks[t.findtext("Rank")] = t.findtext("ScientificName")
    if el.findtext("Rank"):
        ranks[el.findtext("Rank")] = el.findtext("ScientificName")
    out = {"taxid": el.findtext("TaxId"), "scientific_name": el.findtext("ScientificName"), "rank": el.findtext("Rank")}
    out.update({r: ranks.get(r) for r in ("genus", "family", "order", "class", "phylum")})
    out["superkingdom"] = ranks.get("superkingdom") or ranks.get("domain")
    return out


def esearch(genus: str) -> str | None:
    root = ET.fromstring(request("esearch.fcgi", {"db": "taxonomy", "retmax": "1",
                                                  "term": f'"{genus.capitalize()}"[Scientific Name] AND {SCOPE}'}))
    return root.findtext("IdList/Id")


def efetch(taxid: str) -> dict | None:
    root = ET.fromstring(request("efetch.fcgi", {"db": "taxonomy", "id": taxid, "retmode": "xml"}))
    el = root.find("Taxon")
    return parse_taxon(el) if el is not None else None


def genera_of(dirs: list[str]) -> list[str]:
    out = set()
    for d in dirs:
        if not os.path.isdir(d):
            sys.exit(f"not a directory: {d}")
        for f in os.listdir(d):
            stem = f[:-3] if f.endswith(".gz") else f
            if stem.endswith(FASTA_SUFFIXES):
                out.add(stem.split("_")[0].lower())
    return sorted(out)


def save(cache: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(cache, fh, indent=1)
    os.replace(path + ".tmp", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dirs", nargs="*", default=[paths.EVAL_V3, paths.TUNE_DIR],
                    help="genome directories (default: $DGF_EVAL_V3 $DGF_TUNE_DIR)")
    ap.add_argument("--out", default=os.path.join(paths.outdir(), "taxonomy_cache.json"),
                    help="the cache to extend or create (default: %(default)s)")
    args = ap.parse_args()

    genera = genera_of(args.dirs)
    cache = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            cache = json.load(fh)
    for k in ("genus", "esearch", "taxid"):
        cache.setdefault(k, {})
    todo = [g for g in genera if g not in cache["genus"]]
    print(f"{len(genera)} genera, {len(todo)} to look up", file=sys.stderr)
    for i, g in enumerate(todo, 1):
        taxid = esearch(g)
        cache["esearch"][g] = taxid
        p = None
        if taxid:
            p = cache["taxid"].get(taxid) or efetch(taxid)
            if p:
                cache["taxid"][taxid] = p
        if p:
            cache["genus"][g] = {"genus_name": p.get("genus") or p.get("scientific_name"), "family": p.get("family"),
                                 "phylum": p.get("phylum"), "order": p.get("order"), "class": p.get("class"),
                                 "superkingdom": p.get("superkingdom"), "taxid": taxid, "via": "esearch"}
        else:
            cache["genus"][g] = {"genus_name": g.capitalize(), "family": None, "phylum": None, "taxid": taxid,
                                 "via": "unresolved"}
        if i % 20 == 0:
            save(cache, args.out)
            print(f"  {i}/{len(todo)}", file=sys.stderr)
    save(cache, args.out)
    missing = [g for g in genera if not cache["genus"][g].get("phylum")]
    print(f"wrote {args.out}: {len(cache['genus'])} genera; without a phylum: {', '.join(missing) or 'none'}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
