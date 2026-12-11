# Ground truth, step 1b: overlap of the annotated CAMI II genomes with DGF's training genomes (paths via cami_common).
"""Overlap of the CAMI II marine annotated genomes with DGF's training genomes (all 685 ncbi_train_v3 accessions).

Checked at assembly level (same GCA/GCF number, ignoring prefix and version) and species level (NCBI species taxid).
Writes data/cami/annotation/training_overlap.json.
"""
import json, re, time, urllib.request, urllib.parse

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cami_common as CC  # noqa: E402
EU = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def get(url):
    for i in range(6):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception as e:  # noqa
            last = e
            time.sleep(3 + 3 * i)
    raise last


def num(acc):
    return re.sub(r"^GC[AF]_", "", acc).split(".")[0]


def main():
    # copied from ncbi_train_v3/download_config.json
    train = [x.strip() for x in open(os.path.join(CC.D, "annotation", "train_catalogue_ncbi_train_v3.txt"))
             if x.strip() and not x.startswith("#")]
    sp = {}
    for i in range(0, len(train), 80):
        b = train[i:i + 80]
        term = " OR ".join(f"{a}[Assembly Accession]" for a in b)
        ids = json.loads(get(f"{EU}/esearch.fcgi?db=assembly&retmode=json&retmax=500&term=" +
                             urllib.parse.quote(term)))["esearchresult"]["idlist"]
        time.sleep(0.4)
        r = json.loads(get(f"{EU}/esummary.fcgi?db=assembly&retmode=json&id={','.join(ids)}"))["result"]
        for u in r["uids"]:
            sp[r[u]["assemblyaccession"]] = r[u]["speciestaxid"]
        time.sleep(0.4)
    train_num = {num(a) for a in train}
    train_sp = set(sp.values())
    man = json.load(open(os.path.join(CC.D, "annotation", "manifest.json")))
    out = {}
    for acc, m in man.items():
        g = m["genome_file"]
        a = m["assembly"].split("_")[0] + "_" + m["assembly"].split("_")[1]
        out[g] = dict(assembly=a, species_taxid=m["species_taxid"], species=m["species"],
                      assembly_same=num(a) in train_num, species_same=m["species_taxid"] in train_sp)
    json.dump(dict(n_train_catalogue=len(train), n_train_species_resolved=len(sp), genomes=out),
              open(os.path.join(CC.D, "annotation", "training_overlap.json"), "w"), indent=1)
    print("genomes", len(out), "assembly overlap", sum(v["assembly_same"] for v in out.values()),
          "species overlap", sum(v["species_same"] for v in out.values()), "resolved", len(sp))


if __name__ == "__main__":
    main()
