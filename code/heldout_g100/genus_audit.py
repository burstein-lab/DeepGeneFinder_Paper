#!/usr/bin/env python
"""Genus-disjointness audit of the evaluation panels against everything the released model was trained on.

Compares the panels' genera with the table-11 training/eval union (manifests/training_genomes.csv) and with the
table-4/25 training slice (DGF_TABLE4_SLICE_TSV, split=train; FASTAs under DGF_TABLE4_SLICE_DIR/t4, t25).
Writes manifests/training_slice_t4t25.csv and data/heldout_g100/out/genus_audit.json. Needs DGF_REPO; CPU.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/
import dgf_models as M  # noqa: E402

REPO = M.REPO
PAPER_ROOT = M.PAPER_ROOT
TSV = os.environ.get("DGF_TABLE4_SLICE_TSV", os.path.join(REPO, "scripts", "data", "full_table",
                                                          "full_table_genomes.tsv"))
SLICE_DIR = os.environ.get("DGF_TABLE4_SLICE_DIR", os.path.join(REPO, "data", "full_table", "train"))
MAN = os.path.join(PAPER_ROOT, "manifests")
OUT_JSON = os.path.join(PAPER_ROOT, "data", "heldout_g100", "out", "genus_audit.json")
OUT_CSV = os.path.join(MAN, "training_slice_t4t25.csv")


def read_fasta(path):
    recs, name, buf = [], None, []
    for line in open(path):
        if line.startswith(">"):
            if name is not None:
                recs.append((name, "".join(buf).upper()))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if name is not None:
        recs.append((name, "".join(buf).upper()))
    return recs


def describe(path):
    """FASTA-header organism (first record) and the file md5."""
    recs = read_fasta(path)
    head = recs[0][0]
    org = re.split(r",| chromosome| complete| genome| plasmid| contig| scaffold| DNA", head.split(" ", 1)[1])[0].strip()
    return {"file_md5": hashlib.md5(open(path, "rb").read()).hexdigest(), "organism": org}


def genus_of(organism):
    """First genus word of a FASTA-header organism, without 'MAG:', 'Candidatus' or brackets."""
    words = [w.strip("[]") for w in re.sub(r"^MAG( TPA_asm)?:?", "", organism).replace("Candidatus", "").split()]
    return words[0].lower() if words else "?"


def read_csv(name):
    with open(os.path.join(MAN, name)) as f:
        return list(csv.DictReader(f))


def main():
    rows = [ln.rstrip("\n").split("\t") for ln in open(TSV) if ln.strip() and not ln.startswith("#")]
    train = {r[0]: r for r in rows if r[2] == "train"}
    fastas = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(SLICE_DIR, "t*", "*.fna"))}
    missing = sorted(set(train) - set(fastas))
    if missing:
        sys.exit(f"slice FASTAs missing: {len(missing)} (e.g. {missing[:3]})")
    slice_rows = []
    for acc in sorted(train):
        d = describe(fastas[acc])
        slice_rows.append({"accession": acc, "transl_table": train[acc][1], "source": train[acc][3],
                           "genus": genus_of(d["organism"]), "organism": d["organism"], "file_md5": d["file_md5"]})
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(slice_rows[0]))
        w.writeheader()
        w.writerows(slice_rows)

    union = read_csv("training_genomes.csv")
    union_genera = {r["genus"].lower() for r in union}
    slice_genera = {r["genus"] for r in slice_rows}
    genus_panel = read_csv("test_genus_disjoint_100.csv")
    species_panel = read_csv("test_species_100.csv")
    gp_genera = {r["genus"].lower() for r in genus_panel}
    sp_genera = {r["genus"].lower() for r in species_panel}
    res = {
        "union_genomes": len(union), "union_genera": len(union_genera),
        "slice_genomes": len(slice_rows),
        "slice_table4": sum(r["transl_table"] == "4" for r in slice_rows),
        "slice_table25": sum(r["transl_table"] == "25" for r in slice_rows),
        "slice_genera": sorted(slice_genera),
        "genus_panel_genomes": len(genus_panel), "genus_panel_genera": len(gp_genera),
        "genus_panel_genera_in_union": sorted(gp_genera & union_genera),
        "genus_panel_genera_in_slice": sorted(gp_genera & slice_genera),
        "species_panel_genera_in_slice": sorted(sp_genera & slice_genera),
        "species_panel_accessions_in_slice": sorted({r["accession"] for r in species_panel} & set(train)),
        "genus_panel_accessions_in_slice": sorted({r["accession"] for r in genus_panel} & set(train)),
        "sources": {"union": "manifests/training_genomes.csv",
                    "slice": os.path.relpath(TSV, REPO) + " (split=train)",
                    "slice_manifest": "manifests/training_slice_t4t25.csv"},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "slice_genera"}, indent=1))


if __name__ == "__main__":
    main()
