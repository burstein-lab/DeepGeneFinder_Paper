#!/usr/bin/env python
"""Write the CSV genome manifests to manifests/: training genera and the genus-disjoint test panel (genus flags).

The training manifests (training_genomes.csv, training_genera.csv) are committed records and only read by default;
--rebuild-training regenerates them from $DGF_WORK, which must then hold every genome set of the project.
manifests/test_species_100.csv is a fixed record, not written here.

    python code/heldout_g100/gen_manifests.py [--rebuild-training]
"""
from __future__ import annotations

import csv
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/ (paths)
import paths  # noqa: E402

REPO = paths.REPO
W = paths.WORK  # training corpus (DGF_WORK): read only with --rebuild-training
sys.path.insert(0, REPO)
from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402

HG = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DGF_DATA_G100",
                     os.path.join(HG, "..", "..", "data", "heldout_g100"))
PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTDIR = os.path.join(PAPER_ROOT, "manifests")
os.makedirs(OUTDIR, exist_ok=True)
TRAIN_DIRS = ["ncbi_train_v3", "ncbi_train_v5", "ncbi_train", "ncbi_eval_v3", "ncbi_eval_v5", "ncbi_eval"]
MIN_VERIFIED = 20


_ORG_TAIL = re.compile(r"\s+(chromosome|plasmid|complete genome|genome assembly|scaffold|contig)\b.*$", re.I)


def gff_meta(gff, fasta=None):
    """(assembly_accession, taxid, organism) from the GFF pragmas and the FASTA defline; missing pieces are ""."""
    acc = taxid = org = ""
    try:
        with open(gff) as fh:
            for line in fh:
                if not line.startswith("#"):
                    break                      # pragmas are all above the first feature
                if line.startswith("#!genome-build-accession"):
                    acc = line.split(":", 1)[1].strip()
                elif line.startswith("##species") and "id=" in line:
                    taxid = line.rsplit("id=", 1)[1].strip()
                if acc and taxid:
                    break
    except OSError:
        pass
    if fasta:
        try:
            with open(fasta) as fh:
                head = fh.readline()
            if head.startswith(">") and " " in head:
                org = _ORG_TAIL.sub("", head[1:].strip().split(" ", 1)[1].split(",")[0]).strip()
        except OSError:
            pass
    return acc, taxid, org


def genus(name):
    t = re.findall(r"[a-z0-9]+", name.lower())
    return t[0] if t else ""


def dom_table(gff):
    c = {}
    if not os.path.exists(gff):
        return "?"
    for ln in open(gff):
        if "\tCDS\t" in ln:
            m = re.search(r"transl_table=(\d+)", ln)
            t = m.group(1) if m else "11"
            c[t] = c.get(t, 0) + 1
    return max(c, key=c.get) if c else "11"


def cds_count(gff):
    return sum(1 for ln in open(gff) if "\tCDS\t" in ln) if os.path.exists(gff) else 0


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, PAPER_ROOT)}  ({len(rows)} rows)")


def build_training(rebuild=False):
    """Genera of all train/eval genomes: from training_genera.csv, or (rebuild=True) regenerated from $DGF_WORK."""
    if not rebuild:
        gcsv = os.path.join(OUTDIR, "training_genera.csv")
        if not os.path.exists(gcsv):
            raise SystemExit(f"{gcsv} missing; restore it from git or rebuild it with --rebuild-training")
        genera = {r[0] for i, r in enumerate(csv.reader(open(gcsv))) if i and r}
        print(f"  using committed {os.path.relpath(gcsv, PAPER_ROOT)} ({len(genera)} genera)")
        return genera
    src = {}
    for d in TRAIN_DIRS:
        for f in glob.glob(f"{W}/{d}/*.fasta"):
            nm = os.path.basename(f)[:-6]
            src.setdefault(nm, set()).add(d)
    if not src:
        raise SystemExit(f"--rebuild-training: no genome FASTAs under {W}/{{{','.join(TRAIN_DIRS)}}} (DGF_WORK)")
    rows = []
    for nm in sorted(src):
        d0 = sorted(src[nm])[0]
        acc, taxid, org = gff_meta(f"{W}/{d0}/{nm}.gff", f"{W}/{d0}/{nm}.fasta")
        rows.append([nm, genus(nm), ";".join(sorted(src[nm])), acc, taxid, org])
    write_csv(os.path.join(OUTDIR, "training_genomes.csv"),
              ["name", "genus", "source_dirs", "accession", "taxid", "organism"], rows)
    _na = sum(1 for r in rows if not r[3])
    print(f"    training_genomes: {len(rows)} rows; {len(rows)-_na} with accession"
          + (f"; {_na} without" if _na else ""))
    train_genera = {genus(nm) for nm in src}
    from collections import Counter
    gc = Counter(genus(nm) for nm in src)
    grows = [[g, n] for g, n in sorted(gc.items(), key=lambda x: (-x[1], x[0]))]
    write_csv(os.path.join(OUTDIR, "training_genera.csv"), ["genus", "n_genomes"], grows)
    return train_genera


def manifest_lookup():
    """name -> (accession, organism, taxid) from the g100 + new-candidate manifests."""
    m = {}
    for tsv in ["genomes_g100.tsv", "new_candidates.tsv"]:
        p = os.path.join(HG, tsv)
        if not os.path.exists(p):
            continue
        for line in open(p):
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            name, acc, taxid, org = f[0], f[1], f[2], (f[7] if len(f) > 7 else f[-1])
            m.setdefault(name, (acc, org, taxid))
    return m


def build_genus_panel(train_genera):
    """The 100-genome genus-disjoint SwissProt panel (>=20 verified, code-11) + the code-11 exclusions."""
    look = manifest_lookup()
    spgff = os.path.join(DATA, "sp_gff")
    gendir = os.path.join(DATA, "genomes")
    panel, excluded_t4, below = [], [], []
    for g in sorted(glob.glob(f"{spgff}/*.gff")):
        name = os.path.basename(g)[:-4]
        nv = len(load_ground_truth_gff(g))
        rgff = os.path.join(gendir, name + ".gff")
        tbl = dom_table(rgff)
        acc, org, taxid = look.get(name, ("", "", ""))
        row = [name, genus(name), genus(name) in train_genera, tbl, nv, cds_count(rgff), acc, taxid, org]
        if nv < MIN_VERIFIED:
            below.append(row)
        elif tbl != "11":
            excluded_t4.append(row)
        else:
            panel.append(row)
    hdr = ["name", "genus", "genus_in_training", "transl_table", "verified_starts", "refseq_cds",
           "accession", "taxid", "organism"]
    write_csv(os.path.join(OUTDIR, "test_genus_disjoint_100.csv"), hdr, panel)
    write_csv(os.path.join(OUTDIR, "test_genus_disjoint_table4_excluded.csv"), hdr, excluded_t4)
    n_leak = sum(1 for r in panel if r[2])
    print(f"    genus panel: {len(panel)} genomes; genus_in_training leaks: {n_leak}; "
          f"table-4 excluded: {len(excluded_t4)}; sub-{MIN_VERIFIED}-verified: {len(below)}")
    return panel


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rebuild-training", action="store_true",
                    help="regenerate training_genomes.csv / training_genera.csv from the corpus in $DGF_WORK "
                         "(default: read the committed training_genera.csv)")
    a = ap.parse_args()
    print("Building CSV manifests ->", os.path.relpath(OUTDIR, PAPER_ROOT))
    train_genera = build_training(a.rebuild_training)
    build_genus_panel(train_genera)
    print("done.")


if __name__ == "__main__":
    main()
