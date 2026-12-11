"""Supplementary Data 1: every genome the paper uses, one row per assembly, one column per set.

Reads $DGF_REPO/scripts/data/genome_sets/{train_684,eval_98}.tsv and manifests/ (training_slice_t4t25.csv,
test_genus_disjoint_100.csv, archaea_one_per_genus_175.csv, partial_hexamer_genomes.txt); nothing is downloaded.
Writes data/supp/Supplementary_Data_1_genome_sets.{xlsx,csv}.
"""

import csv
import os
import sys
from collections import OrderedDict

import openpyxl
from openpyxl.styles import Font

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

PNM = os.path.dirname(HERE)
GENES = paths.REPO
MAN = os.path.join(PNM, "manifests")
OUT = os.path.join(PNM, "data", "supp")

# column, description (order = column order)
SETS = [
    ("train_t11", "Network training, translation table 11 (first 668 of the 684 table-11 training/tuning genomes, sorted by file name)"),
    ("train_t4", "Network training, translation table 4"),
    ("train_t25", "Network training, translation table 25 (GenBank annotation; no RefSeq record)"),
    ("validation", "Validation: checkpoint selection, threshold tuning and fitting of the partial-gene "
                   "classifiers, never seen by the network (last 16 of the 684)"),
    ("threshold_tuning", "Length-threshold tuning (32 genomes: the last 16 training genomes and the 16 validation genomes)"),
    ("rescoring_training", "Training of the rescoring step (re-ranker) for contigs of at least 100 kbp (50 network-training genomes)"),
    ("partial_hexamer", "Hexamer table of the partial-gene caller (150 network-training genomes)"),
    ("development", "Development genomes: design decisions, decoder ablation and the model-interpretation "
                    "analyses of Fig. 3 and Extended Data Fig. 6 (98 table-11 genomes, disjoint from training)"),
    ("ablation_screen", "Subset of the development genomes used for the window ablations of Extended Data Fig. 1a (first 40 by file name)"),
    ("genus_disjoint_test", "Whole-genome test panel: genera absent from DGF's training data (Table 1, Extended Data "
                            "Tables 1-2 and Extended Data Figs. 1b, 2 and 5a,b)"),
    ("ecoli_reference", "E. coli references of Table 2 (EcoCyc: K-12 MG1655; Ribo-RET: BW25113)"),
    ("archaea", "Archaeal genomes, one per genus (Extended Data Table 4)"),
]
COLS = ["accession", "organism", "genus", "translation_table", "file_stem"]


def read_tsv(path):
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


rows = OrderedDict()


def add(acc, sets, organism="", genus="", table="", stem=""):
    genus = genus.lower().replace("candidatus ", "").strip().capitalize()
    r = rows.setdefault(acc, {"accession": acc, "organism": "", "genus": "", "translation_table": "", "file_stem": ""})
    for k, v in (("organism", organism), ("genus", genus), ("translation_table", table), ("file_stem", stem)):
        if v and not r[k]:
            r[k] = str(v)
    for s in sets:
        r[s] = "yes"


def genus_of(org):
    w = org.replace("MAG: ", "").replace("Candidatus ", "").replace("[", "").replace("]", "").split()
    return w[0].lower() if w else ""


# 684 table-11 training / tuning genomes (index = sorted file-name order the tools use)
t684 = read_tsv(os.path.join(GENES, "scripts", "data", "genome_sets", "train_684.tsv"))
assert len(t684) == 684 and [int(r["index"]) for r in t684] == list(range(684))
hex_stems = {g[: -len(".fasta")] for g in open(os.path.join(MAN, "partial_hexamer_genomes.txt")).read().split()}
assert len(hex_stems) == 150
for r in t684:
    i = int(r["index"])
    s = []
    if i < 668:
        s.append("train_t11")
    else:
        s.append("validation")
    if i >= 652:
        s.append("threshold_tuning")
    if 602 <= i < 652:
        s.append("rescoring_training")
    if r["name"] in hex_stems:
        s.append("partial_hexamer")
    add(r["assembly_accession"], s, r["organism"], genus_of(r["organism"]), 11, r["name"])
assert all(st in {r["name"] for r in t684[:668]} for st in hex_stems)

# table-4 / table-25 training slice
for r in read_csv(os.path.join(MAN, "training_slice_t4t25.csv")):
    add(r["accession"], ["train_t4" if r["transl_table"] == "4" else "train_t25"], r["organism"], r["genus"],
        r["transl_table"])

# 98 development genomes; the screen took the first 40 sorted FASTA files
e98 = read_tsv(os.path.join(GENES, "scripts", "data", "genome_sets", "eval_98.tsv"))
first40 = set(sorted(r["name"] for r in e98)[:40])
for r in e98:
    add(r["assembly_accession"], ["development"] + (["ablation_screen"] if r["name"] in first40 else []),
        r["organism"], genus_of(r["organism"]), 11, r["name"])

for r in read_csv(os.path.join(MAN, "test_genus_disjoint_100.csv")):
    add(r["accession"], ["genus_disjoint_test"], r["organism"], r["genus"], r["transl_table"], r["name"])

add("GCF_000005845.2", ["ecoli_reference"], "Escherichia coli str. K-12 substr. MG1655", "escherichia", 11)
add("GCF_000750555.1", ["ecoli_reference"], "Escherichia coli BW25113", "escherichia", 11)

for r in read_csv(os.path.join(MAN, "archaea_one_per_genus_175.csv")):
    add(r["accession"], ["archaea"], r["organism"], r["genus"].lower(), 11, r["name"])

# expected set sizes
n = {s: sum(1 for r in rows.values() if r.get(s)) for s, _ in SETS}
expect = dict(train_t11=668, train_t4=105, train_t25=27, validation=16, threshold_tuning=32, rescoring_training=50,
              partial_hexamer=150, development=98, ablation_screen=40, genus_disjoint_test=100, ecoli_reference=2,
              archaea=175)
assert n == expect, n
# the test and development sets must not share an assembly with any training set
train_sets = ("train_t11", "train_t4", "train_t25", "validation")
for s in ("development", "genus_disjoint_test", "archaea"):
    clash = [a for a, r in rows.items() if r.get(s) and any(r.get(t) for t in train_sets)]
    assert not clash, (s, clash)

os.makedirs(OUT, exist_ok=True)
header = COLS + [s for s, _ in SETS]
data = [[r.get(c, "") for c in header] for r in rows.values()]
with open(os.path.join(OUT, "Supplementary_Data_1_genome_sets.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(data)

wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Sets"
ws.append(["Supplementary Data 1. Genome sets used in this study."])
ws["A1"].font = Font(bold=True)
ws.append(["One row per NCBI assembly in sheet 'Genomes'; a set column reads 'yes' when the genome belongs to that set. "
           "A genome can belong to several sets. CAMI II source genomes are defined by the CAMI II marine dataset."])
ws.append([])
ws.append(["Column", "Genomes", "Description"])
for c in ws[4]:
    c.font = Font(bold=True)
for s, d in SETS:
    ws.append([s, n[s], d])
ws.append([])
ws.append(["file_stem: FASTA/GFF name used by the code; set order (e.g. the first 668 training genomes) is sorted file_stem order."])
ws.column_dimensions["A"].width = 24
ws.column_dimensions["B"].width = 9
ws.column_dimensions["C"].width = 110
g = wb.create_sheet("Genomes")
g.append(header)
for c in g[1]:
    c.font = Font(bold=True)
for row in data:
    g.append([int(v) if k == "translation_table" and v else v for k, v in zip(header, row)])
g.freeze_panes = "B2"
for col, wd in zip("ABCDE", (18, 60, 22, 8, 44)):
    g.column_dimensions[col].width = wd
wb.save(os.path.join(OUT, "Supplementary_Data_1_genome_sets.xlsx"))
print(f"{len(rows)} assemblies;", ", ".join(f"{s} {n[s]}" for s, _ in SETS))
