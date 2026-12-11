#!/usr/bin/env python
"""Recover the database releases, download dates and checkpoint revisions behind every evaluation set from disk.

Per genome set: the RefSeq annotation releases in the GFF headers and the file dates (download dates); Swiss-Prot:
file dates only; GeneLM: the Hugging Face cache revisions. Writes data/aux/data_versions.json.
Files unpacked from the data archive all carry 2026-12-01; the tracked JSON keeps the original download dates.
Env: DGF_WORK, DGF_REPO, DGF_RIBORET_DIR, DGF_TABLE4_SLICE_DIR (default $DGF_REPO/data/full_table/train), HF_HOME.
"""
from __future__ import annotations

import collections
import datetime as dt
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/
import paths  # noqa: E402

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
D = os.path.join(PAPER_ROOT, "data")
OUT = os.path.join(D, "aux", "data_versions.json")
HF = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
RS = re.compile(r"#!annotation-source\s+NCBI RefSeq\s+\S+-RS_(\d{4})_(\d{2})_(\d{2})")
ADATE = re.compile(r"#!annotation-date\s+(\d{2})/(\d{2})/(\d{4})")


def mdate(p):
    return dt.date.fromtimestamp(os.path.getmtime(p)).isoformat()


def manifest_names(csv_name):
    import csv
    with open(os.path.join(PAPER_ROOT, "manifests", csv_name)) as f:
        return {r["name"] for r in csv.DictReader(f)}


def shown(pattern):
    """A glob as recorded in the JSON: relative to a known root ($DGF_RIBORET_DIR, $DGF_WORK, this repo, $DGF_REPO)."""
    ap = os.path.abspath(pattern)
    for var, root in (("$DGF_RIBORET_DIR", paths.RIBORET), ("$DGF_WORK", paths.WORK), ("", PAPER_ROOT),
                      ("$DGF_REPO", paths.REPO)):
        root = os.path.abspath(root)
        if ap.startswith(root + os.sep):
            return os.path.relpath(ap, root) if not var else var + ap[len(root):]
    return pattern


def gff_set(name, pattern, note="", names=None):
    files = sorted(glob.glob(pattern))
    if names is not None:
        files = [f for f in files if os.path.basename(f)[:-4] in names]
    rel, adates, mdates, nohdr = [], [], [], 0
    for f in files:
        mdates.append(mdate(f))
        hit = None
        with open(f) as fh:
            for i, line in enumerate(fh):
                if not line.startswith("#"):
                    break
                m = RS.match(line)
                if m:
                    hit = "-".join(m.groups())
                m2 = ADATE.match(line)
                if m2:
                    mm, dd, yy = m2.groups()
                    adates.append(f"{yy}-{mm}-{dd}")
        if hit:
            rel.append(hit)
        else:
            nohdr += 1
    out = {"name": name, "glob": shown(pattern),
           "n_gff": len(files), "n_with_refseq_release": len(rel), "n_without_release_header": nohdr,
           "refseq_release_min": min(rel) if rel else None, "refseq_release_max": max(rel) if rel else None,
           "annotation_date_min": min(adates) if adates else None,
           "annotation_date_max": max(adates) if adates else None,
           "file_dates": dict(sorted(collections.Counter(mdates).items())), "note": note}
    return out


def file_dates(name, pattern, note=""):
    files = sorted(glob.glob(pattern))
    return {"name": name, "glob": shown(pattern),
            "n_files": len(files), "file_dates": dict(sorted(collections.Counter(mdate(f) for f in files).items())),
            "note": note}


def hf_model(repo_id):
    base = os.path.join(HF, "models--" + repo_id.replace("/", "--"))
    if not os.path.isdir(base):
        return {"repo": repo_id, "present": False}
    refs = {}
    for r in glob.glob(os.path.join(base, "refs", "**"), recursive=True):
        if os.path.isfile(r):
            refs[os.path.relpath(r, os.path.join(base, "refs"))] = open(r).read().strip()
    snaps = {}
    for s in sorted(glob.glob(os.path.join(base, "snapshots", "*"))):
        snaps[os.path.basename(s)] = {"files": sorted(os.listdir(s)),
                                      "date": min(dt.date.fromtimestamp(os.lstat(os.path.join(s, f)).st_mtime)
                                                  for f in os.listdir(s)).isoformat()}
    return {"repo": repo_id, "present": True, "refs": refs, "snapshots": snaps}


def main():
    G = os.path.join(D, "heldout_g100")
    W = paths.WORK
    SLICE = os.environ.get("DGF_TABLE4_SLICE_DIR", os.path.join(paths.REPO, "data", "full_table", "train"))
    sets = [
        gff_set("genus_panel", os.path.join(G, "genomes", "*.gff"),
                "the 100 genus-disjoint genomes (manifests/test_genus_disjoint_100.csv)",
                manifest_names("test_genus_disjoint_100.csv")),
        gff_set("ecoli_k12", os.path.join(D, "external", "eval_swissprot", "ecoli_k12_mg1655.gff"), "GCF_000005845.2"),
        gff_set("development_set", os.path.join(W, "ncbi_eval_v3", "*.gff"), "98-genome development set"),
        gff_set("training_corpus_v3", os.path.join(W, "ncbi_train_v3", "*.gff"), "table-11 training directory"),
        gff_set("table4_25_slice", os.path.join(SLICE, "t*", "*.gff"),
                "132-genome table-4/25 training slice"),
        gff_set("runtime_genome", os.path.join(D, "external", "runtime_rep", "*.gff"), "representative timing genome"),
        gff_set("ribo_ret_genome", os.path.join(paths.RIBORET, "ref", "genomic.gff"),
                "E. coli BW25113 (Ribo-RET benchmark)"),
        file_dates("swissprot_genus_panel", os.path.join(G, "sp_cache", "sp_faa", "*.faa"),
                   "reviewed UniProtKB/Swiss-Prot proteins per organism (UniProt REST API); no release header"),
    ]
    res = {"sets": {s["name"]: s for s in sets},
           "genelm_checkpoints": [hf_model("Genereux-akotenou/BacteriaCDS-DNABERT-K6-89M"),
                                  hf_model("Genereux-akotenou/BacteriaTIS-DNABERT-K6-89M")]}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    for s in sets:
        print(f"{s['name']:24s} n={s.get('n_gff', s.get('n_files'))} RS {s.get('refseq_release_min')}..{s.get('refseq_release_max')}"
              f" (no header {s.get('n_without_release_header')}) files {s['file_dates']}")
    for m in res["genelm_checkpoints"]:
        print(m["repo"], m.get("refs"))


if __name__ == "__main__":
    main()
