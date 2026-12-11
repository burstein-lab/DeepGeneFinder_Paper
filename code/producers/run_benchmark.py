#!/usr/bin/env python
"""The baseline gene callers and the exact-match scoring shared by the panel producers (a library, no command line).

BASELINES runs Prodigal (single / meta), Glimmer3, FragGeneScan, Balrog, GeneMarkS-2 and MetaGeneMark-2 on one
FASTA; score_method gives micro / macro P, R, F1 and a detection-style AP. genomes() lists the panel in DGF_EVAL_DIR
(default data/heldout_g100/panel100) by its GFFs. Prodigal is pyrodigal; the other tools are found under
$DGF_CONDA/envs/ or $DGF_EXTERNAL (code/paths.py).
"""
from __future__ import annotations

import glob
import os
import shlex
import subprocess
import sys
import tempfile

_HD = os.path.dirname(os.path.abspath(__file__))
# paths resolve relative to this file, with env overrides
REPO = os.environ.get("DGF_REPO", os.path.abspath(os.path.join(_HD, "..", "..", "..", "DeepGeneFinder")))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(_HD))  # code/ (paths)
import paths  # noqa: E402

from gene_finder.evaluation.metrics import prf, tp_fp_fn  # noqa: E402

# the genus-disjoint 100-genome panel
EVAL_DIR = os.environ.get("DGF_EVAL_DIR", os.path.join(paths.G100, "panel100"))
GENOMES_DIR = os.path.join(paths.G100, "genomes")  # the panel's FASTAs (panel100 holds its GFFs only)
OUT = os.environ.get("DGF_OUTDIR", paths.G100_OUT)
CONDA = os.path.join(paths.CONDA, "envs")
DGFBASE = f"{CONDA}/dgfbase/bin"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def read_fasta(path):
    """Read a FASTA as {name: sequence}, in file order."""
    seqs, name, buf = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name = line[1:].split()[0]
                buf = []
            else:
                buf.append(line.strip())
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def genomes(limit=None):
    # enumerate by ground-truth GFF; the FASTA is next to it, else in GENOMES_DIR
    gffs = sorted(glob.glob(f"{EVAL_DIR}/*.gff"))
    if not gffs:  # the panel's genomes are in the data archive (DATA.md)
        raise SystemExit(f"no ground-truth .gff in {EVAL_DIR}: set DGF_EVAL_DIR")
    out = []
    for gff in gffs:
        name = os.path.basename(gff)[:-4]
        fa = gff[:-4] + ".fasta"
        if not os.path.exists(fa):
            fa = os.path.join(GENOMES_DIR, name + ".fasta")
        out.append((name, fa, gff))
    return out[:limit] if limit else out


def norm(start1, end1, strand):
    """Tool coords (1-indexed inclusive, any order) -> (start0, stop, strand) matching the GT loader."""
    lo, hi = (start1, end1) if start1 <= end1 else (end1, start1)
    return (lo - 1, hi, 1 if strand in (1, "+", "+1") else -1)


# ---------------------------------------------------------------------------------------
# tool runners  ->  list[(start0, stop, strand, score_or_None)]
# ---------------------------------------------------------------------------------------
def run_prodigal(fasta, meta):
    import pyrodigal

    seqs = read_fasta(fasta)
    preds = []
    if meta:
        gf = pyrodigal.GeneFinder(meta=True)
        for s in seqs.values():
            for g in gf.find_genes(bytes(s, "ascii")):
                preds.append((*norm(g.begin, g.end, g.strand), float(g.score)))
    else:
        gf = pyrodigal.GeneFinder(meta=False)
        train = max(seqs.values(), key=len)  # single-mode trains on the genome
        joined = "TTAATTAATTAA".join(seqs.values()) if len(seqs) > 1 else train
        gf.train(bytes(joined, "ascii"))
        for s in seqs.values():
            for g in gf.find_genes(bytes(s, "ascii")):
                preds.append((*norm(g.begin, g.end, g.strand), float(g.score)))
    return preds


def run_glimmer3(fasta):
    """Glimmer3 3.02 in its authors' iterated protocol (glimmer3_iterated.py), genome mode (circular), trained on
    every FASTA record. Raises on failure, so a failed run is never cached as 0 calls."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import glimmer3_iterated as G3
    with tempfile.TemporaryDirectory() as td:
        pred, recs, _ = G3.glimmer3_iterated(fasta, td)
        calls = G3.parse_predict(pred)
        return [(*norm(s, e, 1 if f > 0 else -1), sc) for name, _ in recs for (s, e, f, sc) in calls.get(name, [])]


def run_fraggenescan(fasta):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "fgs")
        try:
            subprocess.run([f"{DGFBASE}/run_FragGeneScan.pl", f"-genome={fasta}", f"-out={out}",
                            "-complete=1", "-train=complete", "-thread=4"],
                           check=True, capture_output=True, timeout=1800)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return []
        gff = out + ".gff"
        preds = []
        if not os.path.exists(gff):
            return []
        for line in open(gff):
            if line.startswith("#") or not line.strip():
                continue
            p = line.split("\t")
            if len(p) >= 7 and p[2] in ("CDS", "gene"):
                preds.append((*norm(int(p[3]), int(p[4]), p[6]), None))  # FGS: no usable per-gene score
        return preds


def run_balrog(fasta):
    with tempfile.TemporaryDirectory() as td:
        gff = os.path.join(td, "balrog.gff")
        # pipe 'y' past Balrog's one-time torch.hub trust prompt
        cmd = (f"source {paths.CONDA}/etc/profile.d/conda.sh && conda activate balrog2 && "
               f"yes | balrog -i {shlex.quote(fasta)} -o {shlex.quote(gff)} --table 11")
        try:
            subprocess.run(["bash", "-c", cmd], check=True, capture_output=True, timeout=3600)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return []
        preds = []
        if not os.path.exists(gff):
            return []
        for line in open(gff):
            if line.startswith("#") or not line.strip():
                continue
            p = line.split("\t")
            if len(p) >= 7 and p[2] in ("CDS", "gene"):
                sc = None
                try:
                    sc = float(p[5])
                except ValueError:
                    pass
                preds.append((*norm(int(p[3]), int(p[4]), p[6]), sc))
        return preds


# licensed binaries (not vendored), needed only to re-run the callers: $DGF_EXTERNAL or DGF_GMS2 / DGF_MGM2
GMS2 = os.environ.get("DGF_GMS2", os.path.join(paths.EXTERNAL, "gms2_linux_64", "gms2.pl"))
MGM2 = os.environ.get("DGF_MGM2", os.path.join(paths.EXTERNAL, "MetaGeneMark2_linux", "run_mgm2.pl"))


def _parse_gff_preds(gff, feature=("CDS", "gene")):
    preds = []
    if not os.path.exists(gff):
        return preds
    for line in open(gff):
        if line.startswith("#") or not line.strip():
            continue
        p = line.rstrip("\n").split("\t")
        if len(p) >= 7 and p[2] in feature:
            try:
                sc = float(p[5])
            except ValueError:
                sc = None
            preds.append((*norm(int(p[3]), int(p[4]), p[6]), sc))
    return preds


def run_gms2(fasta):
    """GeneMarkS-2 (self-training, bacteria), run in a temp cwd; calls carry a per-gene score."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "gms2.gff")
        try:
            subprocess.run([GMS2, "--seq", os.path.abspath(fasta), "--genome-type", "bacteria",
                            "--gcode", "11", "--output", out, "--format", "gff"],
                           check=True, capture_output=True, timeout=3600, cwd=td)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return []
        return _parse_gff_preds(out)


def run_metagenemark2(fasta):
    """MetaGeneMark-2 (metagenomic model). No self-training; suits fragmented input."""
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "mgm2.gff")
        try:
            subprocess.run([MGM2, "--seq", os.path.abspath(fasta), "--out", out, "--format", "gff3"],
                           check=True, capture_output=True, timeout=3600, cwd=td)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return []
        return _parse_gff_preds(out)


# ---------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------
def detection_ap(scored, total_gt):
    """Detection-style average precision: rank predictions by score desc, recall vs total GT."""
    scored = [(s, t) for (s, t) in scored if s is not None]
    if not scored or total_gt == 0:
        return None, []
    scored.sort(key=lambda x: x[0], reverse=True)
    tp = fp = 0
    ap = 0.0
    prev_r = 0.0
    curve = []
    for _, is_tp in scored:
        if is_tp:
            tp += 1
        else:
            fp += 1
        p = tp / (tp + fp)
        r = tp / total_gt
        ap += p * (r - prev_r)
        prev_r = r
        curve.append((r, p))
    return ap, curve


def score_method(name, per_genome):
    """per_genome: list of (gt_set, preds[(s,e,strand,score)]). Returns metric dict."""
    TP = FP = FN = 0
    f1s = []
    scored = []
    total_gt = 0
    for gt, preds in per_genome:
        pset = {(s, e, st) for (s, e, st, _) in preds}
        tp, fp, fn = tp_fp_fn(pset, gt)
        TP += tp; FP += fp; FN += fn
        _, _, f1 = prf(pset, gt)
        f1s.append(f1)
        total_gt += len(gt)
        for (s, e, st, sc) in preds:
            scored.append((sc, (s, e, st) in gt))
    micro_p = TP / (TP + FP) if TP + FP else 0.0
    micro_r = TP / (TP + FN) if TP + FN else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0
    ap, curve = detection_ap(scored, total_gt)
    import statistics as _st
    return {
        "method": name, "micro_P": round(micro_p, 4), "micro_R": round(micro_r, 4),
        "micro_F1": round(micro_f1, 4), "macro_F1": round(sum(f1s) / len(f1s), 4),
        "macro_std": round(_st.pstdev(f1s), 4) if len(f1s) > 1 else 0.0,
        "AP": (round(ap, 4) if ap is not None else None),
        "n_genomes": len(per_genome), "TP": TP, "FP": FP, "FN": FN,
        "f1s": [round(x, 4) for x in f1s],
        "pr_curve": [[round(r, 4), round(p, 4)] for (r, p) in curve[:: max(1, len(curve) // 400)]],
    }


BASELINES = {
    "Prodigal single": lambda fa: run_prodigal(fa, meta=False),
    "Prodigal meta": lambda fa: run_prodigal(fa, meta=True),
    "Glimmer3": run_glimmer3,
    "FragGeneScan": run_fraggenescan,
    "Balrog": run_balrog,
    "GeneMarkS2": run_gms2,
    "MetaGeneMark2": run_metagenemark2,
}
