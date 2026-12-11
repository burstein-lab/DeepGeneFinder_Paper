#!/usr/bin/env python
"""Extended Data Fig. 2: detection precision-recall against RefSeq on the genus-disjoint panel, one curve per caller.

A baseline's curve ends at its own operating point (a fixed call set); DGF's is the full candidate ranking.
Run through code/heldout_g100/render_genus_figs.py, which reads data/heldout_g100/out/*.json and writes
paper/figures/pr_supp_genus.{pdf,png,svg}.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style as S  # noqa: E402

# callers with a per-gene score (FragGeneScan and Balrog emit none)
PR_METHODS = [("DGF cl1", "DeepGeneFinder", S.DGF), ("GeneMarkS2", "GeneMarkS-2", S.GMS),
              ("Prodigal single", "Prodigal (single)", S.PROD),
              ("Prodigal meta", "Prodigal (meta)", S.PRODM),
              ("MetaGeneMark2", "MetaGeneMark-2", S.MGM),
              ("GeneLM", "GeneLM", S.GENELM),
              ("Glimmer3", "Glimmer3", S.GLIM)]  # Glimmer3: iterated protocol, its own raw score


def _dgf_pr_from_roc(roc):
    """DGF's RefSeq PR curve from the stored ROC (tp = tpr*n_pos, fp = fpr*n_neg); returns (recall, precision)."""
    d = (roc or {}).get("RefSeq")
    if not d or not d.get("fpr"):
        return None
    fpr = np.asarray(d["fpr"]); tpr = np.asarray(d["tpr"])
    tp = tpr * d["n_pos"]; fp = fpr * d["n_neg"]
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 1.0)
    return tpr, prec


def _pr_curves(src):
    """[(ap, label, color, recall, precision, is_dgf)] against RefSeq, best-AP first."""
    out = []
    for key, lab, col in PR_METHODS:
        if key == "DGF cl1":
            pr = _dgf_pr_from_roc(src["roc"])
            if pr is None:
                continue
            r, p = pr
            ap = float(np.sum(p[1:] * np.diff(r)))
        else:
            v = (src.get("genelm" if key == "GeneLM" else "bench") or {}).get(key)
            if not v or not v.get("pr_curve"):
                continue
            arr = np.asarray(v["pr_curve"]); r, p = arr[:, 0], arr[:, 1]; ap = v.get("AP")
        out.append((ap if ap is not None else -1.0, lab, col, r, p, key == "DGF cl1"))
    out.sort(key=lambda t: -t[0])  # best AP first -> legend + draw order
    return out


# Style of fig_pr_ed.py: baseline operating points as dots, DGF's released operating point as a star.
import _style_classic as C  # noqa: E402
import _pr_common as PC  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CSTYLE = {  # PR_METHODS label: (legend label, color, line width, z-order)
    "DeepGeneFinder": ("DeepGeneFinder (scores only)", C.DGF, 1.6, 10),
    "Prodigal (single)": ("Prodigal (single)", C.PROD, 0.9, 5), "Prodigal (meta)": ("Prodigal (meta)", C.PRODM, 0.9, 5),
    "GeneMarkS-2": ("GeneMarkS-2", C.GMS, 0.9, 5), "MetaGeneMark-2": ("MetaGeneMark-2", C.MGM, 0.9, 5),
    "Glimmer3": ("Glimmer3", C.GLIM, 0.9, 4), "GeneLM": ("GeneLM", C.GENELM, 0.9, 4)}
XLO = 0.5


def panel_pr(ax, src):
    drawn, pts, rec = [], [], []
    for _ap, lab, _col, r, p, dgf in _pr_curves(src):
        if lab not in CSTYLE:
            continue
        name, col, lw, z = CSTYLE[lab]
        r, p = np.asarray(r), np.asarray(p)
        m = r >= XLO - 0.02
        ax.plot(r[m], p[m], color=col, linewidth=PC.LW_DGF if dgf else PC.LW_OTHER, linestyle=PC.LS[name],
                zorder=z, solid_capstyle="round")
        if dgf:
            op = src["refseq"]["DGF cl1"]
            ax.plot(op["micro_R"], op["micro_P"], marker="*", markersize=7, color=col, markeredgecolor="white",
                    markeredgewidth=0.4, zorder=z + 1, linestyle="none")
            pts.append(op["micro_P"])
            rec.append(op["micro_R"])
        else:
            k = int(np.argmax(r))  # the caller's own operating point: the end of its curve
            ax.plot(r[k], p[k], marker="o", markersize=3.2, color=col, markeredgecolor="white",
                    markeredgewidth=0.3, zorder=z + 1, linestyle="none")
            pts.append(p[k])
            rec.append(r[k])
        drawn.append(lab)
    xhi, ylo = PC.limits(rec, pts, XLO)
    ax.set_xlim(XLO, xhi)
    ax.set_ylim(ylo, 1.005)
    PC.ticks(ax)
    ax.set_xlabel("Recall", fontsize=C.PT["axis"])
    ax.set_ylabel("Precision", fontsize=C.PT["axis"])
    C.hgrid(ax)
    return drawn


def main():
    C.supp_style()
    src = dict(roc=S.load("roc.json"), bench=S.load("bench100.json"), genelm=S.load("genelm_full.json"),
               refseq=S.load("refseq_g100.json")["refseq_metrics"])
    fig, ax = plt.subplots(figsize=(0.85 * C.TEXTWIDTH_IN, 3.0))
    fig.subplots_adjust(left=0.09, right=0.64, bottom=0.13, top=0.92)
    drawn = panel_pr(ax, src)
    handles = [Line2D([], [], color=CSTYLE[l][1], linewidth=PC.LW_DGF if CSTYLE[l][0].startswith("DeepGene") else
                      PC.LW_OTHER, linestyle=PC.LS[CSTYLE[l][0]], label=CSTYLE[l][0]) for l in drawn]
    handles += [Line2D([], [], color="#555555", marker="*", markersize=7, linestyle="none",
                       label="DeepGeneFinder (full pipeline)")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.66, 0.55), ncol=1, fontsize=C.PT["label"],
               frameon=False, handlelength=1.6, labelspacing=0.55)
    S.save(fig, "pr_supp")


if __name__ == "__main__":
    main()
