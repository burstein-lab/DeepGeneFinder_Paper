#!/usr/bin/env python
"""Extended Data Fig. 5: precision-recall curves for the start-site, E. coli and CAMI II benchmarks.

Each caller with per-call scores is ranked by its own score (FragGeneScan and Balrog emit none); a baseline's curve
ends at its operating point (dot), DGF's is its full pre-threshold ranking with the released operating point (star).
Reads data/pr_ed/pr_ed.json (code/producers/pr_ed.py); writes paper/figures/pr_ed.{pdf,png,svg}.

    python code/figures/fig_pr_ed.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style_classic as S  # noqa: E402
import _pr_common as PC  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PAPER_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
D = json.load(open(os.path.join(PAPER_ROOT, "data", "pr_ed", "pr_ed.json")))
NAME = "pr_ed"
STYLE = {  # caller: (label, color, line width, z-order)
    "DGF": ("DeepGeneFinder (scores only)", S.DGF, 1.6, 10), "Prodigal_single": ("Prodigal (single)", S.PROD, 0.9, 5),
    "Prodigal_meta": ("Prodigal (meta)", S.PRODM, 0.9, 5), "GeneMarkS2": ("GeneMarkS-2", S.GMS, 0.9, 5),
    "MetaGeneMark2": ("MetaGeneMark-2", S.MGM, 0.9, 5), "Glimmer3": ("Glimmer3", S.GLIM, 0.9, 4),
    "GeneLM": ("GeneLM", S.GENELM, 0.9, 4)}
PANELS = [("sp", "Starts of curated Swiss-Prot proteins"), ("pe1", "Starts of PE=1 proteins"),
          ("ecocyc", "E. coli K-12 (EcoCyc)"), ("riboret", "Ribo-RET initiation sites"),
          ("cami_gsa_p1", "CAMI II gold standard, P1"), ("cami_megahit_p1", "CAMI II MEGAHIT, P1")]
XLO = 0.5  # recall shown from here: below it every curve sits at precision ~1


def panel(ax, key, title):
    pd_ = D["panels"][key]
    pts, rec = [], []
    for c, (lab, col, lw, z) in STYLE.items():
        if c not in pd_:
            continue
        cv = pd_[c]
        r, p = np.array(cv["R"]), np.array(cv["P"])
        m = r >= XLO - 0.02
        ax.plot(r[m], p[m], color=col, linewidth=PC.LW_DGF if c == "DGF" else PC.LW_OTHER, linestyle=PC.LS[lab],
                zorder=z, solid_capstyle="round")
        if c == "DGF":
            op = cv["operating_point"]
            ax.plot(op["R"], op["P"], marker="*", markersize=7, color=col, markeredgecolor="white",
                    markeredgewidth=0.4, zorder=z + 1, linestyle="none")
            pts.append(op["P"])
            rec.append(op["R"])
        else:
            ax.plot(cv["end"]["R"], cv["end"]["P"], marker="o", markersize=3.2, color=col, markeredgecolor="white",
                    markeredgewidth=0.3, zorder=z + 1, linestyle="none")
            pts.append(cv["end"]["P"])
            rec.append(cv["end"]["R"])
    # axes from the operating points; DGF's low-precision tail leaves the frame
    xhi, ylo = PC.limits(rec, pts, XLO)
    ax.set_xlim(XLO, xhi)
    ax.set_ylim(ylo, 1.005)
    PC.ticks(ax)
    ax.set_title(title, fontsize=S.PT["title"])
    ax.set_xlabel("Recall", fontsize=S.PT["axis"])
    ax.set_ylabel("Precision", fontsize=S.PT["axis"])
    S.hgrid(ax)


def main():
    S.supp_style()
    fig, axes = plt.subplots(2, 3, figsize=(S.TEXTWIDTH_IN, 4.3))
    for ax, (key, title), letter in zip(axes.flat, PANELS, "abcdef"):
        panel(ax, key, title)
        S.panel_label(ax, letter, x=-0.22, y=1.04)
    handles = [Line2D([], [], color=col, linewidth=PC.LW_DGF if c == "DGF" else PC.LW_OTHER, linestyle=PC.LS[lab],
                      label=lab) for c, (lab, col, lw, _z) in STYLE.items()]
    handles += [Line2D([], [], color="#555555", marker="*", markersize=7, linestyle="none",
                       label="DeepGeneFinder (full pipeline)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=S.PT["label"], frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.94, bottom=0.2, wspace=0.42, hspace=0.62)
    S.save(fig, NAME)


if __name__ == "__main__":
    main()
