#!/usr/bin/env python
"""Extended Data Fig. 3: CAMI II F1 by contig length.

2 x 2 panels: assembly (gold standard, MEGAHIT) x protocol (P1 complete genes, P2 partial-aware), novel-genus
genomes, one line per caller; the y axis is 1 - F1 on an inverted log scale, labeled in F1.
Reads data/cami/cami_p012.json; writes paper/figures/cami_length_ed.{pdf,png,svg} and cami_length_ed.json (Source
Data).

    python code/figures/fig_cami_length_ed.py
"""
import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib import ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style_classic as S  # noqa: E402
import fig_cami as C  # noqa: E402  (callers, colors, line styles, strata)

PAPER = C.PAPER
FS = S.PT
NAME = "cami_length_ed"
SETS = [("gsa", "Gold-standard assembly"), ("megahit", "MEGAHIT assembly")]
PROTOS = [("P1", "complete genes only"), ("P2", "including partial genes")]  # y-axis wording
ERR_LIM = (0.95, 0.09)  # y = 1 - F1, log scale, inverted; one range for all panels
F1_TICKS = [0.1, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9]  # labeled in F1


def main():
    S.supp_style()
    sets = json.load(open(os.path.join(PAPER, "data", "cami", "cami_p012.json")))["sets"]
    fig, axes = plt.subplots(2, 2, figsize=(S.TEXTWIDTH_IN, 6.0), sharey=False)
    drawn = {}
    letters = iter("abcd")
    for r, (tag, aname) in enumerate(SETS):
        st = sets[f"{tag}_novel_genus"]  # genomes of genera absent from training
        sts = [s for s in C.STRATA if s in st]
        callers = C.callers_of(st)
        for c, (proto, pname) in enumerate(PROTOS):
            ax = axes[r, c]
            xs = list(range(len(sts)))
            for key, _, lab, col, ls in callers:
                ys = [st[s]["callers"][key][proto]["F1"] for s in sts]
                dgf = key == C.DGF_KEY
                ax.plot(xs, [1 - y for y in ys], ls=ls, color=col, lw=2.0 if dgf else 1.1, marker="o", ms=3.4 if dgf else 2.4,
                        label=lab, zorder=4 if dgf else 2)
                drawn[f"{tag} {proto} {lab}"] = {s: round(y, 4) for s, y in zip(sts, ys)}
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{C.TICK[s]}\n{st[s]['n_contigs']:,}" for s in sts])
            ax.set_xlim(-0.35, len(sts) - 0.65)
            ax.set_yscale("log")  # spreads the close callers near the top
            ax.set_ylim(*ERR_LIM)
            ax.set_yticks([1 - f for f in F1_TICKS])
            ax.set_yticklabels([f"{f:g}" for f in F1_TICKS])
            ax.yaxis.set_minor_locator(ticker.NullLocator())
            ax.set_ylabel(f"F$_1$, {pname}", fontsize=FS["axis"])
            ax.set_xlabel("Contig length (kbp); number of contigs", fontsize=FS["axis"])
            ax.set_title(f"{aname}, {proto}: {pname}", fontsize=FS["title"])
            ax.tick_params(labelsize=FS["tick"])
            ax.tick_params(axis="x", length=0, pad=3)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.text(-0.13, 1.03, next(letters), transform=ax.transAxes, fontsize=FS["letter"],
                    fontweight="bold", va="bottom")
        for c in (0, 1):  # y tick labels on both columns
            axes[r, c].tick_params(labelleft=True)
        drawn[f"{tag} n_contigs"] = {s: st[s]["n_contigs"] for s in sts}
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=-(-len(lab) // 2), frameon=False, fontsize=FS["label"],
               handlelength=2.6, columnspacing=1.2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=1.6, w_pad=1.6, rect=(0, 0.065, 1, 1))
    S.save(fig, NAME)
    drawn["source"] = "data/cami/cami_p012.json sets.<gsa|megahit>_novel_genus.<stratum>.callers.<caller>.<P1|P2>.F1"
    with open(os.path.join(S.FIGOUT, f"{NAME}.json"), "w") as f:
        json.dump(drawn, f, indent=1)


if __name__ == "__main__":
    main()
