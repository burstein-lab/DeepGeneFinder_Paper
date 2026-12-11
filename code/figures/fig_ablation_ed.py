#!/usr/bin/env python
"""Extended Data Fig. 1b: F1 gain from coding-potential rescoring by ORF length on the genus-disjoint panel.

Reads data/heldout_g100/out/reranker_all_g100.json (<model>.{no,gb}.bins); writes
paper/figures/ablation_ed.{pdf,png,svg} and ablation_ed.json (the drawn values).

    python code/figures/fig_ablation_ed.py
"""
import json
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style_classic as S  # noqa: E402

PAPER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FS = S.PT
NAME = "ablation_ed"
W_IN = S.TEXTWIDTH_IN * 0.55  # panel b, set to the right of panel a
BINS = [("0-150", "<150"), ("150-240", "150\N{EN DASH}239"), ("240-360", "240\N{EN DASH}359"), ("360-600", "360\N{EN DASH}599"), (">=600", "\N{GREATER-THAN OR EQUAL TO}600")]
MARK = {"lean_cl1_edge": "o", "lean_cl1_edge_fast_c048": "s", "lean_cl1_edge_fast_c016w24": "^",
        "lean_cl1_edge_fast_c004w16": "D"}
VARIANTS = [("lean_cl1_edge", "128; 90/60 bp (default)", S.DGF_FRONTIER["cl1"]),
            ("lean_cl1_edge_fast_c048", "48; 90/60 bp", S.DGF_FRONTIER["c048"]),
            ("lean_cl1_edge_fast_c016w24", "16; 24/16 bp", S.DGF_FRONTIER["c016w24"]),
            ("lean_cl1_edge_fast_c004w16", "4; 16/8 bp", "#9cc3df")]


def letter(ax, t, x=-0.13, y=1.03):
    ax.text(x, y, t, transform=ax.transAxes, fontsize=FS["letter"], fontweight="bold", va="bottom")


def style(ax, title, let):
    ax.set_title(title, fontsize=FS["title"])
    ax.tick_params(labelsize=FS["tick"])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    letter(ax, let)

def panel_rescoring(ax, drawn, let="b"):
    rr = json.load(open(os.path.join(PAPER, "data", "heldout_g100", "out", "reranker_all_g100.json")))
    xs = list(range(len(BINS)))
    for key, lab, col in VARIANTS:
        g = [rr[key]["gb"]["bins"][k] - rr[key]["no"]["bins"][k] for k, _ in BINS]
        rel = key == "lean_cl1_edge"
        mk = MARK[key]  # one marker per encoder width
        ax.plot(xs, g, color=col, lw=2.0 if rel else 1.2, marker=mk, ms=4.6 if rel else 4.0, label=lab,
                zorder=4 if rel else 3)
        drawn[lab] = {t: dict(off=rr[key]["no"]["bins"][k], on=rr[key]["gb"]["bins"][k]) for k, t in BINS}
    ax.axhline(0, color="#bdbdbd", lw=0.6, zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([t for _, t in BINS], rotation=30, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.35, len(BINS) - 0.65)
    ax.set_ylim(-0.01, 0.18)
    ax.set_xlabel("ORF length (bp)", fontsize=FS["axis"])
    ax.set_ylabel("F$_1$ gain from rescoring", fontsize=FS["axis"])
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=FS["label"], handlelength=2.0, title="encoder width; windows",
              title_fontsize=FS["label"])
    style(ax, "Coding-potential rescoring", let)


def main():
    S.supp_style()
    fig, ax = plt.subplots(figsize=(W_IN, 2.6))
    drawn = {"b_rescoring_gain_by_orf_length": {}}
    panel_rescoring(ax, drawn["b_rescoring_gain_by_orf_length"], "b")
    fig.tight_layout()
    S.save(fig, NAME)
    drawn["source"] = "data/heldout_g100/out/reranker_all_g100.json <model>.{no,gb}.bins"
    with open(os.path.join(S.FIGOUT, f"{NAME}.json"), "w") as f:
        json.dump(drawn, f, indent=1)


if __name__ == "__main__":
    main()
