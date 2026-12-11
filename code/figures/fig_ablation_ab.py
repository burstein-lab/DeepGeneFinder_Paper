#!/usr/bin/env python
"""Extended Data Fig. 1a: the encoder windows and the equal-budget screen of all 15 window combinations.

Rows are grouped by whether they include the upstream and start windows (bold: the released combination); panel b is
drawn by fig_ablation_ed.py. Reads data/species_out/window_grid.json; writes paper/figures/ablation_ed_ab.{pdf,png,svg}.

    python code/figures/fig_ablation_ab.py
"""
import json
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import _style_classic as S  # noqa: E402
import make_window_grid as WG  # noqa: E402

PAPER = os.path.normpath(os.path.join(HERE, "..", ".."))
FS = S.PT
ROW = 0.118      # row pitch (in)
GAP = 0.045      # extra space between window groups (in)
RULE_THICK, RULE_THIN = 0.8, 0.5


def window_rows():
    """[(group, set of windows, F1 string, bold)] in the grid's row order (the tiers of make_window_grid.tier)."""
    g = json.load(open(WG.SRC))
    sc = {k: v["F1"] for k, v in g["screen"].items()}
    assert len(sc) == 15
    tiers = [[k for k in sc if WG.tier(k) == t] for t in range(4)]
    rows = []
    for t, ks in enumerate(tiers):
        order = (sorted(ks, key=lambda k: (-sc[k], k)) if t else
                 ["up+start"] + sorted((k for k in ks if k != "up+start"), key=lambda k: (len(k.split("+")), k)))
        rows += [(t, set(k.split("+")), WG.f3(sc[k]), k == "up+start") for k in order]
    return rows


def main():
    S.supp_style()
    W, H = 3.1, 2.45   # panel a only
    fig = plt.figure(figsize=(W, H))
    T = fig.dpi_scale_trans

    def text(x, y, s, **kw):
        kw.setdefault("fontsize", FS["label"])
        fig.text(x, y, s, transform=T, **kw)

    def rule(x0, x1, y, lw):
        fig.add_artist(Line2D([x0, x1], [y, y], transform=T, color="black", linewidth=lw))

    top = H - 0.06
    # ---- a: encoder windows
    ax0, ax1 = 0.18, 3.0
    cols = [("Upstream", 0.62, "up"), ("Start", 1.17, "start"), ("3\N{PRIME} end", 1.66, "end"), ("Downstream", 2.25, "down")]
    xf1 = ax1 - 0.04
    text(0.0, top, "a", fontsize=FS["letter"], fontweight="bold", va="top")
    text((ax0 + ax1) / 2, top, "Encoder windows", fontsize=FS["title"], ha="center", va="top")
    y = top - 0.24
    rule(ax0, ax1, y, RULE_THICK)
    y -= ROW
    for lab, x, _ in cols:
        text(x, y, lab, ha="center", va="baseline")
    text(xf1, y, "F$_1$", ha="right", va="baseline")
    y -= 0.05
    rule(ax0, ax1, y, RULE_THIN)
    prev = 0
    for t, ws, v, bold in window_rows():
        if t != prev:
            y -= GAP
            prev = t
        y -= ROW
        for _lab, x, w in cols:
            if w in ws:
                fig.add_artist(Line2D([x], [y + 0.022], transform=T, marker="o", markersize=2.6, color="black",
                                      linestyle="none"))
        text(xf1, y, v, ha="right", va="baseline", fontweight="bold" if bold else "normal")
    y -= 0.05
    rule(ax0, ax1, y, RULE_THICK)
    S.save(fig, "ablation_ed_ab")


if __name__ == "__main__":
    main()
