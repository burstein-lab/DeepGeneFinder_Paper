#!/usr/bin/env python
"""The interpretability figures: what the released network reads at the translation-initiation site.

Fig. 3 (--short, mechanism_short.*): (a) occlusion around the start codon, (b) Shine-Dalgarno spacing scan.
Extended Data Fig. 6 (mechanism_ed.*): (a) start codon x motif, (b) upstream occlusion, Bacteroidota vs other phyla.
Reads data/species_out/interp_mechanisms.json ($DGF_MECH_JSON) and interp_controls.json; writes paper/figures/.

    python code/figures/fig_mechanism.py [--short]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style as S  # noqa: E402
from _style import plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrow, Rectangle  # noqa: E402

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MJ = os.environ.get("DGF_MECH_JSON", os.path.join(PAPER_ROOT, "data", "species_out", "interp_mechanisms.json"))
OC = os.path.join(PAPER_ROOT, "data", "species_out", "interp_controls.json")  # occlusion profiles (interp_controls.py)
FS = S.PT
WIDTH_IN = S.TEXTWIDTH_IN

NAVY = S.DGF                                            # the network
GREY, GREY_D = "#9a9a9a", "#7a7a7a"                     # controls / "no motif"
MUTE = "#5c5c5c"
SD_D, SD_M, SD_L = "#a87610", "#e0a83a", "#f7e6bd"     # Shine-Dalgarno: dark / mid / light
SC_D, SC_M, SC_L = "#1d746c", "#3fa79c", "#d3ebe7"     # start codon: dark / mid / light
BACT = "#cc4c97"   # Bacteroidota: differs from navy in lightness, so color-blind readers can tell them apart
GRID = "#ececec"
ZERO = "#bdbdbd"


def J(p):
    return json.load(open(p))


def _house_spine(ax):
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_linewidth(0.8); ax.spines[k].set_color("#333333")
    ax.tick_params(labelsize=S.TICK_PT, length=2.5, width=0.7, colors="#333333")


def spine(ax, grid=True):
    _house_spine(ax)
    ax.tick_params(labelsize=S.TICK_PT, length=2.2, pad=1.8)
    if grid:
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)


def title(ax, t, show=False):
    """Panel title, drawn only if show (the published figures have none)."""
    if show:
        ax.set_title(t, fontsize=FS["title"], pad=5, loc="left")


def sd_zone():
    return J(OC)["development"]["occlusion_trained"]["summary_mean_drop"]["sd_zone_bp"]


# ------------------------------------------------------------------------------------------- Fig. 3a occlusion
def panel_occlusion(ax, M):
    dv = J(OC)["development"]
    c = M["c_start_occlusion"]
    tu, ts = dv["occlusion_trained"], c["trained"]
    x = np.concatenate([dv["occlusion_window_bp"], c["positions_bp"]])
    m = 100 * np.concatenate([tu["mean_drop"], ts["mean_drop"]])
    lo_, hi_ = (100 * np.concatenate([tu[k], ts[k]]) for k in ("ci_lo", "ci_hi"))
    lo, hi = sd_zone()
    top, y0 = 12.5, 14.9
    xl = (x.min() - 2, x.max() + 3)
    ax.add_patch(Rectangle((lo - 0.5, -0.7), hi - lo + 1, top + 0.7, fc=SD_L, ec="none", zorder=0.5))
    ax.add_patch(Rectangle((-0.5, -0.7), 3, top + 0.7, fc=SC_L, ec="none", zorder=0.5))
    ax.plot(xl, [0, 0], color=ZERO, lw=0.5, zorder=1)
    ax.fill_between(x, lo_, hi_, color=NAVY, alpha=0.22, lw=0, zorder=3)
    ax.plot(x, m, color=NAVY, lw=1.2, zorder=4)
    # schematic of the two input windows in the headroom
    ax.plot([xl[0] + 1, -0.5], [y0, y0], color="#8a8a8a", lw=1.0, solid_capstyle="butt", zorder=2)
    ax.add_patch(FancyArrow(2.5, y0, xl[1] - 4, 0, width=1.15, head_width=2.1, head_length=4.0,
                            length_includes_head=True, color="#dcdcdc", lw=0, zorder=2))
    ax.add_patch(Rectangle((lo - 0.5, y0 - 0.8), hi - lo + 1, 1.6, fc=SD_M, ec="none", zorder=3))
    ax.add_patch(Rectangle((-0.5, y0 - 0.9), 3, 1.8, fc=SC_M, ec="none", zorder=3))
    up_bp = -int(min(dv["occlusion_window_bp"]))
    ax.text(xl[0] + 1.5, y0 - 0.55, f"upstream region ({up_bp} bp)", ha="left", va="top", fontsize=FS["note"], color=MUTE)
    ax.text(33, y0, "start region (60 bp)", ha="center", va="center", fontsize=FS["note"], color=MUTE, zorder=4)
    ax.text(hi + 0.5, y0 + 1.05, "Shine\N{EN DASH}Dalgarno", ha="right", va="bottom", fontsize=FS["note"], color=SD_D)
    ax.text(0.5, y0 + 1.05, "start codon", ha="left", va="bottom", fontsize=FS["note"], color=SC_D)
    ax.set_xlim(*xl)
    ax.set_ylim(-0.7, 17.6)
    ax.set_yticks([0, 5, 10])
    ax.set_xticks([-90, -60, -30, 0, 30, 60])
    ax.set_xlabel("Masked position relative to start codon (bp)", fontsize=FS["axis"], labelpad=1.5)
    ax.set_ylabel("Drop in coding\nscore (% points)", fontsize=FS["axis"])
    ax.yaxis.set_label_coords(-0.11, top / 2 / 18.3 + 0.04)
    title(ax, "Sensitivity to nucleotide masking")
    spine(ax)
    ax.spines["left"].set_bounds(0, top)
    for gl in ax.get_ygridlines():  # keep the grid out of the schematic
        gl.set_visible(gl.get_ydata()[0] <= top)


# ------------------------------------------------------------------------------------------- Fig. 3b spacing
def panel_spacing(axs, ax, M, percent=False):
    b = M["b_sd_spacing"]
    x = np.array(b["spacers"])
    nat, n = b["native"], b["natural"]
    ex = np.array(n["GGAGG_per_1000_true"]) - np.array(n["GGAGG_per_1000_decoy"])
    if percent:  # --short: % of genes instead of per 1,000
        ex = ex / 10
    mode = n["GGAGG_excess_mode_spacer"]
    d = nat["AGGAGG"]
    opt = d["optimum_spacer"]
    # annotated genes: GGAGG excess at true starts over non-gene candidates, per spacer
    axs.bar(x, np.clip(ex, 0, None), width=0.76, color=[SD_D if s == mode else SD_M for s in x], lw=0, zorder=2)
    axs.set_ylim(0, 1.35 * ex.max())
    axs.set_yticks([0, int(np.floor(ex.max())) if percent else int(10 * np.floor(ex.max() / 10))])
    axs.text(0.995, 0.98, "annotated genes", transform=axs.transAxes, ha="right", va="top", fontsize=FS["note"],
             color=SD_D)
    spine(axs, grid=False)
    axs.tick_params(labelbottom=False)
    ax.axhline(0, color=ZERO, lw=0.5, zorder=1)
    for k, c, lw, ls in (("AGGAGG", NAVY, 1.35, "-"), ("scrambled", GREY, 1.05, (0, (4, 2))),
                         ("pyrimidine", GREY, 1.05, (0, (1, 1.4)))):
        dd = nat[k]
        mm, lo, hi = map(np.array, (dd["dlogodds"], dd["dlogodds_ci_lo"], dd["dlogodds_ci_hi"]))
        ax.fill_between(x, lo, hi, color=c, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, mm, color=c, lw=lw, ls=ls, zorder=3)
    ax.text(opt + 0.6, d["max_dlogodds"] + 0.07, "AGGAGG", ha="left", va="bottom", fontsize=FS["annot"], color=NAVY)
    ax.text(opt + 0.35, 0.82, "scrambled", ha="left", va="center", fontsize=FS["annot"], color=MUTE)
    ax.text(opt + 0.4, -0.93, "reverse complement", ha="left", va="top", fontsize=FS["annot"], color=MUTE)
    for a in (axs, ax):
        a.set_xlim(x.min() - 0.6, x.max() + 0.6)
    ax.set_ylim(-1.18, d["max_dlogodds"] + 0.42)
    ax.set_yticks([-0.5, 0, 0.5, 1.0])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Spacer to start codon (nt)", fontsize=FS["axis"], labelpad=1.5)
    ax.set_ylabel("Change in coding log-odds", fontsize=FS["axis"])
    title(axs, "Motif identity and spacing")
    spine(ax)
    if percent:
        axs.set_ylabel("GGAGG\n(%)", fontsize=FS["note"], linespacing=1.0)  # small and on two lines to fit the strip
        axs.figure.align_ylabels([axs, ax])


# ------------------------------------------------------------------------------------- ED Fig. 6a codon x motif
def panel_codon(ax, M):
    it = M["g_codon_by_sd"]["interaction"]
    cods = ["ATG", "GTG", "TTG"]
    x = np.arange(3)
    w = np.array([it["codons"][c]["without"]["mean"] for c in cods])
    wl = np.array([it["codons"][c]["without"]["ci"] for c in cods]).T
    m = np.array([it["codons"][c]["with"]["mean"] for c in cods])
    ml = np.array([it["codons"][c]["with"]["ci"] for c in cods]).T
    gw = 0.15  # width of the motif-gain column ("no motif" up to "AGGAGG")
    for xi, a, b in zip(x, w, m):
        ax.add_patch(Rectangle((xi - gw / 2, a), gw, b - a, fc=SD_L, ec="none", zorder=1.5))
    # gain labels; ATG's sits low, clear of the AGGAGG line
    g = [it["codons"][c]["gain"]["mean"] for c in cods]
    for xi, a, b, gi in zip(x, w, m, g):
        ax.text(xi + 0.12, a + 0.22 if xi == 0 else (a + b) / 2, f"+{gi:.2f}", ha="left", va="center",
                fontsize=FS["annot"], color=SD_D, zorder=4)
    ax.plot(x, w, color=GREY, lw=1.1, ls=(0, (3.5, 2)), zorder=3)
    ax.plot(x, m, color=NAVY, lw=1.35, zorder=3)
    ax.errorbar(x, w, yerr=[w - wl[0], wl[1] - w], fmt="o", ms=4.4, mfc="white", mec=GREY_D, mew=1.0,
                ecolor=GREY_D, elinewidth=0.8, capsize=0, zorder=4)
    ax.errorbar(x, m, yerr=[m - ml[0], ml[1] - m], fmt="o", ms=4.4, color=NAVY, mec="white", mew=0.6,
                elinewidth=0.8, capsize=0, zorder=4)
    ax.legend(handles=[Line2D([], [], color=NAVY, lw=1.35, marker="o", ms=4.4, mec="white", mew=0.6),
                       Line2D([], [], color=GREY, lw=1.1, ls=(0, (3.5, 2)), marker="o", ms=4.4, mfc="white",
                              mec=GREY_D, mew=1.0)],
              labels=["AGGAGG", "no motif"], loc="upper right", frameon=False, fontsize=FS["label"],
              handlelength=2.6, borderaxespad=0.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cods, fontsize=FS["axis"])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.4, 2.85)
    ax.set_ylim(-0.3, 4.05)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Start codon", fontsize=FS["axis"], labelpad=1.5)
    ax.set_ylabel("Coding log-odds", fontsize=FS["axis"])
    title(ax, "Motif \N{MULTIPLICATION SIGN} start codon")
    spine(ax)
    for t in ax.get_xticklabels():
        t.set_color(SC_D)


# ------------------------------------------------------------------------------------- ED Fig. 6b lineage
def panel_lineage(ax, M):
    e = M["e_lineage"]
    bp = np.array(e["window_bp"])
    keep = bp >= -30
    xb = bp[keep]
    lo, hi = sd_zone()
    ax.axhline(0, color=ZERO, lw=0.5, zorder=1)
    bpz = e["by_phylum"]
    others = [p for p in e["phyla"] if p != "Bacteroidota"]
    Po = 100 * np.array([bpz[p]["all"]["mean_drop"] for p in others])[:, keep]
    wts = np.array([bpz[p]["all"]["n_windows"] for p in others], float)
    pooled = (Po * wts[:, None]).sum(0) / wts.sum()  # all windows of the other phyla
    n_oth = sum(bpz[p]["all"]["n_genomes"] for p in others)
    ba = bpz["Bacteroidota"]["all"]
    ax.fill_between(xb, Po.min(0), Po.max(0), color=NAVY, alpha=0.13, lw=0, zorder=2)
    ax.fill_between(xb, 100 * np.array(ba["ci_lo"])[keep], 100 * np.array(ba["ci_hi"])[keep], color=BACT,
                    alpha=0.18, lw=0, zorder=3)
    ax.plot(xb, pooled, color=NAVY, lw=1.35, zorder=4)
    ax.plot(xb, 100 * np.array(ba["mean_drop"])[keep], color=BACT, lw=1.5, ls=(0, (4, 2)), zorder=5)
    hd = [(Line2D([], [], color=NAVY, lw=1.35), f"other phyla ({n_oth} genomes)"),
          (Line2D([], [], color=BACT, lw=1.5, ls=(0, (4, 2))), f"Bacteroidota ({ba['n_genomes']} genomes)")]
    ax.legend(*zip(*hd), frameon=False, fontsize=FS["note"], loc="upper left", bbox_to_anchor=(0, 0.83),
              handlelength=1.0, borderaxespad=0.0, labelspacing=0.3, handletextpad=0.4)
    # SD region: a track along the top with dotted edges
    ax.add_patch(Rectangle((lo - 0.5, 4.62), hi - lo + 1, 0.3, fc=SD_M, ec="none", zorder=5))
    ax.text(hi + 0.9, 4.77, "SD", ha="left", va="center", fontsize=FS["note"], color=SD_D)
    for xv in (lo - 0.5, hi + 0.5):
        ax.plot([xv, xv], [-0.4, 4.62], color=SD_M, lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
    ax.set_xlim(-30.5, -0.5)
    ax.set_ylim(-0.4, 5.05)
    ax.set_xticks([-30, -25, -20, -15, -10, -5, -1])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Masked position relative to start codon (bp)", fontsize=FS["axis"], labelpad=1.5)
    ax.set_ylabel("Drop in coding\nscore (% points)", fontsize=FS["axis"])
    title(ax, "Bacteroidota and other phyla")
    spine(ax)


# ------------------------------------------------------------------------------------------------- layout
# One row of two panels, 6.40 in wide
ROW_AX_IN, TOP_IN, BOTTOM_IN = 1.844, 0.34, 0.45  # room for the strip label without titles


def one_row(strip_left=False, strip_right=False):
    h = TOP_IN + ROW_AX_IN + BOTTOM_IN
    fig = plt.figure(figsize=(WIDTH_IN, h))
    gs = fig.add_gridspec(1, 2, wspace=0.34)
    axes = []
    for i, strip in enumerate((strip_left, strip_right)):
        if strip:
            g = gs[0, i].subgridspec(2, 1, height_ratios=[0.24, 1], hspace=0.07)
            axes.append((fig.add_subplot(g[0]), fig.add_subplot(g[1])))
        else:
            axes.append(fig.add_subplot(gs[0, i]))
    fig.subplots_adjust(left=0.1, right=0.97, top=1 - TOP_IN / h, bottom=BOTTOM_IN / h)
    return fig, axes


def letters(fig, cols):
    """Bold letters left of each column's panels (clear of the axis titles), level with the top axes' top edge."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for letter, (top_ax, axs) in cols:
        xx = min(inv.transform(a.get_tightbbox(r).get_points())[0, 0] for a in axs) - 0.02
        ty = inv.transform(top_ax.get_window_extent(r).get_points())[1, 1]
        fig.text(xx, ty, letter, fontsize=FS["letter"], fontweight="bold", va="top", ha="left")


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(os.path.join(S.FIGOUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"wrote {name}.pdf/.png/.svg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--short", action="store_true", help="write only mechanism_short.* (strip in %% of genes, with an axis title)")
    args = ap.parse_args()
    S.supp_style()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    M = J(MJ)
    for k in ("b_sd_spacing", "c_start_occlusion", "e_lineage", "g_codon_by_sd"):
        if k not in M:
            raise SystemExit(f"{MJ} has no {k}: run code/producers/interp_mechanisms.py --sections ...")
    if args.short:
        fig, (axa, (axbs, axb)) = one_row(strip_right=True)
        panel_occlusion(axa, M)
        panel_spacing(axbs, axb, M, percent=True)
        letters(fig, (("a", (axa, (axa,))), ("b", (axbs, (axbs, axb)))))
        save(fig, "mechanism_short")
        return
    fig, (axc, axd) = one_row()
    panel_codon(axc, M)
    panel_lineage(axd, M)
    letters(fig, (("a", (axc, (axc,))), ("b", (axd, (axd,)))))
    save(fig, "mechanism_ed")


if __name__ == "__main__":
    main()
