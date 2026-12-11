#!/usr/bin/env python
"""Extended Data Fig. 4: where the wall time of one dgf_infer process goes (C++/TensorRT, partial genes on).

One bar per input (representative genome, CAMI II MEGAHIT assembly), colored by stage and grouped into start-up,
input, scoring and output; scoring is split by the scorer's sub-timer proportions (measured in separate runs).
Reads data/species_out/runtime_profile.json and scoring_split.json. Writes paper/figures/runtime_ed.json (both rows,
Source Data) or, with --megahit-only, the figure runtime_ed_mh.{pdf,png,svg} + .json.

    python code/figures/fig_runtime_ed.py                  # runtime_ed.json
    python code/figures/fig_runtime_ed.py --megahit-only   # runtime_ed_mh.*
"""
from __future__ import annotations

import json
import os
import sys

import _style as S
from _style import load, plt, save
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fig_runtime_profile import merged

CONFIGS = [("genome_on", "genome", "Genome"), ("megahit_on", "megahit", "MEGAHIT assembly")]
# (key, legend label, color, group), in drawing order
STAGES = [
    ("startup_process", "Process + libraries", "#474747", "startup"),
    ("startup_cuda", "CUDA context", "#6f6f6f", "startup"),
    ("startup_engines", "TensorRT engines", "#979797", "startup"),
    ("fasta", "FASTA read + clean", "#fdd0a2", "input"),
    ("classify", "Genetic-code classifier", "#fd9a4e", "input"),
    ("orf", "ORF finding", "#d9530e", "input"),
    ("score_enc", "Upstream encoder", S.DGF, "scoring"),
    ("score_cand", "Start-region tower, pooling, head", "#3f7fb6", "scoring"),
    ("score_prep", "Input preparation", "#a9cce6", "scoring"),
    ("post", "Post-processing, partial genes", "#7b68b0", "output"),
    ("output", "Output writing", "#c4a6d6", "output"),
    ("teardown", "Teardown", "#e4dcea", "output"),
]
GROUPS = [("startup", "Start-up"), ("input", "Input"), ("scoring", "Scoring"), ("output", "Output")]
DARK = {"startup_process", "startup_cuda", "orf", "score_enc", "score_cand", "post"}
COL = {k: c for k, _l, c, _g in STAGES}
GROUP_OF = {k: g for k, _l, _c, g in STAGES}
BAR_H = 0.46


def shares(cfg, split):
    """% of the process wall per drawn stage; scoring split by the sub-timer proportions."""
    out = {}
    for s in merged(cfg["stages"]):
        if s["key"] == "scoring":
            enc, cand = split["encode_frac"], split["fusion_frac"]
            out["score_enc"] = s["pct_wall"] * enc
            out["score_cand"] = s["pct_wall"] * cand
            out["score_prep"] = s["pct_wall"] * max(0.0, 1.0 - enc - cand)
        elif s["key"] == "startup_warmup":  # warm-up joins the TensorRT engines segment
            out["startup_engines"] = out.get("startup_engines", 0.0) + s["pct_wall"]
        else:
            out[s["key"]] = out.get(s["key"], 0.0) + s["pct_wall"]
    return out


def bracket(ax, x0, x1, y, text, col="#555555"):
    """A thin bracket over [x0, x1] at height y (data units; the y axis is inverted) with its label above."""
    ax.plot([x0 + 0.25, x0 + 0.25, x1 - 0.25, x1 - 0.25], [y + 0.06, y, y, y + 0.06], color=col, lw=0.7,
            solid_capstyle="butt", clip_on=False)
    ax.text((x0 + x1) / 2, y - 0.04, text, ha="center", va="bottom", fontsize=S.PT["note"], color=col)


def main(configs=CONFIGS, out_name="runtime_ed", height=3.05, bottom=0.44, legend_y=-0.27, save_figure=True):
    """Draw the rows in configs, save the figure if save_figure, and write <out_name>.json."""
    prof, sp = load("runtime_profile.json"), load("scoring_split.json")
    if not (prof and prof.get("configs")) or not (sp and sp.get("median")):
        raise SystemExit("fig_runtime_ed: runtime_profile.json / scoring_split.json missing or empty")
    S.supp_style()
    fig, ax = plt.subplots(figsize=(S.TEXTWIDTH_IN, height))
    plotted = {}
    for y, (ck, inp, name) in enumerate(configs):
        cfg = prof["configs"][ck]
        sh = shares(cfg, sp["median"][inp])
        plotted[ck] = dict(wall_ms=cfg["wall_ms"], **{k: round(v, 3) for k, v in sh.items()})
        x, span = 0.0, {}
        for k, _lab, col, grp in STAGES:
            w = sh.get(k, 0.0)
            if w <= 0:
                continue
            ax.barh(y, w, left=x, height=BAR_H, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            if w >= 4.5:
                ax.text(x + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=S.PT["annot"],
                        color="white" if k in DARK else "#2b2b2b", zorder=4)
            a, b = span.get(grp, (x, x))
            span[grp] = (min(a, x), x + w)
            x += w
        for grp, label in GROUPS:  # group brackets with totals, if wide enough
            a, b = span.get(grp, (0, 0))
            if b - a >= 8:
                bracket(ax, a, b, y - BAR_H / 2 - 0.07, f"{label} {b - a:.0f}%",
                        col=S.DGF if grp == "scoring" else "#555555")
        ax.text(101.2, y, f"{cfg['wall_ms'] / 1e3:.2f} s", va="center", ha="left", fontsize=S.PT["label"],
                fontweight="bold", color="#333333")
    bp = {inp: prof["inputs"][prof["configs"][ck]["input"]]["bp"] for ck, inp, _ in configs}
    ax.set_yticks(range(len(configs)))
    ax.set_yticklabels([name for _, _, name in configs], fontsize=S.PT["axis"])
    for y, (_ck, inp, _name) in enumerate(configs):  # the input size under each row label, in grey
        b = bp[inp]
        ax.text(-1.5, y + 0.2, f"{b / 1e6:.2f} Mbp" if b < 1e7 else f"{b / 1e6:.0f} Mbp", transform=ax.transData,
                ha="right", va="center", fontsize=S.PT["note"], color=S.GREY)
    ax.tick_params(axis="y", pad=4)
    for t in ax.get_yticklabels():
        t.set_va("bottom")
    ax.set_ylim(len(configs) - 0.5, -0.82)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(f"Share of the process wall time (%; median of {prof.get('reps') or 5} runs; partial genes on)")
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#ececec", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    # legend: one column per group, a bold header on top of each
    rows = max(sum(1 for *_, g in STAGES if g == grp) for grp, _ in GROUPS) + 1
    handles, labels = [], []
    blank = Line2D([], [], lw=0, alpha=0)
    for grp, header in GROUPS:
        col_items = [(Patch(color=c), lab) for k, lab, c, g in STAGES if g == grp]
        handles += [blank] + [h for h, _ in col_items] + [blank] * (rows - 1 - len(col_items))
        labels += [header] + [lab for _, lab in col_items] + [""] * (rows - 1 - len(col_items))
    leg = ax.legend(handles, labels, ncol=len(GROUPS), loc="upper center", bbox_to_anchor=(0.46, legend_y),
                    fontsize=S.PT["note"], handlelength=1.0, handletextpad=0.5, columnspacing=1.6,
                    labelspacing=0.28, frameon=False)
    for t, lab in zip(leg.get_texts(), labels):
        if lab in dict(GROUPS).values():
            t.set_fontweight("bold")
            t.set_color("#333333")
    fig.subplots_adjust(left=0.165, right=0.885, top=0.95, bottom=bottom)
    if save_figure:
        save(fig, out_name)
    else:
        plt.close(fig)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "paper", "figures",
                       f"{out_name}.json")  # the drawn values (Source Data)
    with open(out, "w") as fh:
        json.dump(plotted, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return plotted


if __name__ == "__main__":
    if "--megahit-only" in sys.argv:
        main(configs=[c for c in CONFIGS if c[0] == "megahit_on"], out_name="runtime_ed_mh", height=2.25, bottom=0.6,
             legend_y=-0.62)
    else:
        main(save_figure=False)
