#!/usr/bin/env python
"""Fig. 2: accuracy and throughput on the CAMI II MEGAHIT assembly, P2.

(a) P2 F1 on the novel-genus contigs against throughput on the whole assembly: callers, the released model (star)
and three speed variants (encoder width 48, 16, 4). (b) P2 precision against recall, with iso-F1 contours.
Reads data/cami/cami_p012.json, runtime(_short).json and the speed variants' results and call metadata.
--short (build.sh) writes the paper's figure, megahit_p2_short.{pdf,png,svg} + .json (Source Data), from the
max-thread timings without DGF's one-time start-up; without --short, megahit_p2.* (not in the paper).

    python code/figures/fig_megahit.py [--short]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cami"))
import _style_classic as S  # noqa: E402

PAPER = os.path.normpath(os.path.join(HERE, "..", ".."))
CAMI = os.path.join(PAPER, "data", "cami")
FS = S.PT
FIG_FS = dict(letter=8.0, title=7.0, axis=7.0, label=6.5, tick=6.5, annot=6.0)  # 5-7 pt
LETTER_X, LETTER_Y = -0.17, 1.05  # panel letter position (axes fraction)
NAME = "megahit_p2"
DGF_ROW = "DGF lean_cl1_edge + v3 bundle"  # partial genes on, PyTorch bf16 calls
DGF_RT = "DGF v3"  # its run time (C++/TensorRT engine)
# (cami_p012 / runtime key, label, color)
CALLERS = [("GeneMarkS-2", "GeneMarkS-2", S.GMS), ("Prodigal single", "Prodigal (single)", S.PROD),
           ("MetaGeneMark2", "MetaGeneMark-2", S.MGM), ("Prodigal meta", "Prodigal (meta)", S.PRODM),
           ("GeneLM", "GeneLM", S.GENELM), ("Glimmer3", "Glimmer3", S.GLIM), ("FragGeneScan", "FragGeneScan", S.FGS),
           ("Balrog", "Balrog", S.BAL)]
# three speed variants spread over the speed range
VARIANTS = [("lean_cl1_edge_fast_c048", "48"), ("lean_cl1_edge_fast_c016w24", "16"),
            ("lean_cl1_edge_fast_c004w16", "4")]
OFF_A = {"GeneMarkS-2": (0, -6, "center", "top"), "Prodigal single": (0, -6, "center", "top"),
         "MetaGeneMark2": (-6, 0, "right", "center"), "Prodigal meta": (-6, 0, "right", "center"),
         "GeneLM": (0, 6, "center", "bottom"), "Glimmer3": (0, -6, "center", "top"),
         "FragGeneScan": (0, -6, "center", "top"), "Balrog": (0, 6, "center", "bottom")}
# every label level with its dot
OFF_B = {"DGF": (-9, 0, "right", "center"), "GeneMarkS-2": (-6, 0, "right", "center"),
         "Prodigal single": (6, 0, "left", "center"), "MetaGeneMark2": (6, 0, "left", "center"),
         "Prodigal meta": (6, 0, "left", "center"), "GeneLM": (-6, 0, "right", "center"),
         "Glimmer3": (6, 0, "left", "center"), "FragGeneScan": (6, 0, "left", "center"),
         "Balrog": (6, 0, "left", "center")}
# 128 above the star, 4 right of its dot
WIDTH_OFF = {"128": (0, 8, "center", "bottom"), "48": (0, 5, "center", "bottom"), "16": (5, 0, "left", "center"),
             "4": (5, 0, "left", "center")}
LABEL_A = {"Prodigal single": "Prodigal\n(single)", "Prodigal meta": "Prodigal\n(meta)"}
POINTS: dict = {}
SHORT = "--short" in sys.argv
if SHORT:
    NAME = "megahit_p2_short"
RT_FILE = "runtime_short.json" if SHORT else "runtime.json"
VAR_CALLS = os.path.join(CAMI, "maxthreads", "variants", "calls") if SHORT else os.path.join(CAMI, "variants", "calls")


def _spine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=2.5, width=0.7, colors="#333333")


def _head(ax, letter, title):
    ax.text(LETTER_X, LETTER_Y, letter, transform=ax.transAxes, fontsize=FS["letter"], fontweight="bold", va="top", ha="left")
    ax.set_title(title, fontsize=FS["title"], pad=7)


def _dark(hexc, f=0.70):
    """Darken a hex color for legible text on white."""
    h = hexc.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))

def load():
    cp = json.load(open(os.path.join(CAMI, "cami_p012.json")))["sets"]["megahit_novel_genus"]["all"]["callers"]
    rt = json.load(open(os.path.join(CAMI, RT_FILE)))["sets"]["megahit"]
    vr = json.load(open(os.path.join(CAMI, "variants", "results", "megahit_novel_genus.json")))
    if vr.get("subset") != "novel_genus":
        raise SystemExit("variants results: expected the novel_genus subset (Table 3's contigs)")
    vc = vr["strata"]["all"]["callers"]
    import cami_common  # noqa: F401,E402  (puts code/dgf_partial on sys.path for callsio)
    import callsio  # noqa: E402
    var = []
    for v, lab in VARIANTS:
        _, meta = callsio.load_calls(os.path.join(VAR_CALLS, "megahit", f"dgf_cpp_{v}_v3.npz"))
        mbps = float(meta["mbp_per_s"])
        if SHORT:  # without DGF's one-time start-up
            import dgf_startup  # noqa: E402
            mbps = meta["input"]["bp"] / 1e6 / (meta["seconds"] - dgf_startup.startup_s(v))
        var.append((v, lab, mbps, vc[f"DGF {v} + v3 bundle"]["full"]["P2"]))
    return cp, rt, var


def panel_a(ax, cp, rt, var):
    _head(ax, "a", "")
    for k, lab, c in CALLERS:
        x, y = rt[k]["mbp_per_s"], cp[k]["P2"]["F1"]
        POINTS[f"a: {lab}"] = {"throughput_mbp_s": x, "P2_F1": y}
        ax.scatter([x], [y], s=68, color=c, zorder=6, edgecolor="white", linewidth=0.8)
        dx, dy, ha, va = OFF_A[k]
        ax.annotate(LABEL_A.get(k, lab), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS["annot"], color=_dark(c), zorder=7, multialignment="center", linespacing=1.0)
    xs, ys = rt[DGF_RT]["mbp_per_s"], cp[DGF_ROW]["P2"]["F1"]
    POINTS["a: DeepGeneFinder"] = {"throughput_mbp_s": xs, "P2_F1": ys}
    fx = np.array([xs] + [x for _, _, x, _ in var])
    fy = np.array([ys] + [p["F1"] for *_, p in var])
    for (v, lab, x, p) in var:
        POINTS[f"a: DGF {v}"] = {"throughput_mbp_s": x, "P2_F1": p["F1"], "P2_P": p["P"], "P2_R": p["R"]}
    o = np.argsort(fx)
    ax.plot(fx[o], fy[o], "-", color=S.DGF, lw=1.6, zorder=6, alpha=0.85)
    ax.scatter(fx[1:], fy[1:], s=46, color=S.DGF, zorder=7, edgecolor="white", linewidth=0.8)
    for lab, x, y in zip(["128"] + [lab for _, lab, _, _ in var], fx, fy):
        dx, dy, ha, va = WIDTH_OFF[lab]
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS["annot"], color=S.DGF, zorder=8)
    ax.text(0.99, min(fy) - 0.012, "speed variants", ha="right", va="top", fontsize=FS["annot"], color=S.DGF,
            style="italic", alpha=0.9, zorder=7, transform=transforms.blended_transform_factory(ax.transAxes,
                                                                                               ax.transData))
    ax.scatter([xs], [ys], s=250, marker="*", color=S.DGF, zorder=8, edgecolor="white", linewidth=1.0)
    # centered over the DGF points (log-x midpoint)
    xc = 10 ** ((np.log10(fx.min()) + np.log10(fx.max())) / 2)
    ax.annotate("DeepGeneFinder", (xc, fy.max()), xytext=(0, 19), textcoords="offset points", ha="center",
                va="bottom", fontweight="bold", fontsize=FS["label"], color=S.DGF, zorder=9)
    # direction cue: drawn in main() once the axes size is final
    ax.set_xscale("log")
    xlo = min(rt[k]["mbp_per_s"] for k, _, _ in CALLERS)
    ax.set_xlim(xlo / 4, 3 * float(fx.max()))
    ylo = min(cp[k]["P2"]["F1"] for k, _, _ in CALLERS)
    ax.set_ylim(ylo - 0.03, max(fy) + 0.05)   # room for '128' and the DGF name above the star
    ax.tick_params(labelsize=FS["tick"])
    ax.set_xlabel("Throughput (Mbp s$^{-1}$)", fontsize=FS["axis"])
    ax.set_ylabel("F$_1$ (MEGAHIT contigs)", fontsize=FS["axis"])
    ax.grid(True, which="major", axis="y", lw=0.3, alpha=0.3)
    _spine(ax)


def panel_b(ax, cp):
    _head(ax, "b", "")
    rows = [("DGF", "DeepGeneFinder", S.DGF, cp[DGF_ROW]["P2"])] + [(k, lab, c, cp[k]["P2"]) for k, lab, c in CALLERS]
    ps, rs = [r[3]["P"] for r in rows], [r[3]["R"] for r in rows]
    lim_r = (min(rs) - 0.05, max(rs) + 0.125)  # room right of the top cluster for its level labels
    lim_p = (min(ps) - 0.03, max(ps) + 0.03)
    rr = np.linspace(*lim_r, 300)
    for f in (0.70, 0.80, 0.90):
        pp = f * rr / (2 * rr - f)
        ok = (pp >= lim_p[0]) & (pp <= lim_p[1]) & (2 * rr > f)
        ax.plot(rr[ok], pp[ok], color="#cccccc", lw=0.6, ls=(0, (4, 3)), zorder=1)
        r_top = f * lim_p[1] / (2 * lim_p[1] - f)  # where the contour leaves the top edge, else the left edge
        p_left = f * lim_r[0] / (2 * lim_r[0] - f) if 2 * lim_r[0] > f else np.inf
        if lim_r[0] + 0.004 <= r_top <= lim_r[1] - 0.004:
            # start the label where the line has dropped below the text
            p_h = lim_p[1] - 0.022 * (lim_p[1] - lim_p[0])
            r_h = f * p_h / (2 * p_h - f) if 2 * p_h > f else r_top
            xy, ha, va = (max(r_top, r_h) + 0.004, lim_p[1] - 0.002), "left", "top"
        elif lim_p[0] <= p_left <= lim_p[1] - 0.01:
            xy, ha, va = (lim_r[0] + 0.002, p_left + 0.002), "left", "bottom"
        else:
            continue
        ax.text(*xy, f"F$_1$ = {f:.2f}", fontsize=7.0,  # 7 pt, so the F1 subscript prints at ~5 pt
                 color="#9a9a9a", ha=ha, va=va, zorder=2,
                 bbox=dict(fc="white", ec="none", pad=0.8))  # clear of the dashed line
    for k, lab, c, m in rows:
        p, r = m["P"], m["R"]
        POINTS[f"b: {lab}"] = {"P2_P": p, "P2_R": r, "P2_F1": m["F1"]}
        dgf = k == "DGF"
        ax.scatter([r], [p], s=250 if dgf else 52, marker="*" if dgf else "o", color=c, zorder=8 if dgf else 6,
                   edgecolor="white", linewidth=1.0 if dgf else 0.8)
        dx, dy, ha, va = OFF_B[k]
        va = "center_baseline" if va == "center" else va  # "center" sets the names slightly high
        ax.annotate(lab, (r, p), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontsize=FS["label"] if dgf else FS["annot"], fontweight="bold" if dgf else "normal",
                    color=S.DGF if dgf else _dark(c), zorder=9,
                    bbox=dict(fc="white", ec="none", pad=0.15))  # a dashed contour never runs through a name
    ax.set_xlim(*lim_r)
    ax.set_ylim(*lim_p)
    ax.set_xlabel("Recall (MEGAHIT contigs)", fontsize=FS["axis"])
    ax.set_ylabel("Precision (MEGAHIT contigs)", fontsize=FS["axis"])
    ax.tick_params(labelsize=FS["tick"])
    ax.grid(True, lw=0.3, alpha=0.3)
    _spine(ax)


def main():
    cp, rt, var = load()
    FS.update(FIG_FS)
    fig = plt.figure(figsize=(S.TEXTWIDTH_IN, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.36)
    ax_a = fig.add_subplot(gs[0, 0])
    panel_a(ax_a, cp, rt, var)
    panel_b(fig.add_subplot(gs[0, 1]), cp)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.95, bottom=0.15)
    # panel a direction cue: two arrows of equal physical length
    pos = ax_a.get_position()
    aspect = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    ox, oy, hx = 0.82, 0.085, 0.155
    vy = hx * aspect
    ar = dict(arrowstyle="-|>", color="#9a9a9a", lw=1.2, shrinkA=0, shrinkB=0)
    ax_a.annotate("", xy=(ox + hx, oy), xytext=(ox, oy), xycoords="axes fraction", arrowprops=ar)
    ax_a.annotate("", xy=(ox, oy + vy), xytext=(ox, oy), xycoords="axes fraction", arrowprops=ar)
    ax_a.text(ox + hx / 2, oy + 0.03, "speed", transform=ax_a.transAxes, fontsize=FS["annot"], color="#8a8a8a",
              ha="center", style="italic")
    ax_a.text(ox - 0.033, oy + vy / 2, "accuracy", transform=ax_a.transAxes, fontsize=FS["annot"],
              color="#8a8a8a", rotation=90, va="center", ha="center", style="italic")
    S.save(fig, NAME)
    POINTS["sources"] = {"F1_P_R": "data/cami/cami_p012.json sets.megahit_novel_genus.all (P2)",
                         "throughput": f"data/cami/{RT_FILE} sets.megahit (mbp_per_s)",
                         "speed_variants": "data/cami/variants/results/megahit_novel_genus.json (P2) and "
                                           f"{os.path.relpath(VAR_CALLS, PAPER)}/megahit/dgf_cpp_<variant>_v3.npz "
                                           "metadata (mbp_per_s)"}
    with open(os.path.join(S.FIGOUT, f"{NAME}.json"), "w") as f:
        json.dump(POINTS, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
