"""Shared plotting style and data loaders for the paper figures.

load() reads data/species_out/ ($DGF_SPECIES_OUT); save() writes PDF, PNG and SVG to paper/figures/ ($DGF_FIGDIR).
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIGOUT = os.environ.get("DGF_FIGDIR",
                        os.path.abspath(os.path.join(HERE, "..", "..", "paper", "figures")))
os.makedirs(FIGOUT, exist_ok=True)
# JSON source of load() (heldout_g100/render_genus_figs.py replaces S.load)
OUT = os.environ.get("DGF_SPECIES_OUT", os.path.join(HERE, "..", "..", "data", "species_out"))

plt.rcParams.update({
    "font.family": "sans-serif",  # 5-7 pt sans-serif figure text (PT below)
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

# --- authoring at print size -------------------------------------------------------------
# Figures are included at natural size, so PT holds the printed sizes; the rcParams sizes above are fallbacks.
TEXTWIDTH_IN = 6.40
PT = dict(letter=8.0, title=7.0, axis=7.0, header=7.0, label=6.5, tick=6.5, annot=6.0, note=6.0)
TICK_PT = 6.5  # tick labels; 5-7 pt

# --- palette (one source of truth) ------------------------------------------------------
# A tool family shares a hue: darker = self-training, lighter = pretrained/meta; singletons get distinct hues.
DGF = "#16324f"    # DeepGeneFinder flagship (cl1)  - dark navy
PROD = "#d55e00"   # Prodigal single (self-train)   - dark orange   [Prodigal family]
PRODM = "#f0882f"  # Prodigal meta (pretrained)     - lighter orange (same hue as single) [Prodigal family]
GLIM = "#8c6d31"   # Glimmer3         - olive-brown
FGS = "#7b5ea7"    # FragGeneScan     - purple
BAL = "#a61d4c"    # Balrog           - crimson
GENELM = "#d1409a"  # GeneLM          - magenta
GMS = "#1b7a4b"    # GeneMarkS-2 (self-train)       - dark green    [GeneMark family]
MGM = "#74c69d"    # MetaGeneMark-2 (pretrained)    - light green   [GeneMark family]
GREY = "#6b6b6b"


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(os.path.join(FIGOUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png/.svg")


# --- Extended Data figures: authored at print size --------------------------------------------
# Extended Data figures call supp_style() before drawing.
def supp_style():
    plt.rcParams.update({
        "font.size": PT["label"], "axes.titlesize": PT["title"], "axes.labelsize": PT["axis"],
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": PT["label"],
        "axes.linewidth": 0.8, "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 7.0, "axes.labelpad": 2.5,
        "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
