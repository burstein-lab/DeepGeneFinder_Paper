"""Classic figure style (a variant of _style.py): rcParams, palette, save() and supp_style()."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# renders go to paper/figures/ unless $DGF_FIGDIR is set
FIGOUT = os.environ.get("DGF_FIGDIR",
                        os.path.abspath(os.path.join(HERE, "..", "..", "paper", "figures")))
os.makedirs(FIGOUT, exist_ok=True)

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
# Figures are included at natural size, so the sizes here are the printed sizes. TEXTWIDTH_IN is the widest
# figure; PT is the type scale (the rcParams sizes above are fallbacks).
TEXTWIDTH_IN = 6.40
PT = dict(letter=8.0, title=7.0, axis=7.0, header=7.0, label=6.5, tick=6.5, annot=6.0, note=6.0)

# --- palette (one source of truth) ------------------------------------------------------
# DGF in one blue family; a tool family shares a hue: darker = self-training, lighter = pretrained / meta.
DGF = "#16324f"    # DeepGeneFinder flagship (cl1)  - dark navy
PROD = "#d55e00"   # Prodigal single (self-train)   - dark orange   [Prodigal family]
PRODM = "#eaa430"  # Prodigal meta (pretrained)     - amber
GLIM = "#8c6d31"   # Glimmer3         - olive-brown
FGS = "#7b5ea7"    # FragGeneScan     - purple
BAL = "#a61d4c"    # Balrog           - crimson
GENELM = "#d1409a"  # GeneLM          - magenta
GMS = "#1b7a4b"    # GeneMarkS-2 (self-train)       - dark green    [GeneMark family]
MGM = "#74c69d"    # MetaGeneMark-2 (pretrained)    - light green   [GeneMark family]

# DGF speed presets, dark (flagship) to light (fastest)
DGF_FRONTIER = {
    "cl1": "#12283f", "c048": "#1f4e78", "c032": "#2f6f9f", "c016w24": "#4f97c4",
    "c008w24": "#7fb3d5", "c008w12": "#a6cde4", "c004w16": "#cfe4f2",
}


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(os.path.join(FIGOUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png/.svg")


# --- Extended Data figures: authored at print size --------------------------------------------
# Extended Data style: 5-7 pt text, open top/right spines, light horizontal grid
def supp_style():
    plt.rcParams.update({
        "font.size": PT["label"], "axes.titlesize": PT["title"], "axes.labelsize": PT["axis"],
        "xtick.labelsize": PT["tick"], "ytick.labelsize": PT["tick"], "legend.fontsize": PT["label"],
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 3.0, "axes.labelpad": 2.5,
        "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panel_label(ax, letter, x=-0.10, y=1.02):
    """Bold lowercase panel letter at the axes' top-left."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=PT["letter"], fontweight="bold",
            va="bottom", ha="left")


def hgrid(ax):
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
