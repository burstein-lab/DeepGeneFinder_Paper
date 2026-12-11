"""Shared axis limits, ticks and caller line styles of the precision-recall figures (Extended Data Figs 2 and 5).

Axes fit the drawn operating points with a small margin, on a 0.05 grid.
"""
import numpy as np

# caller line styles by legend label (as in fig_cami.py)
LS = {"DeepGeneFinder (scores only)": "-", "Prodigal (meta)": "-.", "Prodigal (single)": (0, (6, 2)),
      "MetaGeneMark-2": (0, (3, 1, 1, 1)), "GeneMarkS-2": ":", "Glimmer3": (0, (3, 1, 1, 1, 1, 1)),
      "GeneLM": (0, (5, 1))}
LW_DGF, LW_OTHER = 1.8, 1.1  # line widths


def limits(recalls, precisions, xlo=0.5, pad=0.02):
    """(xhi, ylo) from the operating points: recall up to the last point + pad, precision down to the lowest - pad."""
    xhi = min(1.0, np.ceil((max(recalls) + pad) * 20) / 20)
    ylo = max(0.0, np.floor((min(precisions) - pad) * 20) / 20)
    return xhi, ylo


def ticks(ax):
    """Recall and precision ticks every 0.1 (0.05 for a precision range of 0.25 or less), with a grid on both axes."""
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(MultipleLocator(0.05 if hi - lo <= 0.26 else 0.1))
    ax.xaxis.grid(True)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
