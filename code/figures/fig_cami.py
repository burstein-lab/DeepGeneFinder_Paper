"""CAMI II marine: the callers, colors, line styles and contig-length strata of fig_cami_length_ed.py.

Glimmer3, Balrog and GeneLM are drawn once score_cami.py has scored their calls; _pr_common.py repeats the line styles.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style_classic as S  # noqa: E402

PAPER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DGF_KEY = "DGF lean_cl1_edge + v3 bundle"
# (cami_p012 caller, runtime.json row, label, color, line style)
CALLERS = [(DGF_KEY, "DGF v3", "DeepGeneFinder", S.DGF, "-"),
           ("Prodigal meta", "Prodigal meta", "Prodigal (meta)", S.PRODM, "-."),
           # one model trained on all contigs of the assembly
           ("Prodigal single", "Prodigal single", "Prodigal (single)", S.PROD, (0, (6, 2))),
           ("MetaGeneMark2", "MetaGeneMark2", "MetaGeneMark-2", S.MGM, (0, (3, 1, 1, 1))),
           ("GeneMarkS-2", "GeneMarkS-2", "GeneMarkS-2", S.GMS, ":"),
           ("FragGeneScan", "FragGeneScan", "FragGeneScan", S.FGS, "--")]
# drawn only when score_cami.py has scored their calls
LATE = [("Glimmer3", "Glimmer3", "Glimmer3", S.GLIM, (0, (3, 1, 1, 1, 1, 1))),  # g3-iterated
        ("Balrog", "Balrog", "Balrog", S.BAL, (0, (1, 1))), ("GeneLM", "GeneLM", "GeneLM", S.GENELM, (0, (5, 1)))]
STRATA = ["<1kb", "1-2kb", "2-5kb", "5-20kb", "20-100kb", ">=100kb"]
TICK = {"<1kb": "<1", "1-2kb": "1\N{EN DASH}2", "2-5kb": "2\N{EN DASH}5", "5-20kb": "5\N{EN DASH}20", "20-100kb": "20\N{EN DASH}100", ">=100kb": "\N{GREATER-THAN OR EQUAL TO}100"}


def callers_of(st):
    """The callers with calls in this set: the fixed list, then Glimmer3 / Balrog / GeneLM once scored."""
    have = st["all"]["callers"]
    return [c for c in CALLERS if c[0] in have] + [c for c in LATE if c[0] in have]
