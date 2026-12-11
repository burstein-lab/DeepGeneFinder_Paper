#!/usr/bin/env python
"""Extended Data Table 4: exact-boundary F1 on the 175 archaeal genomes (one per genus), overall and by NCBI class.

Mean +- s.d. among genomes; one row per class with >= 5 genomes, the rest pooled as Other (an unclassified class
falls back to the phylum). Reads data/archaea/f1_archaea175.json and manifests/archaea_one_per_genus_175.csv; writes
paper/tab_aoa_ed_short.tex and the Source Data data/archaea/ed_table4/a_summary.tsv and a_per_genome.tsv.

    python code/archaea/make_ed_table.py [--outdir DIR] [--srcdir DIR]
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths  # noqa: E402
from make_archaea_f1 import taxonomy  # noqa: E402  (same directory)

A = os.path.join(paths.DATA, "archaea")
MIN_ROW = 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=paths.PAPER, help="where tab_aoa_ed_short.tex goes (default: paper/)")
    ap.add_argument("--srcdir", default=os.path.join(A, "ed_table4"),
                    help="where the Source Data TSVs go (default: data/archaea/ed_table4/)")
    a = ap.parse_args()
    arc = json.load(open(os.path.join(A, "f1_archaea175.json")))
    tax = taxonomy()
    d = pd.DataFrame([{"stem": g["genome"], "exact": g["exact"][2], "stop": g["stop"][2]} for g in arc["per_genome"]])
    d = d.set_index("stem").join(tax[["phylum", "cls"]])
    d["grp"] = d.cls.where(d.cls != "unclassified", d.phylum)
    n = d.grp.value_counts()
    g = d[d.grp.map(n) >= MIN_ROW].groupby("grp").agg(n=("exact", "size"), exact=("exact", "mean"),
                                                         exact_sd=("exact", "std"),
                                                         stop=("stop", "mean")).sort_values("n", ascending=False)
    other = d[d.grp.map(n) < MIN_ROW]
    arc_sd = float(d.exact.std())

    # Source Data
    os.makedirs(a.srcdir, exist_ok=True)
    pg = []
    for x in arc["per_genome"]:
        t = tax.loc[x["genome"]]
        pg.append(dict(set="archaea_one_per_genus", genome=x["genome"], accession=t.acc, phylum=t.phylum, cls=t.cls,
                       table_row=d.grp[x["genome"]] if d.grp[x["genome"]] in g.index else "Other",
                       reference_genes=x["n_gt"], calls=x["n_pred"], gc=round(x["gc"], 4),
                       exact_P=x["exact"][0], exact_R=x["exact"][1], exact_F1=x["exact"][2]))
    pd.DataFrame(pg).to_csv(os.path.join(a.srcdir, "a_per_genome.tsv"), sep="\t", index=False)
    a_rows = [dict(row="Archaea, one per genus", n=arc["n"], exact=arc["exact_macro"][2], exact_sd=arc_sd)]
    a_rows += [dict(row=name, n=int(r.n), exact=r.exact, exact_sd=r.exact_sd) for name, r in g.iterrows()]
    a_rows += [dict(row="Other", n=len(other), exact=float(other.exact.mean()), exact_sd=float(other.exact.std()))]
    pd.DataFrame(a_rows).to_csv(os.path.join(a.srcdir, "a_summary.tsv"), sep="\t", index=False)

    # LaTeX table
    SA = [r"\begin{tabular}[t]{@{}lrc@{}}", r"\toprule", r"Class & $n$ & F$_1$ \\", r"\midrule",
          f"All & {arc['n']} & {arc['exact_macro'][2]:.3f} $\\pm$ {arc_sd:.3f} \\\\"]
    SA += [f"\\quad {name} & {int(r.n)} & {r.exact:.3f} $\\pm$ {r.exact_sd:.3f} \\\\" for name, r in g.iterrows()]
    SA += [f"\\quad Other & {len(other)} & {other.exact.mean():.3f} $\\pm$ {other.exact.std():.3f} \\\\"]
    SA += [r"\bottomrule", r"\end{tabular}"]
    # \mbox: a table too wide for the page shows as an overfull box
    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, "tab_aoa_ed_short.tex")
    open(out, "w").write("\n".join([r"\mbox{%"] + SA + [r"}"]) + "\n")
    print(f"wrote {out}, {a.srcdir}/a_summary.tsv, {a.srcdir}/a_per_genome.tsv")


if __name__ == "__main__":
    main()
