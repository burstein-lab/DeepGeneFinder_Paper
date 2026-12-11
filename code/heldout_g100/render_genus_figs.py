#!/usr/bin/env python
"""Genus-panel figure stage: the Extended Data precision-recall figure pr_supp_genus.{pdf,png,svg} (fig_pr_supp.py).

Env: DGF_OUTDIR (heldout_g100/out).

    render_genus_figs.py"""

def render_supp():

    import json
    import os
    import sys

    OUT = os.environ["DGF_OUTDIR"]
    _HERE = os.path.dirname(os.path.abspath(__file__))
    PAPER = os.environ.get("DGF_PAPER_DIR", os.path.normpath(os.path.join(_HERE, "..", "..")))
    FIGSAVE = os.path.join(PAPER, "paper", "figures")
    sys.path.insert(0, os.path.join(PAPER, "code", "figures"))
    sys.path.insert(0, os.path.join(PAPER, "code"))


    def main():
        import matplotlib  # noqa
        matplotlib.use("Agg")
        import _style as S  # noqa: E402

        def load(name):
            p = os.path.join(OUT, name)
            return json.load(open(p)) if os.path.exists(p) else None
        S.load = load

        def save(fig, name):
            import matplotlib.pyplot as plt
            for ext in ("pdf", "png", "svg"):
                fig.savefig(os.path.join(FIGSAVE, f"{name}_genus.{ext}"))
            plt.close(fig)
            print(f"  wrote {name}_genus.pdf/.png/.svg")
        S.save = save

        failed = []
        for mod in ("fig_pr_supp",):
            try:
                m = __import__(mod)
                m.main()
            except Exception as e:  # noqa: BLE001
                print(f"  {mod}: FAILED ({type(e).__name__}: {e})")
                failed.append(mod)
        if failed:  # a failed render must fail the build
            raise SystemExit(f"render_supp: {', '.join(failed)} failed")
    main()


def main():
    render_supp()

if __name__ == "__main__":
    main()
