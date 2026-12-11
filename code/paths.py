"""Shared locations outside this repository, each set by an environment variable with a neutral default.

Import with code/ on sys.path (``import paths``); shell scripts use the same names and defaults.

    python code/paths.py          # print the resolved values (and which ones come from the environment)
    python code/paths.py --sh     # the same as `export NAME=value` lines, for a shell: eval "$(python code/paths.py --sh)"

DGF_VENV             Python interpreter with the gene_finder deps (default: the one running this file)
DGF_REPO             clone of the DeepGeneFinder code repo at tag v0.2.4 (default ../DeepGeneFinder)
DGF_MODELS           checkpoints + sidecars of all seven models (default $DGF_REPO/models/genemodel)
DGF_DATA_SPECIES     global result JSONs (default data/species_out; alias DGF_SPECIES_OUT)
DGF_DATA_G100        genus-disjoint 100-genome panel (default data/heldout_g100)
DGF_OUTDIR           output dir of the one producer being run (default: see outdir())
DGF_EXTERNAL         GeneLM, GeneMarkS-2 and MetaGeneMark-2 installs (default external/, git-ignored)
DGF_CONDA            conda root with the dgfbase and balrog2 envs (default $CONDA_PREFIX, else ~/miniconda3)
DGF_WORK             training / development genome corpus (default $DGF_REPO/work)
DGF_RIBORET_DIR      Ribo-RET inputs (default data/ribo_ret/source)
DGF_TUNE_DIR         genomes the length thresholds were tuned on (default $DGF_WORK/ncbi_train_v3)
DGF_EVAL_V3          98-genome development panel (default $DGF_WORK/ncbi_eval_v3)
DGF_LD_LIBRARY_PATH  library dirs dgf_infer needs (TensorRT, arrow), put in front of LD_LIBRARY_PATH (default empty)

build.sh needs only DGF_VENV and DGF_REPO; the others matter only when a producer is re-run.
"""

from __future__ import annotations

import os
import sys

PAPER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # this repository
CODE = os.path.join(PAPER_ROOT, "code")
DATA = os.path.join(PAPER_ROOT, "data")
PAPER = os.path.join(PAPER_ROOT, "paper")


def _env(name: str, default: str, *aliases: str) -> str:
    for n in (name, *aliases):
        if os.environ.get(n):
            return os.environ[n]
    return default


VENV = _env("DGF_VENV", sys.executable or "python3")
REPO = os.path.abspath(_env("DGF_REPO", os.path.join(os.path.dirname(PAPER_ROOT), "DeepGeneFinder")))
MODELS = _env("DGF_MODELS", os.path.join(REPO, "models", "genemodel"))
SPECIES_OUT = _env("DGF_DATA_SPECIES", os.path.join(DATA, "species_out"), "DGF_SPECIES_OUT")
G100 = _env("DGF_DATA_G100", os.path.join(DATA, "heldout_g100"))
G100_OUT = os.path.join(G100, "out")
EXTERNAL = _env("DGF_EXTERNAL", os.path.join(PAPER_ROOT, "external"))
CONDA = _env("DGF_CONDA", os.environ.get("CONDA_PREFIX") or os.path.expanduser("~/miniconda3"))
WORK = _env("DGF_WORK", os.path.join(REPO, "work"))
RIBORET = _env("DGF_RIBORET_DIR", os.path.join(DATA, "ribo_ret", "source"))
TUNE_DIR = _env("DGF_TUNE_DIR", os.path.join(WORK, "ncbi_train_v3"))
EVAL_V3 = _env("DGF_EVAL_V3", os.path.join(WORK, "ncbi_eval_v3"))
LD_LIBRARY_PATH = _env("DGF_LD_LIBRARY_PATH", "")


def outdir(family: str = "species") -> str:
    """$DGF_OUTDIR, else the family's default: "species" (data/species_out) or "g100" (data/heldout_g100/out)."""
    return os.environ.get("DGF_OUTDIR") or {"species": SPECIES_OUT, "g100": G100_OUT}[family]


def ld_env(env: dict | None = None) -> dict:
    """Copy of `env` (default os.environ) with the existing DGF_LD_LIBRARY_PATH dirs in front of LD_LIBRARY_PATH."""
    env = dict(os.environ if env is None else env)
    extra = [d for d in LD_LIBRARY_PATH.split(":") if d and os.path.isdir(d)]
    env["LD_LIBRARY_PATH"] = ":".join(extra + [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p])
    return env


_EXPORTS = {"DGF_VENV": VENV, "DGF_REPO": REPO, "DGF_MODELS": MODELS, "DGF_DATA_SPECIES": SPECIES_OUT, "DGF_DATA_G100": G100,
            "DGF_EXTERNAL": EXTERNAL, "DGF_CONDA": CONDA, "DGF_WORK": WORK, "DGF_TUNE_DIR": TUNE_DIR,
            "DGF_EVAL_V3": EVAL_V3, "DGF_RIBORET_DIR": RIBORET, "DGF_LD_LIBRARY_PATH": LD_LIBRARY_PATH}

if __name__ == "__main__":
    for k, v in _EXPORTS.items():
        if "--sh" in sys.argv[1:]:
            print(f"export {k}='{v}'")
        else:
            print(f"{k:20s} {v}{'   (env)' if os.environ.get(k) else ''}")
