"""The single DGF model-set switch: maps the paper's role names (cl1, c048 .. c004w16) to checkpoint stems.

    DGF_MODEL_SET=edge    (default, the only set) cl1 = lean_cl1_edge, cXXX = lean_cl1_edge_fast_cXXX
    DGF_BACKEND=cpp       (default) score through the deployed C++/TensorRT engine (dgf_infer, fp16): code/dgf_cpp.py
    DGF_BACKEND=python    score through the PyTorch pipeline (bf16)

Checkpoints and sidecars come from $DGF_MODELS (default $DGF_REPO/models/genemodel), engines from
$DGF_REPO/outputs/rt_engines/; producers resolve paths through ckpt / asset. Both backends re-rank contigs >= 100 kb
only (gbm_min_len).
"""
from __future__ import annotations

import os

PAPER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get("DGF_REPO", os.path.join(os.path.dirname(PAPER_ROOT), "DeepGeneFinder"))
MODEL_DIR = os.environ.get("DGF_MODELS", os.path.join(REPO, "models", "genemodel"))  # all seven models (DATA.md)
SET_DIRS = {"edge": MODEL_DIR}

KEYS = ("cl1", "c048", "c032", "c016w24", "c008w24", "c008w12", "c004w16")
SETS = {
    "edge": {k: ("lean_cl1_edge" if k == "cl1" else f"lean_cl1_edge_fast_{k}") for k in KEYS},
}
MODEL_SET = os.environ.get("DGF_MODEL_SET", "edge")
if MODEL_SET not in SETS:
    raise SystemExit(f"DGF_MODEL_SET={MODEL_SET!r}: expected one of {sorted(SETS)}")
MODELS = dict(SETS[MODEL_SET])           # role name -> checkpoint stem, in paper order
STEMS = list(MODELS.values())
KEY_OF = {v: k for k, v in MODELS.items()}  # stem -> role name
BACKEND = os.environ.get("DGF_BACKEND", "cpp")
if BACKEND not in ("cpp", "python"):
    raise SystemExit(f"DGF_BACKEND={BACKEND!r}: expected cpp or python")


def stem(key: str) -> str:
    """Role name ('cl1', 'c032', ...) or a stem -> the checkpoint stem of the active set."""
    return MODELS.get(key, key)


def set_of(s: str) -> str | None:
    """Stem (or role name) -> the model set it belongs to ('edge'), None if it is not a released model."""
    s = stem(s)
    for name, mp in SETS.items():
        if s in mp.values():
            return name
    return None


def model_dir(set_name: str | None = None) -> str:
    """The directory a model set's checkpoints + sidecars live in (default: the active set)."""
    return SET_DIRS[set_name or MODEL_SET]


def asset(key: str, ext: str = ".pt") -> str:
    """<model dir>/<stem><ext> for a role name or a stem."""
    s = stem(key)
    return os.path.join(model_dir(set_of(s) or "edge"), s + ext)


def ckpt(key: str) -> str:
    return asset(key, ".pt")


def thresholds(key: str) -> str:
    return asset(key, ".thresholds.json")


def reranker(key: str) -> str:
    return asset(key, ".reranker.bin")


def gbm_min_len(key: str, backend: str | None = None) -> int:
    """Minimum contig length the GBM re-ranks: the sidecar's auto_gbm_min_len, else 100 kb (cpp) or 0 (python)."""
    import json  # noqa: PLC0415

    rec = (json.load(open(thresholds(key))).get("gbm_tuning") or {}).get("auto_gbm_min_len")
    if rec is not None:
        return int(rec)
    return 100000 if (backend or BACKEND) == "cpp" else 0


def sidecar_reranker_problem(side: dict, sidecar: str) -> str | None:
    """Why an engine sidecar's re-ranker cannot be loaded (its path is missing), or None when it can. A relative path
    is looked up next to the sidecar, where deploy copies it, as dgf_infer does."""
    rr = side.get("reranker")
    if not rr:
        return "no re-ranker in the sidecar"
    if not os.path.exists(rr if os.path.isabs(rr) else os.path.join(os.path.dirname(sidecar), rr)):
        return f"re-ranker {rr} missing (moved model? redeploy or rewrite the sidecar)"
    return None


def cache_tag(key: str) -> str:
    """Prediction-cache dir prefix of a stem (lean_cl1_edge -> DGF_cl1_edge)."""
    return stem(key).replace("lean_", "DGF_", 1)


def short(s: str) -> str:
    """Stem -> a table label: its role name (lean_cl1_edge_fast_c032 -> c032); other stems are returned unchanged."""
    for name, mp in SETS.items():
        for k, v in mp.items():
            if v == s:
                return k if name == MODEL_SET else f"{k} [{name}]"
    return s


def pe_extra_tools(keys=KEYS[1:]) -> str:
    """PE_EXTRA_TOOLS value for pe_stratify_g100.py: every speed variant's +GBM genus cache (the cl1 row is the slot)."""
    return ",".join(f"DGF {k}={cache_tag(k)}_gbm" for k in keys)


def missing_assets(keys=KEYS, engines: bool = True) -> list:
    """Paths a full rerun needs that are absent (checkpoint, sidecars, engine). Empty list = ready."""
    miss = []
    for k in keys:
        for p in (ckpt(k), thresholds(k), reranker(k)):
            if not os.path.exists(p):
                miss.append(p)
        if engines:
            import dgf_cpp  # noqa: PLC0415  (same directory)

            p = dgf_cpp.sidecar_path(k)
            if not os.path.exists(p):
                miss.append(p)
    return miss


def describe() -> str:
    return (f"DGF_MODEL_SET={MODEL_SET} DGF_BACKEND={BACKEND} ({os.path.relpath(model_dir(), REPO)}): "
            + ", ".join(f"{k}={v}" for k, v in MODELS.items()))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if sys.argv[1:] == ["--pe-extra"]:
        print(pe_extra_tools())
        sys.exit(0)
    if sys.argv[1:] == ["--stems"]:
        print(",".join(STEMS))
        sys.exit(0)
    print(describe())
    for k in KEYS:
        print(f"  {k:8s} {ckpt(k)}")
    m = missing_assets()
    print("assets: all present" if not m else "MISSING:\n  " + "\n  ".join(m))
    sys.exit(1 if m else 0)
