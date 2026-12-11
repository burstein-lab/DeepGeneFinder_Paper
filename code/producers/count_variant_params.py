"""Parameter counts of the released model, the CAMI II speed variants and the neural baselines (Extended Data Table 3).

    python code/producers/count_variant_params.py        # CPU only, a few seconds

DGF checkpoints are counted as loaded by gene_finder's checkpoint_loader; Balrog (geneTCN + tisTCN) and GeneLM (CDS
and TIS DNABERT models) from the weights their CAMI II runs loaded, each in its own environment. Writes
data/species_out/variant_params.json (read by code/cami/build_tables.py).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import paths  # noqa: E402

PAPER_ROOT = paths.PAPER_ROOT
REPO = paths.REPO
# must hold the released model and the speed presets (DATA.md)
MODELS = os.environ.get("DGF_MODELS", os.path.join(REPO, "models", "genemodel"))
OUT_JSON = os.path.join(PAPER_ROOT, "data", "species_out", "variant_params.json")

RELEASED = "lean_cl1_edge"
BALROG_PY = os.path.join(paths.CONDA, "envs", "balrog2", "bin", "python")
BALROG_HUB = os.path.join(PAPER_ROOT, "data", "cami", "work", "balrog_tmp", "Markusjsommer_balrog_models_main")
GENELM_DIR = os.environ.get("DGF_GENELM_DIR", os.path.join(paths.EXTERNAL, "GeneLM", "run-as-script"))
BALROG_CODE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import hubconf
print(json.dumps({n: sum(p.numel() for p in getattr(hubconf, n)().parameters()) for n in ("geneTCN", "tisTCN")}))
"""
GENELM_CODE = """
import json, re, sys
from transformers import AutoModelForSequenceClassification as A
src = open(sys.argv[1] + "/genelm/core.py").read()
names = re.findall(r'model_(?:cds|tis)_checkpoint = "([^"]+)"', src)
assert len(names) == 2, names
print(json.dumps({n: sum(p.numel() for p in A.from_pretrained(n).parameters()) for n in names}))
"""


def count_external(py, code, arg, env=None):
    import subprocess

    out = subprocess.run([py, "-c", code, arg], capture_output=True, text=True, check=True,
                         env={**os.environ, **(env or {})}).stdout
    models = json.loads(out.strip().splitlines()[-1])
    return {"params": sum(models.values()), "models": models}
# speed variants as in build_tables.MAIN_VARIANTS, with a short tag
VARIANTS = [("lean_cl1_edge_fast_c048", "FortyEight"), ("lean_cl1_edge_fast_c016w24", "Sixteen"),
            ("lean_cl1_edge_fast_c004w16", "Four")]


def count(stem):
    import torch
    from gene_finder.inference.checkpoint_loader import load_model

    r = load_model(os.path.join(MODELS, f"{stem}.pt"), device="cpu")
    m = next(x for x in (r if isinstance(r, tuple) else (r,)) if isinstance(x, torch.nn.Module))
    ck = torch.load(os.path.join(MODELS, f"{stem}.pt"), map_location="cpu", weights_only=False)
    cfg = ck["config"]["model"]
    cfg = cfg.get("params", cfg)
    return {"params": int(sum(p.numel() for p in m.parameters())), "tower_dim": cfg.get("tower_dim"),
            "upstream_bp": cfg.get("upstream_bp"), "start_bp": cfg.get("orf_head_bp")}


def main():
    sys.path.insert(0, REPO)
    res = {s: count(s) for s in [RELEASED] + [v for v, _ in VARIANTS]}
    mm = json.load(open(os.path.join(PAPER_ROOT, "data", "species_out", "model_matrix.json")))["measured"]
    assert res[RELEASED]["params"] == mm["cl1"]["params"], (res[RELEASED], mm["cl1"]["params"])
    for stem, key in [("lean_cl1_edge_fast_c048", "c048"), ("lean_cl1_edge_fast_c016w24", "c016w24")]:
        assert res[stem]["params"] == mm[key]["params"], (stem, res[stem], mm[key]["params"])
    # (encoder width, upstream bp, start bp) as labeled in the tables
    want = {RELEASED: (128, 90, 60), "lean_cl1_edge_fast_c048": (48, 90, 60),
            "lean_cl1_edge_fast_c016w24": (16, 24, 16), "lean_cl1_edge_fast_c004w16": (4, 16, 8)}
    for stem, w in want.items():
        got = (res[stem]["tower_dim"], res[stem]["upstream_bp"], res[stem]["start_bp"])
        assert got == w, (stem, got, w)
    res["Balrog"] = count_external(BALROG_PY, BALROG_CODE, BALROG_HUB)
    res["GeneLM"] = count_external(os.path.join(GENELM_DIR, ".genelm_env", "bin", "python"), GENELM_CODE, GENELM_DIR,
                                   env={"HF_HUB_OFFLINE": "1"})
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(res, open(OUT_JSON, "w"), indent=1)
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
