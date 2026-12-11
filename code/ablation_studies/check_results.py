"""Check that the paper's ablation inputs equal the vendored run records (CPU, no package needed).

Checks data/species_out/window_grid.json against data/ablation_studies/window_grid/ (CONCLUSION.md,
missing_results.json); with --params (needs torch + bioenc) also the screen models' parameter counts.

    python code/ablation_studies/check_results.py [--params]
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import paths  # noqa: E402

REC = os.path.join(paths.DATA, "ablation_studies")
fails = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


# ---- (a) window grid ----------------------------------------------------------------------------------------------
grid = json.load(open(os.path.join(paths.DATA, "species_out", "window_grid.json")))
conc = open(os.path.join(REC, "window_grid", "CONCLUSION.md")).read()
table = conc[conc.index("| tier |"):conc.index("*(13 of 15")].replace("**", "")
first_run = {k: float(v) for k, v in re.findall(r"((?:up|start|end|down)(?:\+(?:up|start|end|down))*) (0\.\d{4})", table)}
miss = json.load(open(os.path.join(REC, "window_grid", "missing_results.json")))["results"]
check(len(first_run) == 13, f"CONCLUSION.md lists 13 combinations ({len(first_run)})")
for k, v in grid["screen"].items():
    src = first_run[k] if v["run"] == "2026-06-22" else miss[k]["F1"]
    check(v["F1"] == src, f"grid {k:18s} {v['F1']} == record {src}")
check(grid["replicate"]["up+start"]["F1"] == miss["up+start"]["F1"],
      f"grid replicate up+start {grid['replicate']['up+start']['F1']} == missing_results.json")

# ---- (b) parameter counts -----------------------------------------------------------------------------------------
if "--params" in sys.argv[1:]:
    sys.path.insert(0, HERE)
    from screen_models import GridModel
    for k, v in miss.items():
        n = sum(p.numel() for p in GridModel(towers=tuple(k.split("+"))).parameters())
        check(round(n / 1e6, 3) == v["params_M"], f"GridModel {k} {n:,} params == {v['params_M']} M")

print(f"\n{len(fails)} failure(s)")
sys.exit(1 if fails else 0)
