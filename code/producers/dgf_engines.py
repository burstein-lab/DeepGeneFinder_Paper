"""The C++/TensorRT engines the runtime producers time: the fp16 engines `gene-finder deploy` built for this GPU.

Engines live under <repo>/outputs/rt_engines/<gpu-key>/<ckpt>/. `sidecar(v)` is the deployed sidecar as shipped
(re-ranker on); `local_cmd(cmd)` maps a recorded dgf_infer command line to this machine."""

from __future__ import annotations

import json
import os
import re
import shlex
import sys

_HD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HD))  # code/ (dgf_models)
import dgf_models  # noqa: E402
import paths  # noqa: E402

REPO = dgf_models.REPO
sys.path.insert(0, REPO)

FRONTIER = dict(dgf_models.MODELS)  # role name -> stem of the active set (DGF_MODEL_SET)


def engine_dir(variant: str) -> str:
    from gene_finder.inference.deploy import gpu_info

    return os.path.join(REPO, "outputs", "rt_engines", gpu_info(0)["key"], FRONTIER[variant])


def sidecar(variant: str) -> str:
    stem = FRONTIER[variant]
    src = os.path.join(engine_dir(variant), stem + ".singlepass.json")
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} missing: run `gene-finder deploy --ckpt "
                                f"{os.path.relpath(dgf_models.ckpt(stem), REPO)}`")
    side = json.load(open(src))
    if side.get("export_config", {}).get("precision") != "fp16":
        raise SystemExit(f"{src}: precision {side.get('export_config', {}).get('precision')!r}, expected fp16")
    problem = dgf_models.sidecar_reranker_problem(side, src)
    if problem:  # else dgf_infer warns, disables the re-ranker and the run times the wrong configuration
        raise SystemExit(f"{src}: {problem}")
    return src


def local_cmd(cmd: str) -> list[str]:
    """A recorded dgf_infer command line as an argument list for this machine.

    Maps $DGF_REPO / $PAPER_REPO to the two repositories, dgf_infer to $DGF_INFER when set, the engine directory to
    this GPU's and the pre-release flag --meta to --no-gbm. The models must be deployed for this GPU first."""
    from gene_finder.inference.deploy import gpu_info

    key = gpu_info(0)["key"]
    out = []
    for a in shlex.split(cmd):
        a = os.path.expandvars(a.replace("$PAPER_REPO", paths.PAPER_ROOT).replace("$DGF_REPO", REPO))
        if not out and os.path.basename(a) == "dgf_infer":
            a = os.environ.get("DGF_INFER") or a
        a = re.sub(r"(/outputs/rt_engines/)[^/]+/", lambda m: m.group(1) + key + "/", a)
        if a.endswith(".singlepass.json") and not os.path.exists(a):
            raise FileNotFoundError(f"{a} missing: deploy the model for this GPU "
                                    "(`gene-finder deploy --ckpt <stem>.pt`)")
        out.append("--no-gbm" if a == "--meta" else a)
    return out
