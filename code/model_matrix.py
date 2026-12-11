"""Producer of the checkpoint facts the Methods and Fig. 1 print (parameter counts, layer shapes).

Reads the released .pt files ($DGF_MODELS, code/dgf_models.py) as zip + pickle index, without torch: parameter counts
and sizes from the file, layer shapes from the tensors, the architecture from the config inside each checkpoint.
Writes data/species_out/model_matrix.json, which make_numbers.py turns into macros.

Usage:  python code/model_matrix.py        (writes data/species_out/model_matrix.json)
"""

from __future__ import annotations

import collections
import io
import json
import os
import pickle
import zipfile

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dgf_models as M  # noqa: E402  (the released checkpoints: lean_cl1_edge + presets)

OUT = os.path.join(HERE, "..", "data", "species_out", "model_matrix.json")

# --- reading a torch checkpoint without torch --------------------------------------------------
# a .pt is a zip of a pickle index plus one blob per storage; unpickling with stubbed classes recovers the shapes
_STORAGE = {
    "FloatStorage": 4, "HalfStorage": 2, "DoubleStorage": 8,
    "LongStorage": 8, "IntStorage": 4, "BFloat16Storage": 2,
}


class _Stub:
    def __init__(self, *a, **k):
        pass


def read_checkpoint(path):
    """-> (config dict, [(param_name, shape, numel, dtype)], file_bytes)."""
    z = zipfile.ZipFile(path)
    pkl = next(n for n in z.namelist() if n.endswith("data.pkl"))
    prefix = pkl.rsplit("data.pkl", 1)[0]
    blob_bytes = {i.filename.split("/")[-1]: i.file_size
                  for i in z.infolist() if f"{prefix}data/" in i.filename}

    class _U(pickle.Unpickler):
        def find_class(self, module, name):
            if name in _STORAGE:
                return name
            if "rebuild_tensor" in name:
                def _rebuild(storage, offset, size, stride, *rest):
                    n = 1
                    for d in size:
                        n *= d
                    return {"__tensor__": True, "shape": tuple(size), "numel": n,
                            "dtype": storage["dtype"]}
                return _rebuild
            if name == "OrderedDict":
                return collections.OrderedDict
            return _Stub

        def persistent_load(self, pid):
            _tag, storage_cls, key, _loc, numel = pid
            return {"key": str(key), "dtype": storage_cls, "numel": numel,
                    "bytes": blob_bytes.get(str(key), 0)}

    obj = _U(io.BytesIO(z.read(pkl))).load()
    state = obj.get("model_state_dict") or obj.get("state_dict") or obj.get("model") or {}
    tensors = [(k, v["shape"], v["numel"], v["dtype"])
               for k, v in state.items()
               if isinstance(v, dict) and v.get("__tensor__")]
    cfg = obj.get("config") or {}
    return cfg, tensors, os.path.getsize(path)


def derive(tensors, p):
    """Architecture facts read from the tensor shapes: kernels, receptive field, start stride, head widths."""
    shp = {k: s for k, s, _n, _d in tensors}

    def _k(name):
        s = shp.get(name)
        return s[-1] if s else None

    up_k = _k("encoders.up.net.0.conv.weight")
    st_k = _k("encoders.start.net.0.conv.weight")
    dil = p.get("non_coding_dilations") or []
    up_layers = sum(1 for k in shp if k.startswith("encoders.up.net.") and k.endswith(".conv.weight"))
    pos_up = shp.get("pos.up.pos_embed")
    pos_st = shp.get("pos.start.pos_embed")
    cls_in = (shp.get("classifier.1.weight") or (None, None))[-1]
    cls_hidden = (shp.get("classifier.1.weight") or (None,))[0]
    cls_hidden2 = (shp.get("classifier.4.weight") or (None,))[0]
    cls_out = (shp.get("classifier.7.weight") or (None,))[0]
    feat = shp.get("feature_proj.0.weight")
    return {
        # the scalar ORF features are projected before the concat
        "feature_proj_in": feat[1] if feat else None,
        "feature_proj_dim": feat[0] if feat else None,
        "classifier_hidden": cls_hidden,
        "classifier_hidden2": cls_hidden2,
        "classifier_out": cls_out,
        "up_kernel": up_k,
        "up_layers": up_layers,
        "up_receptive_field": (1 + (up_k - 1) * sum(dil)) if (up_k and dil) else None,
        "up_positions": pos_up[1] if pos_up else None,
        "start_kernel": st_k,
        "start_positions": pos_st[1] if pos_st else None,
        "start_stride": (p["orf_head_bp"] // pos_st[1]) if (pos_st and p.get("orf_head_bp")) else None,
        "classifier_in": cls_in,
        "pool_concat_dim": (shp.get("pools.up.head_proj.weight") or (None, None))[-1],
    }


def measure(path):
    filename = os.path.basename(path)
    cfg, tensors, nbytes = read_checkpoint(path)
    params = sum(n for _k, _s, n, _d in tensors)
    p = ((cfg.get("model") or {}).get("params") or {})
    return {
        "derived": derive(tensors, p),
        "checkpoint": filename,
        "params": params,
        "bytes": nbytes,
        "n_tensors": len(tensors),
        "tensor_bytes": sum(n * _STORAGE.get(d, 4) for _k, _s, n, d in tensors),
        # architecture as recorded inside the checkpoint
        "towers": p.get("towers"),
        "tower_dim": p.get("tower_dim"),
        "embedding_dim": p.get("embedding_dim"),
        "classifier_hidden_dim": p.get("classifier_hidden_dim"),
        "n_features": p.get("n_features"),
        "head_type": p.get("head_type"),
        "single_pass": p.get("single_pass"),
        "coding_layers": p.get("coding_layers"),
        "non_coding_dilations": p.get("non_coding_dilations"),
        "encoder_norm": p.get("encoder_norm"),
        "coding_norm": p.get("coding_norm"),
        "activation": p.get("activation"),
        "use_se": p.get("use_se"),
        "pool_heads": p.get("pool_heads"),
        "upstream_bp": p.get("upstream_bp"),
        "orf_head_bp": p.get("orf_head_bp"),
        "dropout": p.get("dropout"),
    }


data = {
    "provenance": {
        "measured_from": f"{M.MODEL_SET} model set (code/dgf_models.py): " + ", ".join(M.STEMS[:5]),
        # the GPU and TensorRT version of the timed runs (\thrGpu, \thrTrt)
        "throughput_gpu": "NVIDIA GeForce RTX 4080 Laptop",
        "throughput_trt": "TensorRT 10.8",
    },
    "measured": {},
}

# --- the released checkpoints -------------------------------------------------------------------
for key in ("cl1", "c048", "c032", "c016w24", "c008w24"):
    pt = M.ckpt(key)
    if not os.path.exists(pt):
        raise SystemExit(f"{key}: checkpoint {pt} missing")
    data["measured"][key] = measure(pt)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as fh:
    json.dump(data, fh, indent=1, sort_keys=False)

m = data["measured"]
print(f"wrote {OUT}")
for k, v in m.items():
    print(f"  {k:<9} {v['params']:>9,} params  {v['bytes']:>9,} B  "
          f"tower_dim={v['tower_dim']} up/start={v['upstream_bp']}/{v['orf_head_bp']} "
          f"head={v['head_type']}")
