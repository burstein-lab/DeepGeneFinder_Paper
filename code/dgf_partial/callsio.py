"""Pickle-free storage for per-contig gene calls and contig-local ground truth (numpy .npz).

Calls file (data/cami/calls/<set>/<caller>.npz): n (number of contigs), idx int32 (contig index in frags.npz order),
lo/hi int32 (forward 0-based half-open, contig-local), strand int8 (+1/-1), kind int8 (0 c, 1 p5, 2 p3, 3 p53),
meta (JSON provenance). Calls keep the caller's output order per contig: P0 de-duplication and P2 matching depend on it.
"""
import json

import numpy as np

KINDS = ("c", "p5", "p3", "p53")
_K = {k: i for i, k in enumerate(KINDS)}


def save_calls(path, calls, meta=None):
    """calls: list (one entry per contig, dataset order) of [(lo, hi, strand, kind), ...]."""
    idx, lo, hi, st, kd = [], [], [], [], []
    for i, cl in enumerate(calls):
        for c in cl:
            idx.append(i)
            lo.append(int(c[0]))
            hi.append(int(c[1]))
            st.append(int(c[2]))
            kd.append(_K[c[3]])
    np.savez_compressed(path, n=np.int64(len(calls)), idx=np.array(idx, np.int32), lo=np.array(lo, np.int32),
                        hi=np.array(hi, np.int32), strand=np.array(st, np.int8), kind=np.array(kd, np.int8),
                        meta=np.array(json.dumps(meta or {}, sort_keys=True)))


def load_calls(path):
    """-> (calls: list per contig of (lo, hi, strand, kind) tuples with Python ints, meta dict)."""
    z = np.load(path, allow_pickle=False)
    n = int(z["n"])
    out = [[] for _ in range(n)]
    for i, a, b, s, k in zip(z["idx"].tolist(), z["lo"].tolist(), z["hi"].tolist(), z["strand"].tolist(),
                             z["kind"].tolist()):
        out[i].append((a, b, s, KINDS[k]))
    return out, json.loads(str(z["meta"]))


def table(rows_per_item, prefix):
    """[[(s, e, st), ...] per item] -> dict of flat arrays {prefix_idx, prefix_s, prefix_e, prefix_st} (order kept)."""
    idx, s, e, st = [], [], [], []
    for i, rows in enumerate(rows_per_item):
        for r in rows:
            idx.append(i)
            s.append(int(r[0]))
            e.append(int(r[1]))
            st.append(int(r[2]))
    return {f"{prefix}_idx": np.array(idx, np.int32), f"{prefix}_s": np.array(s, np.int64),
            f"{prefix}_e": np.array(e, np.int64), f"{prefix}_st": np.array(st, np.int8)}


def untable(z, prefix, n):
    out = [[] for _ in range(n)]
    for i, a, b, s in zip(z[f"{prefix}_idx"].tolist(), z[f"{prefix}_s"].tolist(), z[f"{prefix}_e"].tolist(),
                          z[f"{prefix}_st"].tolist()):
        out[i].append((a, b, s))
    return out


def table4(arrays_per_item, prefix):
    """[float array (n_i, 4) per item] (raw score rows: start, stop, strand, score) -> flat arrays (order kept)."""
    idx = np.concatenate([np.full(len(a), i, np.int32) for i, a in enumerate(arrays_per_item)] or [np.zeros(0, np.int32)])
    rows = np.concatenate([np.asarray(a, np.float64).reshape(-1, 4) for a in arrays_per_item] or [np.zeros((0, 4))])
    return {f"{prefix}_idx": idx, f"{prefix}_rows": rows}


def untable4(z, prefix, n):
    idx, rows = z[f"{prefix}_idx"], z[f"{prefix}_rows"]
    out = [np.zeros((0, 4)) for _ in range(n)]
    if len(idx):
        cut = np.flatnonzero(np.diff(idx)) + 1
        for grp in np.split(np.arange(len(idx)), cut):
            out[int(idx[grp[0]])] = rows[grp]
    return out
