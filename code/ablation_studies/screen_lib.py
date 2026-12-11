"""Shared helpers of the window-grid screen: candidates, windows, features, thresholds, P/R/F1, focal loss, EMA.

Function bodies are copied unchanged from the development scripts that produced the published numbers.
TRAIN_DIR = $DGF_TUNE_DIR (files 668..683 of the sorted FASTA list are the threshold-tuning genomes),
EVAL_DIR = $DGF_EVAL_V3 (the first 40 sorted genomes are the test genomes),
CACHE_DIR = $DGF_ABLATION_CACHE (default $DGF_WORK/ablation_cache). Needs `gene_finder` on PYTHONPATH.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/
import paths  # noqa: E402

from gene_finder.preprocess.orf_api import ORFFinder  # noqa: E402
from gene_finder.preprocess.sequence_encoder import FORWARD_STRAND, REVERSE_STRAND, encode_sequence  # noqa: E402

from gene_finder.data.ground_truth import load_ground_truth_gff  # noqa: E402,F401

TRAIN_DIR = paths.TUNE_DIR
EVAL_DIR = paths.EVAL_V3
CACHE_DIR = os.environ.get("DGF_ABLATION_CACHE") or os.path.join(paths.WORK, "ablation_cache")
MINLEN = 90
LEN_EDGES = [0, 150, 240, 360, 600, 10 ** 9]  # length bins for conditional thresholds


# ---- FASTA, candidates, windows ----------------------------------------------------------------------------------
def read_fasta(path):
    recs, cur, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    recs[cur] = "".join(buf)
                cur, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
    if cur:
        recs[cur] = "".join(buf)
    return recs


def genome_candidates(seq):
    """Return list of (start, stop, strand) candidates (>= MINLEN) and the encodings."""
    fwd = encode_sequence(seq, FORWARD_STRAND)
    rcv = encode_sequence(seq, REVERSE_STRAND)
    n = len(fwd)
    finder = ORFFinder(min_len=MINLEN)
    res = finder.find(seq)
    cands = []
    for strand, sr in ((1, res.forward), (-1, res.reverse)):
        st = np.asarray(sr.starts.get() if hasattr(sr.starts, "get") else sr.starts)
        sp = np.asarray(sr.stops.get() if hasattr(sr.stops, "get") else sr.stops)
        for a, b in zip(st, sp):
            cands.append((int(a), int(b), strand))
    return cands, fwd, rcv, n


def _gather(arr, base, offsets):
    n = len(arr); idx = base[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < n); out = arr[np.clip(idx, 0, n - 1)]; out[~valid] = 0
    return out.astype(np.uint8)


# ---- scalar features ---------------------------------------------------------------------------------------------
def _codon_gc_cumsums(arr):
    gc = ((arr == 3) | (arr == 4)).astype(np.int64)
    pos_mod = np.arange(len(arr)) % 3
    gccs = np.stack([np.concatenate([[0], np.cumsum(gc * (pos_mod == r))]) for r in range(3)])
    cntcs = np.stack([np.concatenate([[0], np.cumsum((pos_mod == r))]) for r in range(3)])
    return gccs, cntcs  # (3, n+1)


def feats(cands, fwd, rcv, n):
    """Vectorized (N,4): GC1, GC2, GC3 (codon-position GC bias), log-length."""
    cs = np.array(cands, dtype=np.int64)
    starts, stops, strands = cs[:, 0], cs[:, 1], cs[:, 2]
    out = np.zeros((len(cands), 4), np.float32)
    out[:, 3] = np.log((stops - starts).clip(1))
    fgc, fcnt = _codon_gc_cumsums(fwd)
    rgc, rcnt = _codon_gc_cumsums(rcv)
    for fwd_strand, mask in ((True, strands == 1), (False, strands == -1)):
        if not mask.any():
            continue
        lo = starts[mask] if fwd_strand else (n - stops[mask])
        hi = stops[mask] if fwd_strand else (n - starts[mask])
        gccs, cntcs = (fgc, fcnt) if fwd_strand else (rgc, rcnt)
        for j in range(3):
            r = (lo + j) % 3
            g = gccs[r, hi] - gccs[r, lo]
            c = np.maximum(cntcs[r, hi] - cntcs[r, lo], 1)
            out[mask, j] = (g / c).astype(np.float32)
    return out


# ---- evaluation recipe -------------------------------------------------------------------------------------------
def prf(pred, gt):
    tp = len(pred & gt)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt) if gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _len_bin(length):
    return next(i for i in range(len(LEN_EDGES) - 1) if LEN_EDGES[i] <= length < LEN_EDGES[i + 1])


def tune_length_cond(survivors, gt):
    """Per-length-bin threshold maximizing local F1 on the validation survivors."""
    thr_by_bin = {}
    grid = np.linspace(0.05, 0.98, 40)
    for bi in range(len(LEN_EDGES) - 1):
        lo, hi = LEN_EDGES[bi], LEN_EDGES[bi + 1]
        sv = [s for s in survivors if lo <= s[4] < hi]
        gt_b = {g for g in gt if lo <= (g[2] - g[1]) < hi}
        best_t, best_f = 0.5, -1
        for t in grid:
            pred = {(s[0], s[1], s[2], s[3]) for s in sv if s[5] >= t}
            _, _, f = prf(pred, gt_b)
            if f > best_f:
                best_f, best_t = f, t
        thr_by_bin[bi] = best_t
    return thr_by_bin


# ---- training utilities ------------------------------------------------------------------------------------------
class Focal(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__(); self.a, self.g = alpha, gamma

    def forward(self, logits, y):
        ce = nn.functional.cross_entropy(logits, y, reduction="none")
        pt = torch.exp(-ce)
        w = torch.where(y == 1, self.a, 1 - self.a)
        return (w * (1 - pt) ** self.g * ce).mean()


class EMA:
    def __init__(self, m, d):
        self.d = d; self.shadow = {k: v.detach().clone() for k, v in m.state_dict().items()}

    def update(self, m):
        for k, v in m.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.d).add_(v.detach(), alpha=1 - self.d)
            else:
                self.shadow[k].copy_(v)
