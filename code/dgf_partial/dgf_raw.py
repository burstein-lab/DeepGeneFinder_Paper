# Vendored copy of the study's raw DGF scoring (logic unchanged); the DGF producer is code/dgf_partial/run_dgf.py.
"""Raw DGF scoring of fragments / contigs: complete candidates (best start per stop) plus 3'-open candidates.

3'-open: start codon, no in-frame stop to the 3' end, >= 90 bp, best start per (strand, frame).
Output per sequence: (C, P3) float arrays [start, stop, strand, score], forward 0-based half-open; for P3 rows 'stop'
is the frame-aligned 3' edge."""
import numpy as np
import torch

from gene_finder.evaluation import genome_eval as G
import gene_finder.preprocess.candidate_windows as CW
from gene_finder.preprocess.candidate_windows import enumerate_candidates

STARTS = {"ATG", "GTG", "TTG"}
STOPS = {"TAA", "TAG", "TGA"}
_COMP = str.maketrans("ACGTacgt", "TGCAtgca")
MINLEN = CW.MINLEN


def rc(s):
    return s.translate(_COMP)[::-1]


def open3_cands(seq, min_len=MINLEN):
    """ORFs that start with ATG/GTG/TTG and reach the 3' end without an in-frame stop."""
    n = len(seq)
    out = []
    for strand, s in ((1, seq.upper()), (-1, rc(seq.upper()))):
        for f in range(3):
            last_end = n - ((n - f) % 3)  # frame-aligned end
            # scan backwards from the 3' end until an in-frame stop
            p = last_end - 3
            while p >= f:
                c = s[p:p + 3]
                if c in STOPS:
                    break
                if c in STARTS and last_end - p >= min_len:
                    if strand == 1:
                        out.append((p, last_end, 1))
                    else:
                        out.append((n - last_end, n - p, -1))
                p -= 3
    return out


def _load_model_compat(ckpt_path, dev):
    """Strict checkpoint load; retries with encoder_norm='layernorm' for configs without that field."""
    from gene_finder.utils.model_utils import get_model_class, filter_model_kwargs, extract_state_dict
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ck.get("config", {}).get("model", {})
    cls = get_model_class(mc.get("name", "GeneModel"))
    sd = extract_state_dict(ck)
    last = None
    for extra in ({}, {"encoder_norm": "layernorm"}):
        params = dict(mc.get("params", {}), **{k: v for k, v in extra.items() if k not in mc.get("params", {})})
        try:
            m = cls(**filter_model_kwargs(cls, params))
            m.load_state_dict(sd, strict=True)
            return m.to(dev).eval()
        except RuntimeError as e:
            last = e
    raise last


def load_model(ckpt, dev):
    model = _load_model_compat(ckpt, dev)
    return G.build_pipeline(model, dev, precision="bf16")


@torch.inference_mode()
def score_many(pipeline, seqs, with_open3=True):
    cands_all, kinds = [], []
    for i, s in enumerate(seqs):
        c = enumerate_candidates(s, MINLEN)
        cands_all += [(i, a, b, st) for a, b, st in c]
        kinds += [0] * len(c)
        if with_open3:
            o = open3_cands(s)
            cands_all += [(i, a, b, st) for a, b, st in o]
            kinds += [1] * len(o)
    res = [(np.zeros((0, 4)), np.zeros((0, 4))) for _ in seqs]
    if not cands_all:
        return res
    orf = np.array(cands_all, dtype=np.int64)
    kind_of = {(int(i), int(a), int(b), int(st)): k for (i, a, b, st), k in zip(cands_all, kinds)}
    logits, positions, seq_ids, strands, _f, _n = pipeline.score_candidates(list(seqs), orf_data=orf)
    if logits is None or len(positions) == 0:
        return res
    sc = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
    best = {}
    for (a, b), si, st, v in zip(positions, seq_ids, strands, sc):
        a, b, si, st = int(a), int(b), int(si), int(st)
        k = kind_of.get((si, a, b, st), 0)
        if k == 0:
            key = (si, 0, st, b if st == 1 else a)
        else:
            key = (si, 1, st, b if st == 1 else a)  # (strand, aligned 3' edge) == (strand, frame)
        if key not in best or v > best[key][1]:
            best[key] = ((a, b, st), float(v))
    per = [([], []) for _ in seqs]
    for (si, k, _st, _x), (c, v) in best.items():
        per[si][k].append((c[0], c[1], c[2], v))
    return [(np.array(c, np.float64).reshape(-1, 4), np.array(p, np.float64).reshape(-1, 4)) for c, p in per]


def score_seqs(pipeline, seqs, pack_bp=400_000):
    out, batch, bp = [], [], 0
    for s in seqs:
        batch.append(s)
        bp += len(s)
        if bp >= pack_bp:
            out += score_many(pipeline, batch)
            batch, bp = [], 0
    if batch:
        out += score_many(pipeline, batch)
    return out
