# Vendored copy of the v3 partial-gene reference implementation (logic unchanged); producer: code/dgf_partial/run_dgf.py
"""v3 partial-gene post-processing: reference implementation of data/dgf_partial/V3_SPEC.md (numpy + stdlib only).

The C++ engine reproduces it bit-for-bit on identical raw scores: hexamer LLR means use an int32 fixed-point table
(scale 2^24), complete-row thresholds compare in float32, WIS ties break by a stable sort on (stop, start), and on
contigs >= lock_min_len the complete calls are the engine's v0 calls (v3 only adds partial calls).
"""
from __future__ import annotations

import json
import math
import struct

import numpy as np

# ----------------------------------------------------------------------------- constants
MINLEN = 90  # min ORF / open-stretch length (bp)
MIN_INSIDE = 90  # 5'-open group: oriented end-of-stop coordinate must be >= this
OVL_COMP = 60  # competitor overlap (bp) for the m0_comp / m0_p3comp features
WIS_BUDGET = 60  # genome_eval / engine WIS overlap budget
LEN_EDGES = [0, 150, 240, 360, 600, 10**18]  # length-threshold bins (ORF length = stop - start)
STARTS = ("ATG", "GTG", "TTG")
STOPS_BY_TABLE = {11: ("TAA", "TAG", "TGA"), 4: ("TAA", "TAG"), 25: ("TAA", "TAG")}
NO_ROW_SCORE = -0.1  # m0_score / m0_p3score / p3max when absent
NO_ROW_RELPOS = -1.0
HEX_SCALE_LOG2 = 24

F5_NAMES = ["open_len", "frame", "frag_len", "llr", "llr_max_other", "llr_delta", "llr_rank", "llr_mean_other",
            "gc_region", "gc3_region", "gc_frag", "n_starts", "m0_score", "m0_relpos", "m0_comp", "m0_p3comp"]
F3_NAMES = ["len", "frag_len", "fully_open", "start_from_edge", "start_from_upstop", "n_upstream_starts", "llr",
            "llr_max_other", "llr_delta", "llr_rank", "gc_frag", "m0_p3score"]
FF_NAMES = ["len", "frag_len", "llr", "llr_max_other", "llr_delta", "llr_rank", "gc_frag", "p3max"]

_B2I = np.full(256, -1, np.int64)
for _i, _b in enumerate(b"ACGT"):
    _B2I[_b] = _i
_COMP = bytes.maketrans(b"ACGT", b"TGCA")


def norm_seq(seq: str) -> str:
    """Upper-case only; a non-ACGT byte is kept, is never a start or stop and invalidates the hexamers covering it."""
    return seq.upper()


def revcomp(s: str) -> str:
    """Reverse complement; non-ACGT bytes are kept, so the length is preserved."""
    return s.encode("latin-1").translate(_COMP)[::-1].decode("latin-1")


# ----------------------------------------------------------------------------- hexamer table
class HexTable:
    """grid: float64[G]; q: int32[G, 4096] = rint(llr * 2^24)."""

    def __init__(self, grid, q):
        self.grid = np.asarray(grid, np.float64)
        self.q = np.asarray(q, np.int32)

    @classmethod
    def from_prototype(cls, npz):
        z = np.load(npz)
        t = z["tables"].astype(np.float64)  # float32 values, exact in float64
        return cls(z["grid"], np.rint(t * float(1 << HEX_SCALE_LOG2)).astype(np.int32))

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            b = fh.read()
        magic, ver, g, nh, sc = struct.unpack_from("<8sIIIi", b, 0)
        assert magic == b"DGFV3HEX" and ver == 1 and nh == 4096 and sc == HEX_SCALE_LOG2, (magic, ver, nh, sc)
        off = 24
        grid = np.frombuffer(b, "<f8", g, off)
        off += 8 * g
        q = np.frombuffer(b, "<i4", g * nh, off).reshape(g, nh)
        return cls(grid.copy(), q.copy())

    def save(self, path):
        g = len(self.grid)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<8sIIIi", b"DGFV3HEX", 1, g, 4096, HEX_SCALE_LOG2))
            fh.write(self.grid.astype("<f8").tobytes())
            fh.write(self.q.astype("<i4").tobytes())

    def row(self, gc: float) -> np.ndarray:
        """Table for a contig GC: first index minimizing |grid[i] - gc| (float64)."""
        d = np.abs(self.grid - gc)
        return self.q[int(np.argmin(d))]


def hex_track(o: str) -> np.ndarray:
    """int64[n-5]: 12-bit hexamer id (A=0,C=1,G=2,T=3; first base most significant) starting at each
    oriented position p (covering [p, p+6)); -1 if any of the 6 bytes is not A/C/G/T. Empty if n < 6."""
    c = _B2I[np.frombuffer(o.encode("latin-1"), np.uint8)]
    n = len(c)
    if n < 6:
        return np.zeros(0, np.int64)
    m = n - 5
    idx = np.zeros(m, np.int64)
    ok = np.ones(m, bool)
    for j in range(6):
        x = c[j:j + m]
        ok &= x >= 0
        idx = (idx << 2) | np.where(x >= 0, x, 0)
    idx[~ok] = -1
    return idx


class Contig:
    """Per-contig precomputation shared by all v3 features."""

    def __init__(self, seq: str, hex_table: HexTable, table: int = 11):
        self.s = norm_seq(seq)
        self.n = n = len(self.s)
        self.o = {1: self.s, -1: revcomp(self.s)}
        self.stops = frozenset(STOPS_BY_TABLE[table])
        self.starts = frozenset(STARTS)
        gc = self.s.count("G") + self.s.count("C")
        self.gc = gc / max(1, n)
        self.qv, self.ok = {}, {}
        if hex_table is None:  # codon scans only (open flags)
            return
        tab = hex_table.row(self.gc)
        for st in (1, -1):
            t = hex_track(self.o[st])
            self.ok[st] = t >= 0
            self.qv[st] = np.where(t >= 0, tab[np.maximum(t, 0)], 0).astype(np.int64)

    # hexamer mean LLR over codon-aligned positions lo, lo+3, ... with p + 6 <= hi (oriented, strand st)
    def mean_llr(self, st: int, lo: int, hi: int) -> float:
        m = len(self.qv[st])
        top = min(hi - 5, m)
        if lo >= top:
            return 0.0
        sl = slice(lo, top, 3)
        cnt = int(self.ok[st][sl].sum())
        if cnt == 0:
            return 0.0
        tot = int(self.qv[st][sl].sum())  # exact int64
        return (float(tot) / float(cnt)) * (2.0 ** -HEX_SCALE_LOG2)

    def llr6(self, st: int, lo: int, hi: int):
        """(this, [5 others]) for the oriented span [lo, hi) of strand st: this = frame at lo; others = lo+1, lo+2
        on the same strand, then the 3 frames n-hi, n-hi+1, n-hi+2 of the opposite strand over [n-hi, n-lo)."""
        this = self.mean_llr(st, lo, hi)
        oth = [self.mean_llr(st, lo + 1, hi), self.mean_llr(st, lo + 2, hi)]
        olo, ohi = self.n - hi, self.n - lo
        oth += [self.mean_llr(-st, olo + k, ohi) for k in range(3)]
        return this, oth

    def is_stop(self, st, p):
        return self.o[st][p:p + 3] in self.stops

    def is_start(self, st, p):
        return self.o[st][p:p + 3] in self.starts


def _llr_block(this, oth):
    mx = oth[0]
    for x in oth[1:]:
        if x > mx:
            mx = x
    rank = 1 + sum(1 for x in oth if x > this)
    sm = 0.0
    for x in oth:
        sm += x
    return [this, mx, this - mx, float(rank), sm / 5.0]


def _gc_frac(s: str) -> float:
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _stop_key(a, b, st):
    return b if st == 1 else a


# ----------------------------------------------------------------------------- 5'-open groups
def open_groups(ctg: Contig):
    """[(strand, frame, end, lo, hi)]: per strand (+1 then -1) and frame f (0,1,2), the first in-frame stop
    scanning the oriented sequence from f; end = oriented coordinate just after that stop. Kept iff a stop
    exists and end >= MIN_INSIDE. Forward extent (lo, hi) = (f, end) on +, (n-end, n-f) on -."""
    n = ctg.n
    out = []
    for st in (1, -1):
        for f in range(3):
            p = f
            while p + 3 <= n and not ctg.is_stop(st, p):
                p += 3
            if p + 3 > n:
                continue
            end = p + 3
            if end < MIN_INSIDE:
                continue
            out.append((1, f, end, f, end) if st == 1 else (-1, f, end, n - end, n - f))
    return out


def row_index(C):
    return {(int(r[2]), _stop_key(int(r[0]), int(r[1]), int(r[2]))): i for i, r in enumerate(C)}


def feats5(ctg: Contig, groups, C, P3):
    """float64[len(groups), 16] (F5_NAMES). C, P3: float arrays [start, stop, strand, score] (scores are float32
    values), complete best-start rows and 3'-open rows of THIS contig."""
    n = ctg.n
    X = np.zeros((len(groups), len(F5_NAMES)), np.float64)
    lut = row_index(C)
    for gi, (st, f, end, lo, hi) in enumerate(groups):
        o = ctg.o[st]
        olen = end - f
        this, oth = ctg.llr6(st, f, end - 3)
        reg = o[f:end - 3]
        ns = 0
        q = end - 90
        while q >= f:
            ns += ctg.is_start(st, q)
            q -= 3
        row = [float(olen), float(f), float(n)] + _llr_block(this, oth) + \
              [_gc_frac(reg), _gc_frac(reg[2::3]), ctg.gc, float(ns)]
        i = lut.get((st, hi if st == 1 else lo))
        if i is None:
            row += [NO_ROW_SCORE, NO_ROW_RELPOS]
        else:
            a, b = int(C[i, 0]), int(C[i, 1])
            start_o = a if st == 1 else n - b
            row += [float(C[i, 3]), (start_o - f) / max(1, olen)]
        comp = 0.0
        for j in range(len(C)):
            if j == i:
                continue
            if min(int(C[j, 1]), hi) - max(int(C[j, 0]), lo) >= OVL_COMP and C[j, 3] > comp:
                comp = float(C[j, 3])
        p3c = 0.0
        for j in range(len(P3)):
            if min(int(P3[j, 1]), hi) - max(int(P3[j, 0]), lo) >= OVL_COMP and P3[j, 3] > p3c:
                p3c = float(P3[j, 3])
        row += [comp, p3c]
        X[gi] = row
    return X


# ----------------------------------------------------------------------------- 3'-open rows + full frames
def feats3(ctg: Contig, P3):
    """float64[len(P3), 12] (F3_NAMES), one row per P3 row in P3 order."""
    n = ctg.n
    X = np.zeros((len(P3), len(F3_NAMES)), np.float64)
    for k, r in enumerate(P3):
        a, b, st = int(r[0]), int(r[1]), int(r[2])
        start_o = a if st == 1 else n - b
        end_o = b if st == 1 else n - a
        f = start_o % 3
        fully = 1.0
        p = f
        while p + 3 <= start_o:
            if ctg.is_stop(st, p):
                fully = 0.0
                break
            p += 3
        p = start_o - 3
        while p >= 0 and not ctg.is_stop(st, p):
            p -= 3
        up_lo = p + 3 if p >= 0 else f
        nst = sum(1 for q in range(up_lo, start_o, 3) if ctg.is_start(st, q))
        this, oth = ctg.llr6(st, start_o, end_o)
        blk = _llr_block(this, oth)
        X[k] = [float(end_o - start_o), float(n), fully, float(start_o), float(start_o - up_lo), float(nst)] + \
            blk[:4] + [ctg.gc, float(r[3])]
    return X


def full_frames(ctg: Contig, P3):
    """([(lo, hi, st)], float64[k, 8] FF_NAMES): strand +1 then -1, frame 0..2; frame [f, end) with
    end = f + 3*floor((n-f)/3), kept iff end - f >= MINLEN and no in-frame stop at f, f+3, ..., end-3."""
    n = ctg.n
    out, X = [], []
    for st in (1, -1):
        for f in range(3):
            end = f + 3 * ((n - f) // 3)
            if end - f < MINLEN:
                continue
            if any(ctg.is_stop(st, p) for p in range(f, end - 2, 3)):
                continue
            this, oth = ctg.llr6(st, f, end)
            sc = [float(r[3]) for r in P3 if int(r[2]) == st and
                  ((int(r[0]) if st == 1 else n - int(r[1])) % 3) == f]
            p3max = max(sc) if sc else NO_ROW_SCORE
            out.append((f, end, 1) if st == 1 else (n - end, n - f, -1))
            X.append([float(end - f), float(n)] + _llr_block(this, oth)[:4] + [ctg.gc, p3max])
    return out, np.array(X, np.float64).reshape(-1, len(FF_NAMES))


# ----------------------------------------------------------------------------- GBM forests
class Forest:
    """Flattened sklearn HistGradientBoostingClassifier (binary). Per tree: struct-of-arrays nodes, root = 0."""

    def __init__(self, d):
        self.baseline = float(d["baseline"])
        self.n_features = int(d["n_features"])
        self.trees = []
        for t in d["trees"]:
            self.trees.append(dict(
                feature=np.asarray(t["feature"], np.int64), threshold=np.asarray(t["threshold"], np.float64),
                missing_left=np.asarray(t["missing_left"], bool), left=np.asarray(t["left"], np.int64),
                right=np.asarray(t["right"], np.int64), is_leaf=np.asarray(t["is_leaf"], bool),
                value=np.asarray(t["value"], np.float64)))

    def raw(self, X):
        X = np.asarray(X, np.float64)
        out = np.full(len(X), self.baseline, np.float64)
        for t in self.trees:
            node = np.zeros(len(X), np.int64)
            act = ~t["is_leaf"][node]
            while act.any():
                nd = node[act]
                x = X[act, t["feature"][nd]]
                go_left = np.where(np.isnan(x), t["missing_left"][nd], x <= t["threshold"][nd])
                node[act] = np.where(go_left, t["left"][nd], t["right"][nd])
                act = ~t["is_leaf"][node]
            out += t["value"][node]  # sequential over trees (sklearn order)
        return out

    def proba(self, X):
        r = self.raw(X)
        return np.array([1.0 / (1.0 + math.exp(-v)) for v in r], np.float64)


# ----------------------------------------------------------------------------- WIS + thresholds
def len_bin(L):
    for i in range(len(LEN_EDGES) - 1):
        if LEN_EDGES[i] <= L < LEN_EDGES[i + 1]:
            return i
    raise ValueError(L)


def wis_keep(lo, hi, w, budget=WIS_BUDGET):
    """Cross-strand WIS on one contig (apply_wis with score_x_length; w = final weight), stable sort on (hi, lo)."""
    n = len(lo)
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    order = np.lexsort((lo, hi))  # stable
    gmin, gmax, ww = lo[order], hi[order], np.asarray(w, np.float64)[order]
    j_arr = np.minimum(np.searchsorted(gmax, gmin + budget, side="right") - 1, np.arange(n) - 1)
    dp = np.zeros(n)
    take = np.zeros(n, bool)
    for i in range(n):
        j = int(j_arr[i])
        with_i = ww[i] + (dp[j] if j >= 0 else 0.0)
        without_i = dp[i - 1] if i > 0 else 0.0
        if with_i > without_i:
            dp[i] = with_i
            take[i] = True
        else:
            dp[i] = without_i
    i = n - 1
    while i >= 0:
        if take[i]:
            keep[order[i]] = True
            i = int(j_arr[i])
        else:
            i -= 1
    return keep


def complete_weights(C):
    return C[:, 3].astype(np.float32).astype(np.float64) * (C[:, 1] - C[:, 0]).astype(np.float64)


def open5_flags(ctg: Contig, C):
    """row has no in-frame stop between the oriented 5' edge and its start (only used when dc != 0)."""
    n = ctg.n
    out = np.zeros(len(C), bool)
    for i, r in enumerate(C):
        a, b, st = int(r[0]), int(r[1]), int(r[2])
        so = a if st == 1 else n - b
        p = so - 3
        while p >= 0 and not ctg.is_stop(st, p):
            p -= 3
        out[i] = p < 0
    return out


class Prepared:
    """Parameter-free per-contig state (what the C++ port computes once per contig)."""

    def __init__(self, n, C, P3, thr_bins, keep0=None, open_flags=None):
        self.n = n
        self.C = np.asarray(C, np.float64).reshape(-1, 4)
        self.P3 = np.asarray(P3, np.float64).reshape(-1, 4)
        self.thr = np.array([thr_bins[len_bin(int(r[1] - r[0]))] for r in self.C], np.float64)
        self.keep0 = wis_keep(self.C[:, 0], self.C[:, 1], complete_weights(self.C)) if keep0 is None else keep0
        self.open = np.zeros(len(self.C), bool) if open_flags is None else open_flags


def lock_active(n, prm, reranked=False):
    if reranked:  # the engine re-ranked this contig: complete calls must stay the engine's
        return True
    if "lock_min_len" in prm:
        return n >= int(prm["lock_min_len"])
    return bool(prm.get("lock", False))


def call_v3(q: Prepared, groups, p5, p3, full, pfull, prm, engine_complete=None, reranked=False):
    """Returns (calls, info); calls = [(lo, hi, strand, kind)], C rows first, kind in {'c', 'p5', 'p3', 'p53'}.

    p5: prob per group; p3: prob per P3 row (None: raw P3 score); full / pfull: full frames and their probs.
    engine_complete: the engine's final complete calls [(lo, hi, strand)], needed in lock mode on a re-ranked contig
    (default: v0 recomputed from the raw rows)."""
    C, P3 = q.C, q.P3
    nC = len(C)
    dc, tp5, s5, tp3 = prm["dc"], prm["tp5"], prm["s5"], prm["tp3"]
    lock = lock_active(q.n, prm, reranked)
    a = C[:, 0].astype(np.int64).copy()
    b = C[:, 1].astype(np.int64).copy()
    st = C[:, 2].astype(np.int64).copy()
    w = complete_weights(C) if nC else np.zeros(0)
    kind = ["c"] * nC
    thr_f = (q.thr + np.where(q.open, dc, 0.0)).astype(np.float32)
    emit = C[:, 3].astype(np.float32) >= thr_f if nC else np.zeros(0, bool)
    emit_v0 = C[:, 3].astype(np.float32) >= q.thr.astype(np.float32) if nC else np.zeros(0, bool)  # engine v0 gate
    lut = row_index(C)
    A, B, S, W, K = [], [], [], [], []
    changed = False
    for (gst, f, end, lo, hi), pr in zip(groups, p5):
        i = lut.get((gst, hi if gst == 1 else lo))
        if i is not None and emit[i]:
            continue
        if not (pr >= tp5):
            continue
        changed = True
        if i is not None:
            a[i], b[i], w[i], kind[i], emit[i] = lo, hi, (s5 * pr) * float(hi - lo), "p5", True
        else:
            A.append(lo); B.append(hi); S.append(gst); W.append((s5 * pr) * float(hi - lo)); K.append("p5")
    if len(P3):
        ps = P3[:, 3].astype(np.float32).astype(np.float64) if (p3 is None or not prm.get("use_p3", True)) else p3
        for r, v in zip(P3, ps):
            if v >= tp3:
                A.append(int(r[0])); B.append(int(r[1])); S.append(int(r[2]))
                W.append(float(v) * float(int(r[1]) - int(r[0]))); K.append("p3")
                changed = True
    if prm.get("s53", 0.0) > 0:
        for (lo, hi, gst), v in zip(full, pfull):
            if v >= prm["t53"]:
                A.append(lo); B.append(hi); S.append(gst); W.append((prm["s53"] * v) * float(hi - lo)); K.append("p53")
                changed = True
    na = len(A)
    if na:
        a = np.concatenate([a, np.array(A, np.int64)]); b = np.concatenate([b, np.array(B, np.int64)])
        st = np.concatenate([st, np.array(S, np.int64)]); w = np.concatenate([w, np.array(W, np.float64)])
        kind += K
        emit = np.concatenate([emit, np.ones(na, bool)])
    if len(a) == 0:
        return ([(int(x[0]), int(x[1]), int(x[2]), "c") for x in engine_complete] if (lock and engine_complete)
                else []), dict(changed=False, lock=lock)
    keep = q.keep0.copy() if (not changed) else wis_keep(a, b, w)
    if not lock:
        sel = [i for i in range(len(a)) if keep[i] and emit[i]]
        return [(int(a[i]), int(b[i]), int(st[i]), kind[i]) for i in sel], dict(changed=changed, lock=lock)
    # lock: complete calls = the engine's v0 calls; add partial calls overlapping none of them by > WIS_BUDGET bp
    if engine_complete is None:
        engine_complete = [(int(C[j, 0]), int(C[j, 1]), int(C[j, 2])) for j in range(nC) if q.keep0[j] and emit_v0[j]]
    out = [(int(x[0]), int(x[1]), int(x[2]), "c") for x in engine_complete]
    for i in range(len(a)):
        if not (keep[i] and emit[i]) or kind[i] == "c":
            continue
        if all(min(int(b[i]), x[1]) - max(int(a[i]), x[0]) <= WIS_BUDGET for x in engine_complete):
            out.append((int(a[i]), int(b[i]), int(st[i]), kind[i]))
    return out, dict(changed=changed, lock=lock)


# ----------------------------------------------------------------------------- bundle
class Bundle:
    def __init__(self, path_json, path_hex=None):
        d = json.load(open(path_json))
        self.d = d
        self.params = d["params"]
        self.thr_bins = [float(x) for x in d["length_thresholds"]]
        self.f5 = Forest(d["models"]["open5"])
        self.f3 = Forest(d["models"]["open3"])
        self.ff = Forest(d["models"]["both_open"])
        import os
        self.hex = HexTable.load(path_hex or os.path.join(os.path.dirname(path_json), d["hexamer_table"]))

    def run_contig(self, seq, C, P3, table=11, keep0=None, prm=None, engine_complete=None, reranked=False):
        """Full v3 on one contig from raw rows. Returns (calls, detail)."""
        ctg = Contig(seq, self.hex, table)
        C = np.asarray(C, np.float64).reshape(-1, 4)
        P3 = np.asarray(P3, np.float64).reshape(-1, 4)
        G = open_groups(ctg)
        X5 = feats5(ctg, G, C, P3)
        X3 = feats3(ctg, P3)
        full, XF = full_frames(ctg, P3)
        p5 = self.f5.proba(X5) if len(G) else np.zeros(0)
        p3 = self.f3.proba(X3) if len(P3) else np.zeros(0)
        pf = self.ff.proba(XF) if len(full) else np.zeros(0)
        prm = self.params if prm is None else prm
        of = open5_flags(ctg, C) if prm["dc"] != 0 else None
        q = Prepared(ctg.n, C, P3, self.thr_bins, keep0=keep0, open_flags=of)
        calls, info = call_v3(q, G, p5, p3, full, pf, prm, engine_complete=engine_complete, reranked=reranked)
        return calls, dict(groups=G, X5=X5, p5=p5, X3=X3, p3=p3, full=full, XF=XF, pfull=pf, **info)
