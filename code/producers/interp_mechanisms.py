#!/usr/bin/env python
"""interp_mechanisms.json: mechanism probes of the released model for Fig. 3 and Extended Data Fig. 6 (CPU only).

Sections: b Shine-Dalgarno spacing scan (Fig. 3b), c start-window occlusion (Fig. 3a), d start-codon swap (not
printed), e per-phylum occlusion (Extended Data Fig. 6b), g start codon x Shine-Dalgarno (Extended Data Fig. 6a).
Model and windows as in interp_controls.py. Positions are relative to the start codon's first base; an edit applies
wherever the base is read (start window and upstream halo); masked bases are N; fv stays fixed; bootstrap 1,000, seed 0.

    CUDA_VISIBLE_DEVICES= nice -n 19 python code/producers/interp_mechanisms.py [--sections b,c,d,e,g] [--quick]

--sections recomputes only those sections and keeps the others from the existing JSON.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time

_HD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HD))
sys.path.insert(0, _HD)
import dgf_models as DM  # noqa: E402
import interp_controls as IC  # noqa: E402  (chdir to DM.REPO, torch threads = $DGF_THREADS or 8)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gene_finder.data import build_halo_cache as B  # noqa: E402
from gene_finder.data.ground_truth import (  # noqa: E402
    gff_or_warn,
    ground_truth_for_record,
    load_ground_truth_by_seqid,
)
from gene_finder.preprocess.candidate_windows import MIN_CONTIG, candidate_feats  # noqa: E402
from gene_finder.preprocess.fasta import read_fasta  # noqa: E402
from gene_finder.utils.default_paths import EVAL_DIR  # noqa: E402

OUT = os.path.join(DM.PAPER_ROOT, "data", "species_out", "interp_mechanisms.json")
TAX = os.path.join(DM.PAPER_ROOT, "data", "species_out", "taxonomy_cache.json")
TOK = {"A": 2, "C": 3, "G": 4, "T": 5}
NTOK = 1  # N, the masking token of interp_controls
BOOT = 1000
SEED = 0
SD = "AGGAGG"
SD_ZONE = (-14, -6)  # section a's SD zone (interp_controls summarise_profile)
SPACERS = list(range(1, 21))
MOTIFS = ["AGGAGG", "GGAGG", "AGGA"]
EXT_SD = "TAAGGAGGT"
PYR = "CCTCCT"  # pyrimidine control (reverse complement of AGGAGG)
CODONS = ["ATG", "GTG", "TTG", "CTG", "ATT", "ATC", "ATA", "ACG", "AAA"]
START_POS = list(range(0, 63))  # 0..+62: every position reaching a feature of either tower
N_NATIVE = 3000
N_BG = 3000
CAP_PER_GENOME = 150
MIN_GENOMES_PHYLUM = 4
BG_REGION = (-30, -1)
COMP_REGION = (-90, -31)


def toks(s):
    return np.array([TOK[c] for c in s], np.uint8)


def scrambles():
    """Permutations of AGGAGG's bases sharing no 4-mer with the extended SD TAAGGAGGT."""
    k4 = {EXT_SD[i:i + 4] for i in range(len(EXT_SD) - 3)}
    out = sorted({"".join(p) for p in itertools.permutations(SD)} - {SD})
    return [s for s in out if not any(s[i:i + 4] in k4 for i in range(3))]


class Scorer:
    """GeneModel.forward split into its two pooled towers and the head, so an edit to one tower recomputes only it."""

    def __init__(self, m):
        self.m, self.H, self.UP, self.HEAD = m, m.halo, m.upstream_bp, m.orf_head_bp

    @torch.no_grad()
    def pool(self, t, X, bs=4096):
        return torch.cat([self.m._pool_tower(t, torch.from_numpy(np.ascontiguousarray(X[s:s + bs])).long())
                          for s in range(0, len(X), bs)])

    @torch.no_grad()
    def lo(self, PU, PS, F):
        o = self.m._head({"up": PU, "start": PS}, torch.from_numpy(np.ascontiguousarray(F)).float()).float()
        return (o[:, 1] - o[:, 0]).numpy().astype(np.float64)

    def up_idx(self, bp):
        """Column of the upstream (halo) window holding genome position bp (-154..+63)."""
        return self.H + self.UP + bp


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def boot_cols(D, rng, B=BOOT):
    """D: (n, k) per-window values -> (mean, lo, hi, boot means (B, k))."""
    n = len(D)
    bs = np.stack([D[rng.integers(0, n, n)].mean(0) for _ in range(B)])
    return D.mean(0), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), bs


def r(v, k=5):
    if np.ndim(v) == 0:
        return round(float(v), k)
    return [round(float(x), k) for x in v]


def ci_dict(D, rng, k=5):
    m, lo, hi, _ = boot_cols(D, rng)
    return {"mean": r(m, k), "ci_lo": r(lo, k), "ci_hi": r(hi, k)}


def sd_best(W, sc, spacers):
    """Best ungapped AGGAGG match (0..6) over 6-mers ending at -(d+1), d in spacers; W: upstream-window tokens."""
    t = toks(SD)
    best = np.zeros(len(W), np.int64)
    for d in spacers:
        a = sc.up_idx(-(d + len(SD)))
        best = np.maximum(best, (W[:, a:a + len(SD)] == t).sum(1))
    return best


def purine_frac(W, sc, lo=-14, hi=-7):
    reg = W[:, sc.up_idx(lo):sc.up_idx(hi) + 1]
    return ((reg == 2) | (reg == 4)).mean(1)


# ----------------------------------------------------------------------------------------------- windows

def base_windows():
    up, st, fv, y = IC.dev_cache()
    pos, neg = IC.sample(y, IC.N_PROBE)
    occ = np.sort(pos[:IC.N_OCCL])  # the published occlusion windows
    return up, st, fv, y, pos, neg, occ


def clean(U, S):
    return ~(U == 0).any(1) & ~(U == 1).any(1) & ~(S == 0).any(1) & ~(S == 1).any(1)


# --------------------------------------------------------------------------------------------- section b

def section_b(trained, quick):
    sc = Scorer(trained)
    HEAD = sc.HEAD
    up, st, fv, y, pos, neg, occ = base_windows()
    rng = np.random.default_rng(SEED)
    scr = scrambles()
    motifs = {m: [m] for m in MOTIFS}
    motifs["scrambled"] = scr
    motifs["pyrimidine"] = [PYR]
    res = {"spacers": SPACERS, "motifs": MOTIFS, "scrambled_set": scr, "pyrimidine_control": PYR,
           "spacer_definition": "nt between the motif's 3' base and the first base of the start codon"}

    # natural spacer distribution of exact GGAGG (and AGGAGG >= 5/6) in every development-cache window
    nat = {"spacers": SPACERS}
    for lab, sel in (("true", y == 1), ("decoy", y == 0)):
        idx = np.flatnonzero(sel)
        cnt5, cnt6 = np.zeros(len(SPACERS)), np.zeros(len(SPACERS))
        for s in range(0, len(idx), 200000):
            W = np.asarray(up[idx[s:s + 200000]])
            for j, d in enumerate(SPACERS):
                a = sc.up_idx(-(d + 5))
                cnt5[j] += (W[:, a:a + 5] == toks("GGAGG")).all(1).sum()
                a = sc.up_idx(-(d + 6))
                cnt6[j] += ((W[:, a:a + 6] == toks(SD)).sum(1) >= 5).sum()
        nat[f"GGAGG_per_1000_{lab}"] = r(1000 * cnt5 / len(idx), 3)
        nat[f"AGGAGG5of6_per_1000_{lab}"] = r(1000 * cnt6 / len(idx), 3)
        nat[f"n_{lab}"] = int(len(idx))
    ex = np.array(nat["GGAGG_per_1000_true"]) - np.array(nat["GGAGG_per_1000_decoy"])
    nat["GGAGG_excess_mode_spacer"] = int(SPACERS[int(np.argmax(ex))])
    ex6 = np.array(nat["AGGAGG5of6_per_1000_true"]) - np.array(nat["AGGAGG5of6_per_1000_decoy"])
    nat["AGGAGG5of6_excess_mode_spacer"] = int(SPACERS[int(np.argmax(ex6))])
    res["natural"] = nat
    print("natural spacer mode", nat["GGAGG_excess_mode_spacer"], nat["AGGAGG5of6_excess_mode_spacer"], flush=True)

    # backgrounds
    P = np.asarray(pos)
    Up, Sp = np.asarray(up[P]), np.asarray(st[P])[:, :HEAD]
    ok = clean(Up, Sp)
    weak = sd_best(Up, sc, SPACERS) <= 3
    nat_idx = P[ok & weak][: (300 if quick else N_NATIVE)]
    res["native_selection"] = {"pool": int(len(P)), "clean": int(ok.sum()), "sd_free": int((ok & weak).sum()),
                               "used": int(len(nat_idx)),
                               "rule": "true windows of the 20k development sample (IC.sample seed 0), no pad/N, best "
                                       "AGGAGG match <= 3/6 for every 6-mer ending at -2..-21; first N in sample "
                                       "order"}
    bg_idx = occ[: (300 if quick else N_BG)]
    Ub = np.asarray(up[bg_idx]).copy()
    a0, a1 = sc.up_idx(BG_REGION[0]), sc.up_idx(BG_REGION[1]) + 1
    c0, c1 = sc.up_idx(COMP_REGION[0]), sc.up_idx(COMP_REGION[1]) + 1
    brng = np.random.default_rng(SEED)
    for i in range(len(Ub)):
        comp = np.bincount(Ub[i, c0:c1], minlength=6)[2:6].astype(float)
        Ub[i, a0:a1] = brng.choice(np.arange(2, 6), size=a1 - a0, p=comp / comp.sum())
    designs = {
        "native": (np.asarray(up[nat_idx]), np.asarray(st[nat_idx])[:, :HEAD], np.asarray(fv[nat_idx])),
        "background": (Ub, np.asarray(st[bg_idx])[:, :HEAD], np.asarray(fv[bg_idx])),
    }
    res["background_rule"] = (f"published occlusion windows; {BG_REGION[0]}..{BG_REGION[1]} replaced by bases drawn "
                              f"i.i.d. from the window's own {COMP_REGION[0]}..{COMP_REGION[1]} composition (seed 0)")
    for dname, (U, S, F) in designs.items():
        t0 = time.time()
        PS = sc.pool("start", S)
        lo0 = sc.lo(sc.pool("up", U), PS, F)
        dres = {"n": int(len(U)), "base_p_mean": r(sig(lo0).mean(), 4), "base_logodds_mean": r(lo0.mean(), 4)}
        DL = {}
        for mname, seqs in motifs.items():
            Dl = np.zeros((len(U), len(SPACERS)))
            Dp = np.zeros_like(Dl)
            for sq in seqs:
                L = len(sq)
                for j, d in enumerate(SPACERS):
                    U2 = U.copy()
                    a = sc.up_idx(-(d + L))
                    U2[:, a:a + L] = toks(sq)
                    lo = sc.lo(sc.pool("up", U2), PS, F)
                    Dl[:, j] += (lo - lo0) / len(seqs)
                    Dp[:, j] += (sig(lo) - sig(lo0)) / len(seqs)
            DL[mname] = Dl
            m, lo_, hi_, bs = boot_cols(Dl, rng)
            am = np.array(SPACERS)[bs.argmax(1)]
            vals, cnts = np.unique(am, return_counts=True)
            dres[mname] = {
                "dlogodds": r(m, 4), "dlogodds_ci_lo": r(lo_, 4), "dlogodds_ci_hi": r(hi_, 4),
                "dp": r(Dp.mean(0), 5), **{f"dp_{k}": v for k, v in
                                          zip(("ci_lo", "ci_hi"), (r(x, 5) for x in boot_cols(Dp, rng)[1:3]))},
                "optimum_spacer": int(SPACERS[int(np.argmax(m))]),
                "optimum_boot_95": [int(np.percentile(am, 2.5)), int(np.percentile(am, 97.5))],
                "optimum_boot_counts": {int(v): int(c) for v, c in zip(vals, cnts)},
                "max_dlogodds": r(m.max(), 4),
                "half_max_spacers": [int(x) for x in np.array(SPACERS)[m >= m.max() / 2]],
            }
            print(dname, mname, dres[mname]["optimum_spacer"], dres[mname]["optimum_boot_95"],
                  dres[mname]["max_dlogodds"], flush=True)
        # consensus minus scrambled (paired): the motif-specific part
        dd = DL["AGGAGG"] - DL["scrambled"]
        m, lo_, hi_, bs = boot_cols(dd, rng)
        am = np.array(SPACERS)[bs.argmax(1)]
        dres["AGGAGG_minus_scrambled"] = {
            "dlogodds": r(m, 4), "dlogodds_ci_lo": r(lo_, 4), "dlogodds_ci_hi": r(hi_, 4),
            "optimum_spacer": int(SPACERS[int(np.argmax(m))]),
            "optimum_boot_95": [int(np.percentile(am, 2.5)), int(np.percentile(am, 97.5))],
            "max_dlogodds": r(m.max(), 4)}
        j = int(np.argmax(DL["AGGAGG"].mean(0)))
        dres["scrambled_fraction_of_consensus_at_optimum"] = r(DL["scrambled"].mean(0)[j] / DL["AGGAGG"].mean(0)[j], 3)
        res[dname] = dres
        print(f"  {dname} done in {time.time() - t0:.0f}s", flush=True)
    return res


# --------------------------------------------------------------------------------------------- section c

def start_occlusion(sc, U, S, F, rng, decompose):
    PU0, PS0 = sc.pool("up", U), sc.pool("start", S)
    lo0 = sc.lo(PU0, PS0, F)
    p0 = sig(lo0)
    n, k = len(U), len(START_POS)
    D = np.zeros((n, k))
    Dup, Dst = np.zeros((n, k)), np.zeros((n, k))
    for j, p in enumerate(START_POS):
        U2 = U.copy()
        U2[:, sc.up_idx(p)] = NTOK
        PU = sc.pool("up", U2)
        if p < sc.HEAD:
            S2 = S.copy()
            S2[:, p] = NTOK
            PS = sc.pool("start", S2)
        else:
            PS = PS0
        D[:, j] = p0 - sig(sc.lo(PU, PS, F))
        if decompose:
            Dup[:, j] = p0 - sig(sc.lo(PU, PS0, F))
            Dst[:, j] = p0 - sig(sc.lo(PU0, PS, F))
    mean, lo, hi, _ = boot_cols(D, rng)
    A = np.abs(D)
    am, alo, ahi, abs_bs = boot_cols(A, rng)
    out = {"mean_drop": r(mean), "ci_lo": r(lo), "ci_hi": r(hi), "mean_abs_delta": r(am, 6),
           "mean_abs_ci_lo": r(alo, 6), "mean_abs_ci_hi": r(ahi, 6),
           "mean_abs_delta_norm": r(am / am.max(), 4), "base_prob_mean": r(p0.mean(), 4)}
    # codon-position periodicity over codons 2..20 (positions 3..59)
    pp = np.array(START_POS)
    sel = (pp >= 3) & (pp < 60)
    cp = (pp % 3)
    per = {}
    for c in range(3):
        m_ = sel & (cp == c)
        v = A[:, m_].mean(1)
        mm, l_, h_, _ = boot_cols(v[:, None], rng)
        per[f"codon_pos{c + 1}"] = {"mean_abs": r(mm[0], 6), "ci_lo": r(l_[0], 6), "ci_hi": r(h_[0], 6)}
    ratio = A[:, sel & (cp == 2)].mean(1)
    other = A[:, sel & (cp != 2)].mean(1)
    rb = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        rb.append(ratio[i].mean() / other[i].mean())
    per["pos3_over_pos12"] = {"ratio": r(ratio.mean() / other.mean(), 4), "ci_lo": r(np.percentile(rb, 2.5), 4),
                              "ci_hi": r(np.percentile(rb, 97.5), 4)}
    # start-codon share of the summed mean |delta| over 0..62
    sc_share = A[:, :3].mean(0).sum() / A.mean(0).sum()
    shb = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        a_ = A[i].mean(0)
        shb.append(a_[:3].sum() / a_.sum())
    out["start_codon_share_of_0_62"] = {"share": r(sc_share, 4), "ci_lo": r(np.percentile(shb, 2.5), 4),
                                        "ci_hi": r(np.percentile(shb, 97.5), 4)}
    out["periodicity"] = per
    # per-codon summed |delta| (codon 1..20)
    out["per_codon_mean_abs"] = r([A[:, 3 * c:3 * c + 3].mean(0).sum() for c in range(20)], 6)
    if decompose:
        out["drop_start_window_only"] = ci_dict(Dst, rng)
        out["drop_upstream_halo_only"] = ci_dict(Dup, rng)
        out["mean_abs_start_window_only"] = r(np.abs(Dst).mean(0), 6)
        out["mean_abs_upstream_halo_only"] = r(np.abs(Dup).mean(0), 6)
    return out


def section_c(trained, rand, quick):
    up, st, fv, y, pos, neg, occ = base_windows()
    o = occ[:300] if quick else occ
    U, S, F = np.asarray(up[o]), np.asarray(st[o])[:, :trained.orf_head_bp], np.asarray(fv[o])
    assert clean(U, S).all()
    rng = np.random.default_rng(SEED)
    res = {"positions_bp": START_POS, "n_windows": int(len(U)),
           "windows": "the published occlusion windows (interp_controls development set, IC.sample seed 0)"}
    t0 = time.time()
    res["trained"] = start_occlusion(Scorer(trained), U, S, F, rng, decompose=True)
    print("c trained", time.time() - t0, res["trained"]["start_codon_share_of_0_62"],
          res["trained"]["periodicity"]["pos3_over_pos12"], flush=True)
    res["random"] = {}
    for s, m in rand.items():
        oc = start_occlusion(Scorer(m), U, S, F, rng, decompose=False)
        res["random"][f"seed{s}"] = {k: oc[k] for k in ("mean_abs_delta", "mean_abs_delta_norm", "base_prob_mean",
                                                        "periodicity", "start_codon_share_of_0_62",
                                                        "per_codon_mean_abs")}
        print("c random", s, oc["start_codon_share_of_0_62"], oc["periodicity"]["pos3_over_pos12"], flush=True)
    # trained magnitude against the upstream profile of interp_controls (same model, same 4,000 windows)
    icj = json.load(open(os.path.join(DM.PAPER_ROOT, "data", "species_out", "interp_controls.json")))
    upabs = np.array(icj["development"]["occlusion_trained"]["mean_abs_delta"])
    upbp = np.array(icj["development"]["occlusion_window_bp"])
    a = np.array(res["trained"]["mean_abs_delta"])
    res["vs_upstream"] = {
        "upstream_max_mean_abs": r(upabs.max(), 6), "upstream_argmax_bp": int(upbp[int(np.argmax(upabs))]),
        "start_window_max_mean_abs": r(a.max(), 6), "start_window_argmax_bp": int(START_POS[int(np.argmax(a))]),
        "ratio_start_codon_max_over_upstream_max": r(a[:3].max() / upabs.max(), 3),
        "start_codon_share_of_-90_+62": r(a[:3].sum() / (a.sum() + upabs.sum()), 4),
        "sd_zone_share_of_-90_+62": r(upabs[(upbp >= SD_ZONE[0]) & (upbp <= SD_ZONE[1])].sum() /
                                      (a.sum() + upabs.sum()), 4),
        "source_upstream": "interp_controls.json development.occlusion_trained.mean_abs_delta (same windows)",
    }
    return res


# --------------------------------------------------------------------------------------------- section d

def section_d(trained, quick):
    sc = Scorer(trained)
    up, st, fv, y, pos, neg, occ = base_windows()
    o = occ[:300] if quick else occ
    U, S, F = np.asarray(up[o]), np.asarray(st[o])[:, :sc.HEAD], np.asarray(fv[o])
    rng = np.random.default_rng(SEED)
    orig = np.array(["".join("NNACGT"[c] for c in row[:3]) for row in S])
    lo_orig = sc.lo(sc.pool("up", U), sc.pool("start", S), F)
    LO = {}
    for c in CODONS:
        U2, S2 = U.copy(), S.copy()
        U2[:, sc.up_idx(0):sc.up_idx(3)] = toks(c)
        S2[:, :3] = toks(c)
        LO[c] = sc.lo(sc.pool("up", U2), sc.pool("start", S2), F)
    res = {"codons": CODONS, "n_windows": int(len(U)),
           "original_codon_counts": {k: int(v) for k, v in zip(*np.unique(orig, return_counts=True))},
           "base_p_mean": r(sig(lo_orig).mean(), 4)}
    per = {}
    for c in CODONS:
        p = sig(LO[c])
        d = LO[c] - LO["ATG"]
        pm, plo, phi, _ = boot_cols(p[:, None], rng)
        dm, dlo, dhi, _ = boot_cols(d[:, None], rng)
        dom, dolo, dohi, _ = boot_cols((LO[c] - lo_orig)[:, None], rng)
        per[c] = {"p_mean": r(pm[0], 4), "p_ci": [r(plo[0], 4), r(phi[0], 4)],
                  "dlogodds_vs_ATG": r(dm[0], 4), "dlogodds_vs_ATG_ci": [r(dlo[0], 4), r(dhi[0], 4)],
                  "dlogodds_vs_original": r(dom[0], 4), "dlogodds_vs_original_ci": [r(dolo[0], 4), r(dohi[0], 4)],
                  "frac_windows_p_below_0.5": r((p < 0.5).mean(), 4)}
        by = {}
        for oc in ("ATG", "GTG", "TTG"):
            m_ = orig == oc
            if m_.sum():
                by[oc] = {"n": int(m_.sum()), "dlogodds_vs_ATG": r(d[m_].mean(), 4), "p_mean": r(p[m_].mean(), 4)}
        per[c]["by_original_codon"] = by
    res["swap"] = per
    print("d", {c: (per[c]["p_mean"], per[c]["dlogodds_vs_ATG"]) for c in CODONS}, flush=True)
    # data side: start-codon usage of every true / decoy candidate of the development cache
    use = {}
    for lab, sel in (("true", y == 1), ("decoy", y == 0)):
        idx = np.flatnonzero(sel)
        cnt = {}
        for s in range(0, len(idx), 200000):
            Sx = np.asarray(st[idx[s:s + 200000]])[:, :3]
            code = Sx[:, 0].astype(np.int64) * 36 + Sx[:, 1] * 6 + Sx[:, 2]
            for c in ("ATG", "GTG", "TTG"):
                t = toks(c)
                cnt[c] = cnt.get(c, 0) + int((code == t[0] * 36 + t[1] * 6 + t[2]).sum())
        tot = len(idx)
        use[lab] = {"n": int(tot), **{c: {"count": cnt[c], "frac": r(cnt[c] / tot, 4)} for c in cnt}}
    llr = {}
    for c in ("GTG", "TTG"):
        tX, tA, dX, dA = (use["true"][c]["count"], use["true"]["ATG"]["count"], use["decoy"][c]["count"],
                          use["decoy"]["ATG"]["count"])
        v = np.log(tX / tA) - np.log(dX / dA)
        se = np.sqrt(1 / tX + 1 / tA + 1 / dX + 1 / dA)
        llr[c] = {"llr_vs_ATG": r(v, 4), "ci": [r(v - 1.96 * se, 4), r(v + 1.96 * se, 4)]}
    use["llr_true_vs_decoy"] = llr
    use["source"] = "every window of the development cache (cache/interp_dev98_up90st60_det.npz)"
    res["usage"] = use
    print("usage", use["true"], llr, flush=True)
    return res


# --------------------------------------------------------------------------------------- section g (codon x SD)

G_CODONS = ["ATG", "GTG", "TTG"]


def section_g(trained, quick):
    sc = Scorer(trained)
    up, st, fv, y, pos, neg, occ = base_windows()
    P = np.asarray(pos)
    Up, Sp = np.asarray(up[P]), np.asarray(st[P])[:, :sc.HEAD]
    ok = clean(Up, Sp)
    weak = sd_best(Up, sc, SPACERS) <= 3
    nat_idx = P[ok & weak][: (300 if quick else N_NATIVE)]  # exactly section b's native genes
    U0, S0, F = np.asarray(up[nat_idx]), np.asarray(st[nat_idx])[:, :sc.HEAD], np.asarray(fv[nat_idx])
    orig = [toks(c) for c in G_CODONS]
    oc = np.array([next((c for c, t in zip(G_CODONS, orig) if (S0[i, :3] == t).all()), "other")
                   for i in range(len(S0))])
    rng = np.random.default_rng(SEED)
    res = {"n": int(len(U0)), "original_codon_counts": {c: int((oc == c).sum()) for c in G_CODONS + ["other"]},
           "spacers": SPACERS, "codons": {}}
    LO0, G = {}, {}
    for c in G_CODONS:
        U, S = U0.copy(), S0.copy()
        S[:, 0:3] = toks(c)
        j0 = sc.up_idx(0)
        U[:, j0:j0 + 3] = toks(c)
        PS = sc.pool("start", S)
        lo0 = sc.lo(sc.pool("up", U), PS, F)
        D = np.zeros((len(U), len(SPACERS)))
        for j, d in enumerate(SPACERS):
            U2 = U.copy()
            a = sc.up_idx(-(d + 6))
            U2[:, a:a + 6] = toks(SD)
            D[:, j] = sc.lo(sc.pool("up", U2), PS, F) - lo0
        m, lo_, hi_, _ = boot_cols(D, rng)
        LO0[c], G[c] = lo0, D
        jb = int(np.argmax(m))
        res["codons"][c] = {"base_logodds_mean": r(lo0.mean(), 4), "base_p_mean": r(sig(lo0).mean(), 4),
                            "gain": r(m, 4), "gain_ci_lo": r(lo_, 4), "gain_ci_hi": r(hi_, 4),
                            "best_spacer": int(SPACERS[jb]), "max_gain": r(m[jb], 4),
                            "p_with_sd_at_best_mean": r(sig(lo0 + D[:, jb]).mean(), 4)}
        print("g", c, res["codons"][c]["best_spacer"], res["codons"][c]["max_gain"], flush=True)
    jA = int(np.argmax(G["ATG"].mean(0)))
    res["interaction"] = {"spacer": int(SPACERS[jA]), "codons": {}}
    for c in G_CODONS:
        cell = {}
        for k, A in (("without", LO0[c][:, None]), ("with", (LO0[c] + G[c][:, jA])[:, None]),
                     ("gain", G[c][:, jA][:, None])):
            mm, l_, h_, _ = boot_cols(A, rng)
            cell[k] = {"mean": r(mm[0], 4), "ci": [r(l_[0], 4), r(h_[0], 4)]}
        cell["p_without"] = r(sig(LO0[c]).mean(), 4)
        cell["p_with"] = r(sig(LO0[c] + G[c][:, jA]).mean(), 4)
        res["interaction"]["codons"][c] = cell
    res["gain_minus_ATG"] = {}
    for c in ("GTG", "TTG"):
        mm, l_, h_, _ = boot_cols((G[c][:, jA] - G["ATG"][:, jA])[:, None], rng)
        res["gain_minus_ATG"][c] = {"at_spacer": int(SPACERS[jA]), "diff": r(mm[0], 4),
                                    "ci": [r(l_[0], 4), r(h_[0], 4)]}
    print("g interaction", {c: res["interaction"]["codons"][c]["gain"]["mean"] for c in G_CODONS},
          res["gain_minus_ATG"], flush=True)
    return res


# ------------------------------------------------------------------------------------------ section e (lineage)

def phylum_map():
    G = json.load(open(TAX))["genus"]
    return lambda name: (G.get(name.split("_")[0].lower()) or {}).get("phylum")


def pergenome(sc, quick):
    """Per development genome: all true windows (sequence statistics) and <= CAP random clean true windows (model)."""
    fastas = sorted(glob.glob(os.path.join(EVAL_DIR, "*.fasta")))[:98]
    ph = phylum_map()
    rng = np.random.default_rng(SEED)
    rows, U_, S_, F_, G_ = [], [], [], [], []
    for gi, fa in enumerate(fastas):
        name = os.path.basename(fa)[:-6]
        gff = gff_or_warn(fa)
        if gff is None:
            continue
        gt_by = load_ground_truth_by_seqid(gff, "gff")
        recs = read_fasta(fa)
        PU, PS, PF, NU = [], [], [], []
        for rid, seq in recs.items():
            if len(seq) < MIN_CONTIG:
                continue
            gt = ground_truth_for_record(gt_by, rid, fasta_ids=list(recs))
            cands, fw, rc, n = B._candidates(seq, B.DEFAULT_GENETIC_CODE)
            pos = [c for c in cands if c in gt]
            neg = [c for c in cands if c not in gt]
            if not pos:
                continue
            u, s = B.halo_windows(fw, rc, n, pos, B.DEFAULT_UP, B.DEFAULT_HEAD)
            PU.append(u), PS.append(s), PF.append(candidate_feats(pos, fw, rc, n))
            nn = [neg[i] for i in rng.choice(len(neg), size=min(len(neg), 4000), replace=False)]
            NU.append(B.halo_windows(fw, rc, n, nn, B.DEFAULT_UP, B.DEFAULT_HEAD)[0])
        if not PU:
            continue
        U, S, F, NUa = np.concatenate(PU), np.concatenate(PS), np.concatenate(PF), np.concatenate(NU)
        NUa = NUa[rng.permutation(len(NUa))[:4000]]
        ok = clean(U, S)
        okn = ~(NUa == 0).any(1) & ~(NUa == 1).any(1)
        Uc, Nc = U[ok], NUa[okn]
        sdT, sdN = sd_best(Uc, sc, range(3, 14)) >= 4, sd_best(Nc, sc, range(3, 14)) >= 4
        purT, purN = purine_frac(Uc, sc), purine_frac(Nc, sc)
        regT = Uc[:, sc.up_idx(-14):sc.up_idx(-7) + 1]
        regN = Nc[:, sc.up_idx(-14):sc.up_idx(-7) + 1]
        comp = {f"{b}_-14_-7_{lab}": r((reg == TOK[b]).mean(), 4) for b in "AG" for lab, reg in
                (("true", regT), ("decoy", regN))}
        rows.append({"genome": name, "phylum": ph(name), "n_true": int(ok.sum()), "n_decoy": int(okn.sum()),
                     "purine_-14_-7_true": r(purT.mean(), 4), "purine_-14_-7_decoy": r(purN.mean(), 4),
                     "purine_poor_true": r((purT < 0.5).mean(), 4), "purine_poor_decoy": r((purN < 0.5).mean(), 4),
                     "sd_share_true": r(sdT.mean(), 4), "sd_share_decoy": r(sdN.mean(), 4), **comp})
        k = np.flatnonzero(ok)
        k = np.sort(rng.choice(k, size=min(len(k), 40 if quick else CAP_PER_GENOME), replace=False))
        U_.append(U[k]), S_.append(S[k]), F_.append(F[k]), G_.append(np.full(len(k), len(rows) - 1))
        if (gi + 1) % 20 == 0:
            print(f"  [e] {gi + 1}/{len(fastas)} genomes", flush=True)
    return rows, np.concatenate(U_), np.concatenate(S_), np.concatenate(F_), np.concatenate(G_)


def sd_share_of(prof, bp):
    v = np.clip(prof, 0, None)
    z = (bp >= SD_ZONE[0]) & (bp <= SD_ZONE[1])
    return float(v[z].sum() / v.sum()) if v.sum() > 0 else float("nan")


def section_e(trained, quick):
    sc = Scorer(trained)
    H, UP = sc.H, sc.UP
    rows, U, S, F, G = pergenome(sc, quick)
    from collections import Counter

    phyla = [p for p, c in Counter(x["phylum"] for x in rows).most_common() if p and c >= MIN_GENOMES_PHYLUM]
    sel = np.isin(np.array([rows[g]["phylum"] for g in G], dtype=object), phyla)
    U, S, F, G = U[sel], S[sel][:, :sc.HEAD], F[sel], G[sel]
    gph = np.array([rows[g]["phylum"] for g in G], dtype=object)
    print(f"[e] phyla {phyla}: {len(U)} windows", flush=True)
    t0 = time.time()
    PS = sc.pool("start", S)
    lo0 = sc.lo(sc.pool("up", U), PS, F)
    p0 = sig(lo0)
    bp = np.arange(UP) - UP
    D = np.zeros((len(U), UP), np.float32)
    for j in range(UP):
        U2 = U.copy()
        U2[:, H + j] = NTOK
        D[:, j] = p0 - sig(sc.lo(sc.pool("up", U2), PS, F))
    print(f"[e] occlusion {time.time() - t0:.0f}s", flush=True)
    sdw = sd_best(U, sc, range(3, 14)) >= 4
    weak = sd_best(U, sc, SPACERS) <= 3
    # implant AGGAGG at spacer 7 into SD-free windows
    U2 = U.copy()
    a = sc.up_idx(-(7 + 6))
    U2[:, a:a + 6] = toks(SD)
    dimpl = sc.lo(sc.pool("up", U2), PS, F) - lo0
    rng = np.random.default_rng(SEED)
    out = {"phyla": phyla, "window_bp": bp.tolist(), "sd_zone_bp": list(SD_ZONE), "per_genome": rows,
           "cap_per_genome": CAP_PER_GENOME, "min_genomes": MIN_GENOMES_PHYLUM, "by_phylum": {}}
    for p in phyla:
        gs = sorted(set(G[gph == p].tolist()))
        gm = {g: G == g for g in gs}

        def stats(mask_extra=None):
            gD = {}
            for g in gs:
                m_ = gm[g] if mask_extra is None else gm[g] & mask_extra
                if m_.sum():
                    gD[g] = (D[m_].sum(0), int(m_.sum()))
            if not gD:
                return None
            keys = list(gD)
            tot = sum(v[0] for v in gD.values()) / sum(v[1] for v in gD.values())
            bs_prof, bs_share = [], []
            for _ in range(BOOT):
                kk = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
                pr = sum(gD[k][0] for k in kk) / sum(gD[k][1] for k in kk)
                bs_prof.append(pr)
                bs_share.append(sd_share_of(pr, bp))
            bs_prof = np.array(bs_prof)
            return {"n_genomes": len(keys), "n_windows": int(sum(v[1] for v in gD.values())),
                    "mean_drop": r(tot), "ci_lo": r(np.percentile(bs_prof, 2.5, 0)),
                    "ci_hi": r(np.percentile(bs_prof, 97.5, 0)),
                    "sd_zone_share": r(sd_share_of(tot, bp), 4),
                    "sd_zone_share_ci": [r(np.nanpercentile(bs_share, 2.5), 4), r(np.nanpercentile(bs_share, 97.5), 4)],
                    "peak_bp": int(bp[int(np.argmax(tot))]), "peak_drop": r(tot.max()),
                    "sum_positive_drop": r(np.clip(tot, 0, None).sum(), 4)}

        allw = stats()
        e = {"all": allw, "sd_present": stats(sdw), "sd_absent": stats(~sdw)}
        e["per_genome_sd_zone_share"] = {rows[g]["genome"]: r(sd_share_of(D[gm[g]].mean(0), bp), 4) for g in gs}
        e["base_p_mean"] = r(p0[np.isin(G, gs)].mean(), 4)
        # sequence statistics over every clean true gene / decoy of the phylum's genomes (genome-weighted means)
        rr = [rows[g] for g in gs]
        for k in ("purine_-14_-7_true", "purine_-14_-7_decoy", "purine_poor_true", "purine_poor_decoy",
                  "sd_share_true", "sd_share_decoy", "A_-14_-7_true", "A_-14_-7_decoy", "G_-14_-7_true",
                  "G_-14_-7_decoy"):
            v = np.array([x[k] for x in rr])
            bsv = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
            e[k] = {"mean_over_genomes": r(v.mean(), 4), "ci": [r(np.percentile(bsv, 2.5), 4),
                                                                r(np.percentile(bsv, 97.5), 4)]}
        e["n_true_genes_all"] = int(sum(x["n_true"] for x in rr))
        # implant: AGGAGG at spacer 7 in the phylum's SD-free windows, genome bootstrap
        gI = {g: dimpl[gm[g] & weak] for g in gs if (gm[g] & weak).sum()}
        if gI:
            keys = list(gI)
            allv = np.concatenate([gI[k] for k in keys])
            bsv = []
            for _ in range(BOOT):
                kk = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
                bsv.append(np.concatenate([gI[k] for k in kk]).mean())
            e["implant_AGGAGG_spacer7_sd_free"] = {"n_windows": int(len(allv)), "n_genomes": len(keys),
                                                   "dlogodds": r(allv.mean(), 4),
                                                   "ci": [r(np.percentile(bsv, 2.5), 4),
                                                          r(np.percentile(bsv, 97.5), 4)]}
        out["by_phylum"][p] = e
        print(p, allw["n_genomes"], allw["n_windows"], allw["sd_zone_share"], allw["sd_zone_share_ci"],
              e["purine_-14_-7_true"]["mean_over_genomes"], e["sd_share_true"]["mean_over_genomes"],
              e.get("implant_AGGAGG_spacer7_sd_free", {}).get("dlogodds"), flush=True)
    # across genomes: model SD dependence vs sequence SD usage (Spearman over the analyzed genomes)
    from scipy.stats import spearmanr

    xs, ys = [], []
    for p in phyla:
        for gname, sh in out["by_phylum"][p]["per_genome_sd_zone_share"].items():
            row = next(x for x in rows if x["genome"] == gname)
            xs.append(row["sd_share_true"]), ys.append(sh)
    rho, pv = spearmanr(xs, ys)
    out["genome_level_spearman_sdshare_vs_occlusion_share"] = {"rho": r(rho, 3), "p": float(f"{pv:.2e}"),
                                                               "n_genomes": len(xs)}
    print("spearman", rho, pv, flush=True)
    return out


# ----------------------------------------------------------------------------------------------- main

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="b,c,d,e,g")
    ap.add_argument("--quick", action="store_true", help="small n, for testing (not for the paper)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    secs = [s.strip() for s in a.sections.split(",") if s.strip()]
    t_all = time.time()
    ck, trained, rand = IC.load_models()
    # the split scorer equals forward() exactly
    up, st, fv, y, pos, neg, occ = base_windows()
    o = occ[:64]
    ref = IC.coding_prob(trained, np.asarray(up[o]), np.asarray(st[o])[:, :trained.orf_head_bp], np.asarray(fv[o]))
    sc = Scorer(trained)
    mine = sig(sc.lo(sc.pool("up", np.asarray(up[o])), sc.pool("start", np.asarray(st[o])[:, :60]),
                     np.asarray(fv[o])))
    assert np.abs(ref - mine).max() < 1e-5, np.abs(ref - mine).max()
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    fns = {"b": lambda: section_b(trained, a.quick), "c": lambda: section_c(trained, rand, a.quick),
           "d": lambda: section_d(trained, a.quick), "e": lambda: section_e(trained, a.quick),
           "g": lambda: section_g(trained, a.quick)}
    keys = {"b": "b_sd_spacing", "c": "c_start_occlusion", "d": "d_start_codon_swap", "e": "e_lineage",
            "g": "g_codon_by_sd"}
    times = res.get("provenance", {}).get("section_runtime_s", {})
    for s in secs:
        t0 = time.time()
        res[keys[s]] = fns[s]()
        times[s] = round(time.time() - t0)
        print(f"== section {s}: {times[s]} s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    sh = lambda c, dd: subprocess.run(c, cwd=dd, capture_output=True, text=True).stdout.strip()  # noqa: E731
    icj = json.load(open(os.path.join(DM.PAPER_ROOT, "data", "species_out", "interp_controls.json")))
    res["a_upstream_occlusion"] = {"source": "data/species_out/interp_controls.json (development)",
                                   "interp_controls_provenance": icj["provenance"]}
    res["provenance"] = {
        "model": DM.stem("cl1"), "checkpoint": os.path.relpath(ck, DM.REPO), "checkpoint_sha256": sha256(ck),
        "random_init": "interp_controls.load_models: GeneModel(**checkpoint config), torch.manual_seed(seed), "
                       f"seeds {list(IC.SEEDS)}",
        "repo_commit": sh(["git", "rev-parse", "--short", "HEAD"], DM.REPO),
        "paper_repo_commit": sh(["git", "rev-parse", "--short", "HEAD"], DM.PAPER_ROOT),
        "date": datetime.date.today().isoformat(), "producer": "code/producers/interp_mechanisms.py",
        "device": "cpu", "torch_threads": torch.get_num_threads(), "seed": SEED, "bootstrap": BOOT,
        "quick": bool(a.quick),
        "windows": f"cache/{os.path.basename(IC.DEV_CACHE)} (build_halo_cache.build_detection on the first 98 sorted "
                   "FASTAs of $DGF_EVAL_DIR, neg_per_pos 8, seed 0); section e rebuilds per-genome windows from the "
                   "same 98 genomes with the same primitives",
        "eval_dir": EVAL_DIR,
        "window_geometry": {"upstream_bp": trained.upstream_bp, "halo": trained.halo,
                            "start_bp": trained.orf_head_bp, "start_tower": "Conv1d k3 s3 (codons) + attention pool",
                            "upstream_receptive_field_bp": 1 + (7 - 1) * sum(trained.non_coding_dilations)},
        "mask_token": "N (token 1)", "score": "softmax coding probability p; log-odds = logit(1) - logit(0)",
        "fv": "held fixed under every edit",
        "section_runtime_s": times, "total_runtime_s_this_call": round(time.time() - t_all),
    }
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
