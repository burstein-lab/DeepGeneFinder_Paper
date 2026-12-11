#!/usr/bin/env python
"""interp_controls.json: controls for the attribution claims (CPU only).

Runs interpret.py's RBS probe on the released network and on randomly initialized copies (seeds 0-2), a probe-target
scan across the upstream region, and occlusion of each upstream base (masked to N) with a bootstrap 95% CI, on the
training-cache windows and on true / decoy windows of the 98 development genomes ($DGF_EVAL_DIR). The paper uses only
the development-window occlusion (Fig. 3a).

    CUDA_VISIBLE_DEVICES= nice -n 19 python code/producers/interp_controls.py
"""
from __future__ import annotations

import datetime
import glob
import json
import os
import subprocess
import sys

_HD = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HD))
import dgf_models as DM  # noqa: E402

sys.path.insert(0, DM.REPO)
os.chdir(DM.REPO)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from gene_finder.model import GeneModel, _extract_model_params  # noqa: E402
from gene_finder.utils.default_paths import EVAL_DIR  # noqa: E402
from gene_finder.utils.model_utils import filter_model_kwargs  # noqa: E402

TRAIN_CACHE = os.path.join(DM.REPO, "cache", "sp_up90st60_det.npz")
DEV_CACHE = os.path.join(DM.REPO, "cache", "interp_dev98_up90st60_det.npz")
OUT = os.path.join(DM.PAPER_ROOT, "data", "species_out", "interp_controls.json")
N_PROBE = 20000
N_OCCL = 4000
SEEDS = (0, 1, 2)
DEV = torch.device("cpu")
torch.set_num_threads(int(os.environ.get("DGF_THREADS", "8")))


def load_models():
    ck = DM.ckpt("cl1")
    raw = torch.load(ck, map_location="cpu", weights_only=False)
    trained = GeneModel.from_checkpoint(ck, device="cpu", checkpoint=raw).eval()
    params = _extract_model_params(raw)
    params.setdefault("encoder_norm", trained.__dict__.get("encoder_norm", "none"))
    rand = {}
    for s in SEEDS:
        torch.manual_seed(s)
        m = GeneModel(**filter_model_kwargs(GeneModel, params)).eval()
        assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in trained.parameters())
        rand[s] = m
    return ck, trained, rand


def dev_cache():
    if os.path.exists(DEV_CACHE):
        d = np.load(DEV_CACHE)
        return d["up"], d["st"], d["fv"], d["y"]
    from gene_finder.data import build_halo_cache as B

    fastas = sorted(glob.glob(os.path.join(EVAL_DIR, "*.fasta")))[:98]
    up, st, fv, y = B.build_detection(fastas, 90, 60, neg_per_pos=8, max_total=900_000, seed=0)
    np.savez(DEV_CACHE, up=up, st=st, fv=fv, y=y)
    return up, st, fv, y


def sample(y, n, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), size=min(10 * n, len(y)), replace=False)
    yb = y[idx]
    return idx[yb == 1][:n], idx[yb == 0][:n]


@torch.no_grad()
def boundary_feats(m, up_rows):
    H, UP = m.halo, m.upstream_bp
    out = []
    for s in range(0, len(up_rows), 4096):
        x = torch.from_numpy(np.ascontiguousarray(up_rows[s:s + 4096])).long()
        e = m.embed(x)
        out.append(m.encoders["up"](e)[:, H + UP - 1].float().numpy())
    return np.concatenate(out)


def purine_label(up_rows, H, UP, lo, hi):
    """1 if the window [lo, hi) bp relative to the start is >= 70% A/G (median split if one class is < 5%)."""
    reg = up_rows[:, H + UP + lo:H + UP + hi]
    pr = ((reg == 2) | (reg == 4)).mean(1)
    lab = (pr >= 0.7).astype(int)
    if lab.mean() < 0.05 or lab.mean() > 0.95:
        lab = (pr >= np.median(pr)).astype(int)
    return lab


def probe(X, lab, reps=5):
    """interpret.py's probe: 4-fold ROC AUC x reps of a standardized logistic regression (mean, 95% range)."""
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    aucs = []
    for tr, te in RepeatedStratifiedKFold(n_splits=4, n_repeats=reps, random_state=0).split(Xs, lab):
        clf = LogisticRegression(max_iter=500, C=1.0).fit(Xs[tr], lab[tr])
        aucs.append(roc_auc_score(lab[te], clf.decision_function(Xs[te])))
    a = np.array(aucs)
    return {"auc": round(float(a.mean()), 3), "lo": round(float(np.percentile(a, 2.5)), 3),
            "hi": round(float(np.percentile(a, 97.5)), 3), "n_folds": len(a)}


@torch.no_grad()
def coding_prob(m, U, S, F):
    out = []
    for s in range(0, len(U), 4096):
        o = m(x_up=torch.from_numpy(np.ascontiguousarray(U[s:s + 4096])).long(),
              x_start=torch.from_numpy(np.ascontiguousarray(S[s:s + 4096])).long(),
              fv=torch.from_numpy(np.ascontiguousarray(F[s:s + 4096])).float())
        out.append(torch.softmax(o.float(), 1)[:, 1].numpy())
    return np.concatenate(out)


def occlusion(m, U, S, F, rng):
    H, UP = m.halo, m.upstream_bp
    base = coding_prob(m, U, S, F)
    D = np.zeros((len(U), UP), np.float32)
    for p in range(UP):
        u2 = U.copy()
        u2[:, H + p] = 1
        D[:, p] = base - coding_prob(m, u2, S, F)
    mean = D.mean(0)
    absm = np.abs(D).mean(0)
    B = 1000
    bs = np.empty((B, UP), np.float32)
    for b in range(B):
        bs[b] = D[rng.integers(0, len(D), len(D))].mean(0)
    return D, {
        "mean_drop": [round(float(v), 5) for v in mean],
        "ci_lo": [round(float(v), 5) for v in np.percentile(bs, 2.5, 0)],
        "ci_hi": [round(float(v), 5) for v in np.percentile(bs, 97.5, 0)],
        "mean_abs_delta": [round(float(v), 6) for v in absm],
        "mean_abs_delta_norm": [round(float(v / absm.max()), 4) for v in absm],
        "base_prob_mean": round(float(base.mean()), 4),
    }


def summarise_profile(bp, prof, zone=(-14, -6)):
    v = np.asarray(prof)
    top5 = sorted(int(x) for x in bp[np.argsort(-v)[:5]])
    inz = (bp >= zone[0]) & (bp < zone[1] + 1)
    share = float(v[inz].sum() / v.sum()) if v.sum() > 0 else float("nan")
    return {"top5_bp": top5, "argmax_bp": int(bp[int(np.argmax(v))]),
            "share_in_sd_zone": round(share, 3), "sd_zone_bp": list(zone)}


def run_set(name, up, st, fv, y, trained, rand):
    H, UP, HEAD = trained.halo, trained.upstream_bp, trained.orf_head_bp
    pos, neg = sample(y, N_PROBE)
    Up = np.asarray(up[np.sort(pos)])
    lab = purine_label(Up, H, UP, -14, -6)
    res = {"n_true_windows": int(len(Up)), "label_positive_rate": round(float(lab.mean()), 3)}
    feats = {"trained": boundary_feats(trained, Up)}
    for s, m in rand.items():
        feats[f"random_seed{s}"] = boundary_feats(m, Up)
    # control: the raw embedding of the boundary base alone
    with torch.no_grad():
        rawe = trained.embed(torch.from_numpy(Up[:, H + UP - 1]).long()).float().numpy()
    pr = {k: probe(v, lab) for k, v in feats.items()}
    pr["raw_boundary_base"] = probe(rawe, lab)
    ra = [pr[f"random_seed{s}"]["auc"] for s in rand]
    pr["random_mean"] = round(float(np.mean(ra)), 3)
    res["probe_sd_-14_-6"] = pr
    # target scan: 8-bp windows [a, a+8), trained vs random seed 0
    scan = {"window_start_bp": [], "trained": [], "random_seed0": []}
    for a in range(-60, -9, 2):
        lb = purine_label(Up, H, UP, a, a + 8)
        scan["window_start_bp"].append(a)
        scan["trained"].append(probe(feats["trained"], lb, reps=1)["auc"])
        scan["random_seed0"].append(probe(feats["random_seed0"], lb, reps=1)["auc"])
    res["probe_target_scan"] = scan
    # occlusion (true windows, seed 0), released + random networks
    o = np.sort(pos[:N_OCCL])
    U, S, F = np.asarray(up[o]), np.asarray(st[o])[:, :HEAD], np.asarray(fv[o])
    rng = np.random.default_rng(0)
    bp = np.arange(UP) - UP
    _, occ = occlusion(trained, U, S, F, rng)
    occ["summary_mean_drop"] = summarise_profile(bp, np.clip(occ["mean_drop"], 0, None))
    res["occlusion_trained"] = occ
    res["occlusion_random"] = {}
    for s, m in rand.items():
        _, oc = occlusion(m, U, S, F, rng)
        res["occlusion_random"][f"seed{s}"] = {k: oc[k] for k in ("mean_abs_delta", "mean_abs_delta_norm",
                                                                   "base_prob_mean")}
        res["occlusion_random"][f"seed{s}"]["summary_abs"] = summarise_profile(bp, oc["mean_abs_delta"])
    res["occlusion_trained"]["summary_abs"] = summarise_profile(bp, occ["mean_abs_delta"])
    res["occlusion_window_bp"] = bp.tolist()
    res["n_occlusion_windows"] = int(len(U))
    print(name, json.dumps(res["probe_sd_-14_-6"]), res["occlusion_trained"]["summary_mean_drop"], flush=True)
    return res


def main():
    ck, trained, rand = load_models()
    out = {}
    d = np.load(TRAIN_CACHE, mmap_mode="r")
    out["training_cache"] = run_set("training_cache", d["up"], d["st"], d["fv"], d["y"], trained, rand)
    out["development"] = run_set("development", *dev_cache(), trained, rand)
    sh = lambda c, dd: subprocess.run(c, cwd=dd, capture_output=True, text=True).stdout.strip()  # noqa: E731
    out["provenance"] = {
        "model": DM.stem("cl1"), "checkpoint": os.path.relpath(ck, DM.REPO),
        "random_init": f"GeneModel(**checkpoint config), torch.manual_seed(seed) before construction, seeds {list(SEEDS)}",
        "repo_commit": sh(["git", "rev-parse", "--short", "HEAD"], DM.REPO),
        "paper_repo_commit": sh(["git", "rev-parse", "--short", "HEAD"], DM.PAPER_ROOT),
        "date": datetime.date.today().isoformat(), "producer": "code/producers/interp_controls.py", "device": "cpu",
        "windows": {"training_cache": "cache/sp_up90st60_det.npz (training cache, first 668 ncbi_train_v3 genomes)",
                    "development": f"cache/{os.path.basename(DEV_CACHE)}: build_halo_cache.build_detection on the "
                                   "first 98 sorted FASTAs of $DGF_EVAL_DIR (neg_per_pos 8, seed 0)"},
        "probe": "interpret.py protocol: boundary (-1 bp) upstream-encoder feature, purine-rich (>=70% A/G) label, "
                 "standardised logistic regression; AUC mean and 2.5/97.5 percentiles over 4-fold x 5 repeats",
        "occlusion": "each upstream base masked to N (token 1); drop in softmax coding probability on true windows; "
                     "bootstrap (1000) 95% CI over windows",
    }
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
