#!/usr/bin/env python
"""The paper's detection-ROC definition, imported by code/rerun_gbm_producers.py --stage roc.

``roc(scored, total_gt)`` sweeps (score, is_exact) pairs by descending score: TPR = tp / total_gt, FPR = fp /
negatives, trapezoid AUC, downsampled to ~300 points.
"""
from __future__ import annotations

import numpy as np


def roc(scored, total_gt, n_points=300):
    """Return {fpr, tpr, auc, n_pos, n_neg} for (score, is_exact) pairs, or None if undefined."""
    scored = [(s, t) for (s, t) in scored if s is not None]
    n_neg = sum(1 for _, t in scored if not t)
    if not scored or total_gt == 0 or n_neg == 0:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    tp = fp = 0
    fpr, tpr = [0.0], [0.0]
    for _, is_tp in scored:
        tp += int(is_tp)
        fp += int(not is_tp)
        fpr.append(fp / n_neg)
        tpr.append(tp / total_gt)
    fpr, tpr = np.asarray(fpr), np.asarray(tpr)
    auc = float(np.trapezoid(tpr, fpr))
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(n_points, len(fpr))).astype(int))
    return {
        "fpr": [round(x, 5) for x in fpr[idx].tolist()],
        "tpr": [round(x, 5) for x in tpr[idx].tolist()],
        "auc": round(auc, 4),
        "n_pos": total_gt,
        "n_neg": n_neg,
    }
