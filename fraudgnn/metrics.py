"""Metrics for heavily imbalanced fraud scoring.

ROC-AUC is reported but not trusted much: with <1% positives every model
lands above 0.97. Average precision (area under the PR curve) and recall at
a fixed false positive rate are what an analyst team actually feels: the
FPR decides how many alerts land in the queue.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .simulate import PATTERN_NAMES


def recall_at_fpr(y, p, fpr_target):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(fpr_target, fpr, tpr))


def evaluate(y, p, pattern=None) -> dict:
    y = np.asarray(y).astype(int)
    out = {
        "ap": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "rec@0.1%fpr": recall_at_fpr(y, p, 0.001),
        "rec@1%fpr": recall_at_fpr(y, p, 0.01),
    }
    if pattern is not None:
        # per-pattern AP: that pattern's fraud vs all legit traffic
        legit = pattern == 0
        for k, name in PATTERN_NAMES.items():
            if k == 0:
                continue
            m = legit | (pattern == k)
            if (pattern[m] == k).any():
                out[f"ap_{name}"] = float(average_precision_score(pattern[m] == k, p[m]))
    return out
