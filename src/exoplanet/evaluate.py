"""Classification metrics shared by every model."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """AUC, average precision and thresholded accuracy/precision/recall.

    The paper reports AUC (0.988) and, at threshold 0.5, accuracy 0.960, precision 0.90
    and recall 0.95 on its test set, so the same quantities are computed here.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "n": int(y_true.size),
        "positives": int(y_true.sum()),
        "auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, precision: float) -> float:
    """Highest recall reachable while keeping at least ``precision`` (0 if never reached)."""
    order = np.argsort(-np.asarray(y_score))
    y = np.asarray(y_true)[order].astype(float)
    tp = np.cumsum(y)
    prec = tp / np.arange(1, y.size + 1)
    ok = prec >= precision
    return float(tp[ok].max() / y.sum()) if ok.any() and y.sum() else 0.0


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile confidence intervals for AUC and average precision.

    Resamples whole *stars* (``groups``), not TCEs, because TCEs of one star are not
    independent. Returns ``{"auc": (lo, hi), "average_precision": (lo, hi)}``.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(uniq.size)]
    rng = np.random.default_rng(seed)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, uniq.size, uniq.size)])
        y, s = y_true[idx], y_score[idx]
        if y.min() == y.max():  # a resample with a single class has no AUC
            continue
        aucs.append(roc_auc_score(y, s))
        aps.append(average_precision_score(y, s))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {
        "auc": tuple(float(v) for v in np.percentile(aucs, q)),
        "average_precision": tuple(float(v) for v in np.percentile(aps, q)),
    }
