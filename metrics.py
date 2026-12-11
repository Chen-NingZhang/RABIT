"""Evaluation metric computation helpers for RABIT."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from sklearn import metrics


def count_parameters(model) -> int:
    """Count trainable parameters in a PyTorch module."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """Compute mean and sample standard deviation (ddof=1 when n > 1)."""
    arr = np.asarray(values, dtype=np.float64)
    ddof = 1 if arr.size > 1 else 0
    return float(arr.mean()), float(arr.std(ddof=ddof))


def format_mean_std(values: Sequence[float]) -> str:
    """Format a sequence of metric values as 'mean ± std'."""
    mean, std = mean_std(values)
    return f"{mean:.4f} ± {std:.4f}"


def basic_stats(scores: Sequence[float], labels: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    """Compute thresholded accuracy and score distribution statistics."""
    scores_arr = np.asarray(scores, dtype=np.float32)
    labels_arr = np.asarray(labels, dtype=np.float32)
    pred = (scores_arr >= threshold).astype(np.float32)

    pos_scores = scores_arr[labels_arr == 1]
    neg_scores = scores_arr[labels_arr == 0]
    pos_q = np.quantile(pos_scores, [0.25, 0.5, 0.75]) if len(pos_scores) else [0.0, 0.0, 0.0]
    neg_q = np.quantile(neg_scores, [0.25, 0.5, 0.75]) if len(neg_scores) else [0.0, 0.0, 0.0]

    return {
        "acc": float(metrics.accuracy_score(labels_arr, pred)),
        "score_mean": float(scores_arr.mean()),
        "score_std": float(scores_arr.std()),
        "pos_score_mean": float(pos_scores.mean()) if len(pos_scores) else 0.0,
        "neg_score_mean": float(neg_scores.mean()) if len(neg_scores) else 0.0,
        "score_gap": float(pos_scores.mean() - neg_scores.mean()) if len(pos_scores) and len(neg_scores) else 0.0,
        "pos_q25": float(pos_q[0]),
        "pos_q50": float(pos_q[1]),
        "pos_q75": float(pos_q[2]),
        "neg_q25": float(neg_q[0]),
        "neg_q50": float(neg_q[1]),
        "neg_q75": float(neg_q[2]),
    }


def auc_stats(scores: Sequence[float], labels: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    """Compute ACC, ROC-AUC, and PR-AUC (trapezoidal integration)."""
    fpr, tpr, _ = metrics.roc_curve(labels, scores)
    precision, recall, _ = metrics.precision_recall_curve(labels, scores)
    stats = basic_stats(scores, labels, threshold)
    stats.update(
        {
            "auroc": float(metrics.auc(fpr, tpr)),
            "aupr": float(metrics.auc(recall, precision)),
        }
    )
    return stats


def pooled_metrics(fold_results: Iterable[Dict], threshold: float = 0.5) -> Dict[str, float]:
    """Compute metrics over pooled predictions across folds."""
    labels = []
    scores = []
    for item in fold_results:
        labels.extend(item["predictions"]["y_true"])
        scores.extend(item["predictions"]["y_score"])
    return auc_stats(scores, labels, threshold)
