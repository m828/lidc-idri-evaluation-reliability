"""Evaluation helpers for binary classification and regression."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    else:
        tn = fp = fn = tp = 0
        specificity = float("nan")
        sensitivity = float("nan")

    return {
        "auroc": auroc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int(len(y_true) - y_true.sum()),
        "threshold": float(threshold),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(float)
    y_pred = np.asarray(y_pred).astype(float)
    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    eps = 1e-12
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - ss_res / (ss_tot + eps))
    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}


def calibration_curve(y_true: np.ndarray, y_prob: np.ndarray, num_bins: int = 10) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)

    eps = np.finfo(float).eps
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    idx = np.digitize(y_prob, bins, right=True) - 1
    idx = np.clip(idx, 0, num_bins - 1)

    points = []
    for b in range(num_bins):
        mask = idx == b
        count = int(mask.sum())
        if count == 0:
            points.append({"bin": b, "count": 0, "mean_confidence": float("nan"), "fraction_positive": float("nan")})
            continue
        probs = y_prob[mask]
        labels = y_true[mask]
        points.append(
            {
                "bin": b,
                "count": int(count),
                "mean_confidence": float(np.mean(probs)),
                "fraction_positive": float(np.mean(labels)),
                "bin_low": float(bins[b] + (0.0 if b > 0 else 0.0)),
                "bin_high": float(min(bins[b + 1], 1.0 - eps)),
            }
        )
    return {"num_bins": num_bins, "points": points}


def find_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    if y_true.size == 0:
        return 0.5, 0.0
    order = np.argsort(-y_prob)
    y_true_sorted = y_true[order]
    y_prob_sorted = y_prob[order]
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    tpr = tps / max(float(tps[-1]), 1.0)
    fpr = fps / max(float(fps[-1]), 1.0)
    youden = tpr - fpr
    best_idx = int(np.argmax(youden))
    return float(y_prob_sorted[best_idx]), float(youden[best_idx])
