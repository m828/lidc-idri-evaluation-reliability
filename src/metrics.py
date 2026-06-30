"""Evaluation metrics for binary classification."""

import json
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary classification metrics.

    Args:
        y_true: Ground truth labels (0 or 1).
        y_prob: Predicted probabilities.
        threshold: Classification threshold.

    Returns:
        Dictionary of metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)

    # Handle edge case where only one class is present
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auroc = float("nan")

    try:
        auprc = float(average_precision_score(y_true, y_prob))
    except ValueError:
        auprc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # Ensure cm is 2x2
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    specificity_val = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    sensitivity_val = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity_val,
        "specificity": specificity_val,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": threshold,
        "n_samples": len(y_true),
        "n_positive": int(y_true.sum()),
        "n_negative": int(len(y_true) - y_true.sum()),
        "confusion_matrix": cm.tolist(),
    }


def find_youden_threshold(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, float]:
    """Find optimal threshold using Youden's J statistic on validation set.

    Youden's J = sensitivity + specificity - 1.

    Args:
        y_true: Ground truth labels.
        y_prob: Predicted probabilities.

    Returns:
        Tuple of (best_threshold, best_youden_j).
    """
    try:
        fpr, tpr, thresholds_roc = _roc_curve(y_true, y_prob)
    except Exception:
        return 0.5, 0.0

    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)
    best_threshold = float(thresholds_roc[best_idx])
    best_j = float(youden_j[best_idx])

    return best_threshold, best_j


def _roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve manually (avoids sklearn dependency for this step)."""
    # Sort by descending probability
    desc_order = np.argsort(-y_prob)
    y_true_sorted = y_true[desc_order]
    y_prob_sorted = y_prob[desc_order]

    # Compute TPR and FPR at each threshold
    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    tpr = tps / tps[-1] if tps[-1] > 0 else np.zeros_like(tps)
    fpr = fps / fps[-1] if fps[-1] > 0 else np.zeros_like(fps)

    # Prepend (0, 0)
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])
    thresholds = np.concatenate([[np.inf], y_prob_sorted])

    return fpr, tpr, thresholds


def save_metrics_json(metrics: Dict[str, Any], path: str) -> None:
    """Save metrics dictionary to JSON.

    Args:
        metrics: Metrics dictionary.
        path: Output file path.
    """
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    cleaned = {k: convert(v) for k, v in metrics.items()}
    with open(path, "w") as f:
        json.dump(cleaned, f, indent=2)


def save_predictions_csv(
    sample_ids: list,
    patient_ids: list,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    path: str,
) -> pd.DataFrame:
    """Save predictions to CSV.

    Args:
        sample_ids: List of sample IDs.
        patient_ids: List of patient IDs.
        y_true: Ground truth labels.
        y_prob: Predicted probabilities.
        threshold: Classification threshold.
        path: Output CSV path.

    Returns:
        DataFrame with predictions.
    """
    y_pred = (y_prob >= threshold).astype(int)
    df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "patient_id": patient_ids,
            "y_true": y_true.astype(int),
            "y_prob": y_prob,
            "y_pred": y_pred,
            "threshold": threshold,
        }
    )
    df.to_csv(path, index=False)
    return df
