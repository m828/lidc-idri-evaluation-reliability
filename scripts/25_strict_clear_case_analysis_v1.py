#!/usr/bin/env python3
"""Strict clear-case analysis for fair experiments (evaluation only).

This script evaluates existing fair predictions on:
1) full test set
2) strict clear-case test subset (score_mean <= 2 or >= 4)
3) ambiguous test subset (2 < score_mean < 4)

It does not modify model checkpoints, training outputs, or old experiment artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "outputs" / "experiments_fair_v1" / "manifests" / "master_cleanv1_split.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "paper_strict_v1"
DEFAULT_FIG_DIR = DEFAULT_OUT_DIR / "figures"

CLEAN_EXPERIMENTS = [
    "fair_hard_bce_cleanv1",
    "fair_soft_bce_cleanv1",
    "fair_soft_mse_cleanv1",
    "fair_multitask_cleanv1",
]

PLUS_EXPERIMENTS = [
    "fair_hard_bce_2plus",
    "fair_soft_bce_2plus",
    "fair_uncertainty_bce_2plus",
    "fair_multitask_2plus",
]


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob), 0.0, 1.0)
    if y_true.size == 0:
        return float("nan")
    if y_true.size != y_prob.size:
        return float("nan")
    if np.all(y_true == y_true[0]):
        return float("nan")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins, right=True) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    total = len(y_true)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_bin = int(mask.sum())
        if n_bin == 0:
            continue
        conf_mean = float(np.mean(y_prob[mask]))
        frac_pos = float(np.mean(y_true[mask]))
        ece += (n_bin / total) * abs(frac_pos - conf_mean)
    return float(ece)


def _metric_scores(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    include_classification: bool = True,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n_samples = len(y_true)

    if n_samples == 0:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "auprc_minus_prevalence": float("nan"),
            "auprc_lift": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "precision": float("nan"),
            "f1": float("nan"),
            "n_positive": 0,
            "n_negative": 0,
            "positive_prevalence": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "confusion_matrix": "[[0, 0], [0, 0]]",
        }

    y_true_bin = (y_true >= 0.5).astype(int)
    y_pred = (y_prob >= threshold).astype(int)
    n_positive = int(y_true_bin.sum())
    n_negative = int(len(y_true_bin) - n_positive)
    prevalence = float(n_positive / n_samples)

    try:
        auroc = float(roc_auc_score(y_true_bin, y_prob))
    except Exception:
        auroc = float("nan")

    try:
        auprc = float(average_precision_score(y_true_bin, y_prob))
    except Exception:
        auprc = float("nan")

    auprc_minus_prev = float(auprc - prevalence) if np.isfinite(auprc) else float("nan")
    auprc_lift = float(auprc / prevalence) if np.isfinite(auprc) and prevalence > 0 else float("nan")
    brier = float(np.mean((y_true_bin - y_prob) ** 2))
    ece = _expected_calibration_error(y_true_bin, y_prob)

    if not include_classification:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "auprc_minus_prevalence": float("nan"),
            "auprc_lift": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "precision": float("nan"),
            "f1": float("nan"),
            "n_positive": n_positive,
            "n_negative": n_negative,
            "positive_prevalence": prevalence,
            "brier": brier,
            "ece": ece,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "confusion_matrix": "[[0, 0], [0, 0]]",
        }

    try:
        cm = confusion_matrix(y_true_bin, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    except Exception:
        tn, fp, fn, tp = 0, 0, 0, 0

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "auprc_minus_prevalence": auprc_minus_prev,
        "auprc_lift": auprc_lift,
        "accuracy": float(accuracy_score(y_true_bin, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_bin, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(precision_score(y_true_bin, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_bin, y_pred, zero_division=0)),
        "n_positive": n_positive,
        "n_negative": n_negative,
        "positive_prevalence": prevalence,
        "brier": brier,
        "ece": ece,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": str([[int(tn), int(fp)], [int(fn), int(tp)]]),
    }


def _load_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manifest missing: {path}")

    manifest = pd.read_csv(path)
    for col in ["sample_id", "score_mean", "split"]:
        if col not in manifest.columns:
            raise ValueError(f"Manifest missing required column: {col}")

    keep = ["sample_id", "patient_id", "score_mean", "split"]
    if "label_binary_midpoint" in manifest.columns:
        keep.append("label_binary_midpoint")
    manifest = manifest[keep].copy()
    manifest["score_mean"] = pd.to_numeric(manifest["score_mean"], errors="coerce")
    return manifest


def _load_predictions(exp_dir: Path) -> pd.DataFrame:
    pred_path = exp_dir / "predictions.csv"
    if not pred_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(pred_path)
    if df.empty:
        return df

    if not {"sample_id", "split", "y_true", "y_prob"}.issubset(set(df.columns)):
        return pd.DataFrame()

    df = df.copy()
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")
    df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce")
    df = df.dropna(subset=["sample_id", "split", "y_true", "y_prob"])
    df["y_true"] = np.clip(df["y_true"].to_numpy(), 0.0, 1.0)
    df["y_prob"] = np.clip(df["y_prob"].to_numpy(), 0.0, 1.0)
    return df


def _prepare_eval_df(exp_root: Path, exp_name: str, manifest: pd.DataFrame) -> pd.DataFrame:
    exp_dir = exp_root / exp_name
    pred = _load_predictions(exp_dir)
    if pred.empty:
        return pd.DataFrame()

    merged = pred.merge(manifest[["sample_id", "score_mean", "split"]], on="sample_id", how="left", suffixes=(None, "_manifest"))
    merged = merged.dropna(subset=["score_mean"])

    merged["score_mean"] = pd.to_numeric(merged["score_mean"], errors="coerce")

    # Use predictions split as requested. manifest split is mainly for safety alignment.
    merged = merged.copy()
    score = merged["score_mean"].to_numpy(dtype=float)
    merged["is_clear_benign"] = score <= 2
    merged["is_clear_malignant"] = score >= 4
    merged["is_strict_clear"] = (merged["is_clear_benign"]) | (merged["is_clear_malignant"])
    merged["is_ambiguous"] = (score > 2) & (score < 4)
    merged["y_true_binary_strict"] = np.where(merged["is_clear_benign"], 0, np.where(merged["is_clear_malignant"], 1, np.nan))

    merged["y_true_bin_for_clear"] = pd.to_numeric(merged["y_true_binary_strict"], errors="coerce")
    merged = merged.dropna(subset=["score_mean", "y_prob"])
    return merged


def _subset_eval(df: pd.DataFrame, exp_name: str, cohort: str, subset: str) -> Dict[str, float]:
    if df.empty:
        return {}

    n = int(len(df))
    score = pd.to_numeric(df["score_mean"], errors="coerce")
    y_prob = np.clip(df["y_prob"].to_numpy(dtype=float), 0.0, 1.0)

    if subset == "full":
        y_true = df["y_true"].to_numpy(dtype=float)
        metrics = _metric_scores(y_true, y_prob, include_classification=True)
        positives = int(np.nansum(df["y_true"]))
        negatives = int(n - positives)
        return {
            "cohort": cohort,
            "experiment": exp_name,
            "subset": "full_test",
            "n_samples": n,
            "n_positive": positives,
            "n_negative": negatives,
            "positive_prevalence": float(positives / n) if n else float("nan"),
            "ambiguous_count": int(((score > 2) & (score < 4)).sum()) if n else 0,
            **metrics,
        }

    if subset == "strict":
        y_true = df["y_true_bin_for_clear"].to_numpy(dtype=float)
        mask = np.isfinite(y_true)
        y_true = y_true[mask]
        y_prob_sub = y_prob[mask]
        score_sub = score.to_numpy()[mask]
        metrics = _metric_scores(y_true, y_prob_sub, include_classification=True)
        pos = int(np.nansum(y_true))
        neg = int(len(y_true) - pos)
        return {
            "cohort": cohort,
            "experiment": exp_name,
            "subset": "strict_clear",
            "n_samples": int(len(y_true)),
            "n_positive": pos,
            "n_negative": neg,
            "positive_prevalence": float(pos / len(y_true)) if len(y_true) else float("nan"),
            "positive_prob_score_range": f"{np.nanmin(score_sub):.3f}-{np.nanmax(score_sub):.3f}" if len(y_true) else "nan",
            **metrics,
        }

    # ambiguous subset: summary only (no classification claims)
    positives = int(np.nansum(df["y_true"].to_numpy(dtype=float)))
    negatives = int(n - positives)
    prob_mean = float(np.mean(y_prob)) if n else float("nan")
    prob_std = float(np.std(y_prob, ddof=0)) if n else float("nan")
    q = np.quantile(y_prob, [0.1, 0.25, 0.5, 0.75, 0.9], method="linear") if n else np.array([np.nan] * 5)
    score_q = np.quantile(score, [0.1, 0.5, 0.9], method="linear") if n else np.array([np.nan] * 3)
    return {
            "cohort": cohort,
            "experiment": exp_name,
            "subset": "ambiguous",
            "n_samples": n,
            "n_positive": positives,
            "n_negative": negatives,
            "positive_prevalence": float(positives / n) if n else float("nan"),
            "score_mean_q10": float(score_q[0]),
            "score_mean_median": float(score_q[1]),
            "score_mean_q90": float(score_q[2]),
            "score_mean_min": float(np.nanmin(score)) if n else float("nan"),
            "score_mean_max": float(np.nanmax(score)) if n else float("nan"),
            "prob_mean": prob_mean,
            "prob_std": prob_std,
            "prob_q10": float(q[0]),
            "prob_q25": float(q[1]),
            "prob_q50": float(q[2]),
            "prob_q75": float(q[3]),
            "prob_q90": float(q[4]),
            "positive_rate_0.5": float(np.mean((y_prob >= 0.5))) if n else float("nan"),
            "ece": _expected_calibration_error(df["y_true"].to_numpy(dtype=float), y_prob),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "auprc_minus_prevalence": float("nan"),
            "auprc_lift": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "precision": float("nan"),
            "f1": float("nan"),
            "brier": float(np.mean((df["y_true"].to_numpy(dtype=float) - y_prob) ** 2)) if n else float("nan"),
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "confusion_matrix": "[[0, 0], [0, 0]]",
        }


def _safe_bootstrap_delta(y_true: np.ndarray, y_prob: np.ndarray, score_mean: np.ndarray, n_bootstrap: int = 800, seed: int = 42) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_prob = np.clip(np.asarray(y_prob), 0.0, 1.0)
    score_mean = np.asarray(score_mean)

    if len(y_true) == 0:
        return {
            "delta_auroc": float("nan"),
            "ci_auroc_low": float("nan"),
            "ci_auroc_high": float("nan"),
            "delta_f1": float("nan"),
            "ci_f1_low": float("nan"),
            "ci_f1_high": float("nan"),
        }

    n = len(y_true)
    auroc_delta = []
    f1_delta = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_t = y_true[idx]
        y_p = y_prob[idx]
        s_m = score_mean[idx]
        strict_mask = np.isfinite(s_m) & ((s_m <= 2) | (s_m >= 4))

        full_m = _metric_scores(y_t, y_p, include_classification=True)
        strict_m = _metric_scores(y_t[~np.isnan(s_m) & strict_mask], y_p[~np.isnan(s_m) & strict_mask], include_classification=True)
        if np.isfinite(full_m.get("auroc", np.nan)) and np.isfinite(strict_m.get("auroc", np.nan)):
            auroc_delta.append(float(strict_m["auroc"] - full_m["auroc"]))
        if np.isfinite(full_m.get("f1", np.nan)) and np.isfinite(strict_m.get("f1", np.nan)):
            f1_delta.append(float(strict_m["f1"] - full_m["f1"]))

    out = {
        "delta_auroc": float(np.nan),
        "ci_auroc_low": float(np.nan),
        "ci_auroc_high": float(np.nan),
        "delta_f1": float(np.nan),
        "ci_f1_low": float(np.nan),
        "ci_f1_high": float(np.nan),
    }

    if auroc_delta:
        arr = np.array(auroc_delta, dtype=float)
        out["delta_auroc"] = float(np.nanmean(arr))
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        out["ci_auroc_low"] = float(lo)
        out["ci_auroc_high"] = float(hi)

    if f1_delta:
        arr = np.array(f1_delta, dtype=float)
        out["delta_f1"] = float(np.nanmean(arr))
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        out["ci_f1_low"] = float(lo)
        out["ci_f1_high"] = float(hi)

    return out


def _run_group(
    exp_names: Sequence[str],
    manifest: pd.DataFrame,
    fair_root: Path,
    cohort: str,
) -> pd.DataFrame:
    subset_rows: List[Dict[str, float]] = []
    for exp_name in exp_names:
        exp_path = fair_root / exp_name
        if not exp_path.exists():
            continue

        # only keep experiments that have predictions
        if not (exp_path / "predictions.csv").exists():
            continue

        df = _prepare_eval_df(fair_root, exp_name, manifest)
        if df.empty:
            continue

        test_df = df[df["split"] == "test"].copy()
        if test_df.empty:
            continue

        full_row = _subset_eval(test_df, exp_name, cohort, "full")
        strict_row = _subset_eval(test_df[test_df["is_strict_clear"]], exp_name, cohort, "strict")
        amb_row = _subset_eval(test_df[test_df["is_ambiguous"]], exp_name, cohort, "ambiguous")

        if full_row:
            subset_rows.append(full_row)
        if strict_row:
            subset_rows.append(strict_row)
        if amb_row:
            subset_rows.append(amb_row)

    return pd.DataFrame(subset_rows)


def _plot_delta_curves(df: pd.DataFrame, out_fig_dir: Path) -> None:
    if df.empty:
        return

    for metric in ["auroc", "f1"]:
        sub = df[df["subset"].isin(["full_test", "strict_clear"])][["cohort", "experiment", "subset", metric]].copy()
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for cohort in sorted(sub["cohort"].unique()):
            cdf = sub[sub["cohort"] == cohort]
            if cdf.empty:
                continue
            rows = cdf.pivot(index="experiment", columns="subset", values=metric)
            if "full_test" not in rows.columns or "strict_clear" not in rows.columns:
                continue
            x = np.arange(len(rows.index))
            width = 0.35
            ax.bar(x - width / 2, rows["full_test"].to_numpy(), width=width, label=f"{cohort} full")
            ax.bar(x + width / 2, rows["strict_clear"].to_numpy(), width=width, label=f"{cohort} strict")
            ax.set_xticks(x)
            ax.set_xticklabels(rows.index, rotation=25, ha="right")
            ax.set_ylim(0, 1)
            ax.set_ylabel(metric.upper())
            ax.set_title(f"strict_vs_full_{metric}")
            ax.legend()
            ax.grid(alpha=0.3)
        out_fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig_dir / f"strict_vs_full_{metric}.png", dpi=180)
        fig.savefig(out_fig_dir / f"strict_vs_full_{metric}.pdf", dpi=180)
        plt.close(fig)


def _plot_ambiguous_histogram(all_rows: pd.DataFrame, out_fig_dir: Path) -> None:
    if all_rows.empty:
        return
    amb = all_rows[all_rows["subset"] == "ambiguous"].copy()
    if amb.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(amb))
    q10 = amb["prob_q10"].to_numpy(float)
    q50 = amb["prob_q50"].to_numpy(float)
    q90 = amb["prob_q90"].to_numpy(float)

    yerr_lower = np.clip(q50 - q10, 0.0, 1.0)
    yerr_upper = np.clip(q90 - q50, 0.0, 1.0)

    labels = [f"{r.cohort}:{r.experiment}" for r in amb.itertuples()]
    ax.errorbar(x, q50, yerr=[yerr_lower, yerr_upper], fmt="o", capsize=5)
    ax.scatter(x, amb["prob_mean"].to_numpy(float), marker="x", label="mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Predicted probability")
    ax.set_title("Ambiguous subset probability summary")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    out_fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig_dir / "ambiguous_probability_histogram.png", dpi=180)
    fig.savefig(out_fig_dir / "ambiguous_probability_histogram.pdf", dpi=180)
    plt.close(fig)


def _write_report(
    out_dir: Path,
    clean_df: pd.DataFrame,
    plus_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    manifest_clean: pd.DataFrame,
    manifest_plus: pd.DataFrame,
) -> None:
    lines = [
        "# Strict clear-case evaluation report",
        "",
        "## Setup",
        "- strict clear-case: score_mean <= 2 or score_mean >= 4",
        "- ambiguous: 2 < score_mean < 4",
        "- evaluation scope: test split only",
        "",
    ]

    def _subset_count_text(df: pd.DataFrame, cohort_name: str) -> List[str]:
        out = [f"### {cohort_name}"]
        test_df = df[df["subset"] == "full_test"] if not df.empty else pd.DataFrame()
        strict_df = df[df["subset"] == "strict_clear"] if not df.empty else pd.DataFrame()
        amb_df = df[df["subset"] == "ambiguous"] if not df.empty else pd.DataFrame()
        for cname, row_df in (("full", test_df), ("strict", strict_df), ("ambiguous", amb_df)):
            if row_df.empty:
                out.append(f"- {cname}: 0")
            else:
                out.append(f"- {cname}: total={int(row_df['n_samples'].sum())}")
        return out

    lines.extend(_subset_count_text(clean_df, "clean_v1"))
    lines.extend(_subset_count_text(plus_df, "2+ reader"))

    if not clean_df.empty:
        full = clean_df[clean_df["subset"] == "full_test"].copy()
        strict = clean_df[clean_df["subset"] == "strict_clear"].copy()
        if not full.empty and not strict.empty:
            best_clean_full = full.sort_values("auroc", ascending=False).iloc[0]
            best_clean_strict = strict.sort_values("auroc", ascending=False).iloc[0]
            lines.append(
                f"- clean_v1 best AUROC full: {best_clean_full['experiment']}={float(best_clean_full['auroc']):.6f}; "
                f"strict: {best_clean_strict['experiment']}={float(best_clean_strict['auroc']):.6f}"
            )
            lines.append(
                f"- clean_v1 best strict F1: {strict.sort_values('f1', ascending=False).iloc[0]['experiment']}="
                f"{float(strict.sort_values('f1', ascending=False).iloc[0]['f1']):.6f}"
            )

    if not plus_df.empty:
        full = plus_df[plus_df["subset"] == "full_test"].copy()
        strict = plus_df[plus_df["subset"] == "strict_clear"].copy()
        if not full.empty and not strict.empty:
            best_plus_full = full.sort_values("auroc", ascending=False).iloc[0]
            best_plus_strict = strict.sort_values("auroc", ascending=False).iloc[0]
            lines.append(
                f"- 2+ reader best AUROC full: {best_plus_full['experiment']}={float(best_plus_full['auroc']):.6f}; "
                f"strict: {best_plus_strict['experiment']}={float(best_plus_strict['auroc']):.6f}"
            )
            lines.append(
                f"- 2+ reader best strict F1: {strict.sort_values('f1', ascending=False).iloc[0]['experiment']}="
                f"{float(strict.sort_values('f1', ascending=False).iloc[0]['f1']):.6f}"
            )

    lines.extend(["", "## full-vs-strict deltas", f"- generated rows: {len(delta_df)}"])

    if not delta_df.empty:
        for row in delta_df.sort_values(["cohort", "delta_auroc"], ascending=[True, False]).itertuples():
            lines.append(
                f"- {row.cohort}::{row.experiment}: "
                f"delta_auroc={row.delta_auroc:.4f} ({row.ci_delta_auroc_low:.4f}, {row.ci_delta_auroc_high:.4f}), "
                f"delta_f1={row.delta_f1:.4f} ({row.ci_delta_f1_low:.4f}, {row.ci_delta_f1_high:.4f})"
            )

    # prevalence and counts from manifest test split if available
    test_clean = manifest_clean[manifest_clean["split"] == "test"]
    strict_clean = test_clean[(test_clean["score_mean"] <= 2) | (test_clean["score_mean"] >= 4)]
    amb_clean = test_clean[(test_clean["score_mean"] > 2) & (test_clean["score_mean"] < 4)]

    lines.extend(["", "## Dataset counts", f"- clean_v1 test total={len(test_clean)}", f"- clean_v1 strict clear={len(strict_clean)}", f"- clean_v1 ambiguous={len(amb_clean)}"])

    if not manifest_plus.empty:
        test_plus = manifest_plus[manifest_plus["split"] == "test"]
        strict_plus = test_plus[(test_plus["score_mean"] <= 2) | (test_plus["score_mean"] >= 4)]
        amb_plus = test_plus[(test_plus["score_mean"] > 2) & (test_plus["score_mean"] < 4)]
        lines.extend([
            f"- 2+ reader test total={len(test_plus)}",
            f"- 2+ reader strict clear={len(strict_plus)}",
            f"- 2+ reader ambiguous={len(amb_plus)}",
        ])

    (out_dir / "STRICT_SUBSET_EVALUATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manuscript_text(out_dir: Path) -> None:
    text = """## Clear-case sensitivity analysis (strict score filtering)

A strict clear-case sensitivity analysis was added as a supplementary experiment, using only cases with consensus score means in clearly benign or clearly malignant regions (score_mean <= 2 or >= 4), and reporting ambiguous cases (2 < score_mean < 4) separately.

This filtering is a common sensitivity design in LIDC malignancy studies to estimate model behavior under reduced label ambiguity.

Performance should be interpreted against the inclusion condition because a notable fraction of cases are uncertain in the 2<score<4 range; excluding these cases may materially change observed accuracy/Discrimination.

If clear-case metrics improve while ambiguous-case uncertainty remains high or unstable, this supports the interpretation that label ambiguity contributes materially to apparent performance.

No causality claim is made from this post-hoc filter; this section should be presented as an ambiguity-sensitivity robustness analysis.
"""
    (out_dir / "strict_subset_text_for_manuscript.md").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strict clear-case post-hoc analysis on fair predictions")
    parser.add_argument("--fair-root", type=Path, default=PROJECT_ROOT / "outputs" / "experiments_fair_v1")
    parser.add_argument("--manifest-clean", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--manifest-plus", type=Path, default=(PROJECT_ROOT / "outputs" / "experiments_fair_v1" / "manifests" / "master_2plus_reader_split.csv"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    manifest_clean = _load_manifest(args.manifest_clean)

    if args.manifest_plus.exists():
        manifest_plus = _load_manifest(args.manifest_plus)
    else:
        manifest_plus = manifest_clean.copy()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_subset_df = _run_group(CLEAN_EXPERIMENTS, manifest_clean, args.fair_root, "cleanv1")
    plus_subset_df = _run_group(PLUS_EXPERIMENTS, manifest_plus, args.fair_root, "2plus")

    clean_subset_df.to_csv(out_dir / "strict_subset_eval_cleanv1.csv", index=False)
    plus_subset_df.to_csv(out_dir / "strict_subset_eval_2plus.csv", index=False)

    # ambiguous summary extracted from subset rows
    amb_rows = pd.concat(
        [
            clean_subset_df[clean_subset_df["subset"] == "ambiguous"],
            plus_subset_df[plus_subset_df["subset"] == "ambiguous"],
        ],
        ignore_index=True,
    )
    if not amb_rows.empty:
        amb_rows.to_csv(out_dir / "ambiguous_subset_probability_summary.csv", index=False)
    else:
        pd.DataFrame().to_csv(out_dir / "ambiguous_subset_probability_summary.csv", index=False)

    # delta table
    delta_rows = []
    for df in (clean_subset_df, plus_subset_df):
        if df.empty:
            continue
        cohorts = sorted(df["cohort"].unique())
        for cohort in cohorts:
            cdf = df[df["cohort"] == cohort]
            for exp in sorted(cdf["experiment"].unique()):
                em = cdf[cdf["experiment"] == exp]
                full = em[em["subset"] == "full_test"]
                strict = em[em["subset"] == "strict_clear"]
                amb = em[em["subset"] == "ambiguous"]
                if full.empty or strict.empty:
                    continue

                full_row = full.iloc[0]
                strict_row = strict.iloc[0]

                # collect bootstrap deltas on this experiment's test predictions
                pred_df = _load_predictions(args.fair_root / exp)
                manifest_ref = manifest_clean if cohort == "cleanv1" else manifest_plus
                p = _prepare_eval_df(args.fair_root, exp, manifest_ref)
                p_test = p[p["split"] == "test"].copy()
                boot = _safe_bootstrap_delta(
                    y_true=p_test["y_true"].to_numpy(dtype=float),
                    y_prob=p_test["y_prob"].to_numpy(dtype=float),
                    score_mean=p_test["score_mean"].to_numpy(dtype=float),
                )

                delta_rows.append(
                    {
                        "cohort": cohort,
                        "experiment": exp,
                        "n_full": int(full_row["n_samples"]),
                        "n_strict": int(strict_row["n_samples"]),
                        "full_auroc": float(full_row["auroc"]),
                        "strict_auroc": float(strict_row["auroc"]),
                        "delta_auroc": float(strict_row["auroc"] - full_row["auroc"]),
                        "ci_delta_auroc_low": boot.get("ci_auroc_low", float("nan")),
                        "ci_delta_auroc_high": boot.get("ci_auroc_high", float("nan")),
                        "full_f1": float(full_row["f1"]),
                        "strict_f1": float(strict_row["f1"]),
                        "delta_f1": float(strict_row["f1"] - full_row["f1"]),
                        "ci_delta_f1_low": boot.get("ci_f1_low", float("nan")),
                        "ci_delta_f1_high": boot.get("ci_f1_high", float("nan")),
                        "ambiguous_n": int(amb["n_samples"].iloc[0]) if not amb.empty else 0,
                    }
                )

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out_dir / "strict_vs_full_delta.csv", index=False)

    _plot_delta_curves(clean_subset_df, fig_dir)
    _plot_delta_curves(plus_subset_df, fig_dir)
    _plot_ambiguous_histogram(amb_rows, fig_dir)

    _write_report(out_dir, clean_subset_df, plus_subset_df, delta_df, manifest_clean, manifest_plus)
    _write_manuscript_text(out_dir)


if __name__ == "__main__":
    main()
