#!/usr/bin/env python3
"""Analyze completed fair experiment outputs (no training required)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_DIR = PROJECT_ROOT / "outputs" / "experiments_fair_v1"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "paper_fair_v1"


def _metric_scores(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= float(threshold)).astype(int)

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = float("nan")

    try:
        precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_prob)
        auprc = float(np.trapz(precision_arr, recall_arr))
    except Exception:
        auprc = float("nan")

    try:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        tn, fp, fn, tp = cm if cm.size == 4 else (0, 0, 0, 0)
    except Exception:
        tn = fp = fn = tp = 0

    sensitivity = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def _balanced_sample(df: pd.DataFrame, rng: np.random.Generator, seed: int = 42) -> pd.DataFrame:
    y = df["y_true_bin"]
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    n_bal = min(n_pos, n_neg)
    if n_bal == 0:
        return df.head(0).copy()
    pos_idx = rng.choice(np.where(y == 1)[0], size=n_bal, replace=False)
    neg_idx = rng.choice(np.where(y == 0)[0], size=n_bal, replace=False)
    selected = np.sort(np.concatenate([pos_idx, neg_idx]))
    return df.iloc[selected].reset_index(drop=True)


def _load_experiment_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    out = []
    for item in sorted(root.iterdir()):
        if item.is_dir():
            pred = item / "predictions.csv"
            conf = item / "config.json"
            if pred.exists() and conf.exists():
                out.append(item)
    return out


def _prepare_prediction_df(exp_dir: Path) -> pd.DataFrame:
    conf = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    pred_path = exp_dir / "predictions.csv"
    df = pd.read_csv(pred_path)
    if "split" not in df.columns:
        raise ValueError(f"Missing split column in {pred_path}")
    for col in ("y_true", "y_prob", "sample_id", "patient_id", "threshold"):
        if col not in df.columns:
            raise ValueError(f"Missing {col} in {pred_path}")

    out = df.copy()
    out["y_true_bin"] = (pd.to_numeric(out["y_true"], errors="coerce").fillna(0).astype(float) >= 0.5).astype(int)
    out["y_prob"] = pd.to_numeric(out["y_prob"], errors="coerce").astype(float)
    out["threshold_col"] = pd.to_numeric(out["threshold"], errors="coerce").fillna(0.5)
    out["experiment"] = exp_dir.name
    out["task"] = conf.get("task", "classification")
    return out


def _load_manifest_for_dir(exp_dir: Path) -> pd.DataFrame:
    conf = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    manifest_path = conf.get("dataset_config", {}).get("manifest_path", "")
    if not manifest_path:
        return pd.DataFrame()
    manifest_p = Path(manifest_path)
    if not manifest_p.exists():
        return pd.DataFrame()
    manifest = pd.read_csv(manifest_p)
    keep_cols = [c for c in ["sample_id", "patient_id", "num_reader_annotations", "label_binary_midpoint"] if c in manifest.columns]
    if len(keep_cols) == 0:
        return pd.DataFrame()
    return manifest[keep_cols].copy()


def _build_main_results(exp_dfs: List[pd.DataFrame], cohort_name: str, out_dir: Path) -> pd.DataFrame:
    rows = []
    for df in exp_dfs:
        test_df = df[df["split"] == "test"].copy()
        if test_df.empty:
            continue
        threshold = float(np.nanmedian(test_df["threshold_col"])) if len(test_df) else 0.5
        metrics = _metric_scores(test_df["y_true_bin"].to_numpy(), test_df["y_prob"].to_numpy(), threshold)
        rows.append({
            "cohort": cohort_name,
            "experiment": df["experiment"].iloc[0],
            "task": df["task"].iloc[0],
            "split": "test",
            "decision_threshold": threshold,
            **metrics,
        })
    out_df = pd.DataFrame(rows).sort_values(["cohort", "experiment"]).reset_index(drop=True)
    out_df.to_csv(out_dir / f"fair_main_results_{cohort_name}.csv", index=False)
    return out_df


def _build_balanced_results(exp_dfs: List[pd.DataFrame], cohort_name: str, out_dir: Path) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for df in exp_dfs:
        test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
        if test_df.empty:
            continue
        threshold = float(np.nanmedian(test_df["threshold_col"]))
        balanced = _balanced_sample(test_df, rng=rng, seed=42)
        if balanced.empty:
            metrics = {k: float("nan") for k in ["auroc", "auprc", "accuracy", "sensitivity", "specificity", "precision", "recall", "f1", "n_samples", "n_positive", "n_negative", "tp", "tn", "fp", "fn"]}
        else:
            metrics = _metric_scores(balanced["y_true_bin"].to_numpy(), balanced["y_prob"].to_numpy(), threshold)
        rows.append({
            "cohort": cohort_name,
            "experiment": df["experiment"].iloc[0],
            "task": df["task"].iloc[0],
            "split": "test_balanced",
            "decision_threshold": threshold,
            **metrics,
        })
    out_df = pd.DataFrame(rows).sort_values(["cohort", "experiment"]).reset_index(drop=True)
    out_df.to_csv(out_dir / f"balanced_test_results_{cohort_name}.csv", index=False)
    return out_df


def _bootstrap_pair(df_a: pd.DataFrame, df_b: pd.DataFrame, metric_name: str, n_bootstrap: int = 800) -> Dict[str, float]:
    rng = np.random.default_rng(42)
    merged = pd.merge(
        df_a[["sample_id", "y_true_bin", "y_prob"]],
        df_b[["sample_id", "y_true_bin", "y_prob"]],
        on="sample_id",
        suffixes=("_a", "_b"),
    )
    if merged.empty:
        return {"n_samples": 0, "metric_mean_a": float("nan"), "metric_mean_b": float("nan"), "delta_mean": float("nan"), "delta_ci_low": float("nan"), "delta_ci_high": float("nan")}

    y_true = merged["y_true_bin_a"].to_numpy().astype(int)
    y_prob_a = merged["y_prob_a"].to_numpy().astype(float)
    y_prob_b = merged["y_prob_b"].to_numpy().astype(float)

    n = len(merged)
    deltas = []
    metric_a = []
    metric_b = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        sample = merged.iloc[idx]
        m_a = _metric_scores(sample["y_true_bin_a"].to_numpy().astype(int), sample["y_prob_a"].to_numpy(), 0.5)
        m_b = _metric_scores(sample["y_true_bin_b"].to_numpy().astype(int), sample["y_prob_b"].to_numpy(), 0.5)
        metric_a.append(float(m_a.get(metric_name, np.nan)))
        metric_b.append(float(m_b.get(metric_name, np.nan)))

    metric_a = np.asarray(metric_a, dtype=float)
    metric_b = np.asarray(metric_b, dtype=float)
    metric_a = metric_a[np.isfinite(metric_a)]
    metric_b = metric_b[np.isfinite(metric_b)]
    if metric_a.size == 0 or metric_b.size == 0:
        return {"n_samples": int(len(merged)), "metric_mean_a": float("nan"), "metric_mean_b": float("nan"), "delta_mean": float("nan"), "delta_ci_low": float("nan"), "delta_ci_high": float("nan")}

    m = min(len(metric_a), len(metric_b))
    metric_a = metric_a[:m]
    metric_b = metric_b[:m]
    delta = metric_a - metric_b
    lo, hi = np.nanpercentile(delta, [2.5, 97.5]).tolist()
    return {
        "n_samples": int(len(merged)),
        "metric_mean_a": float(np.nanmean(metric_a)),
        "metric_mean_b": float(np.nanmean(metric_b)),
        "delta_mean": float(np.nanmean(delta)),
        "delta_ci_low": float(lo),
        "delta_ci_high": float(hi),
    }


def _build_paired_bootstrap(exp_dfs: List[pd.DataFrame], cohort_name: str, out_dir: Path) -> pd.DataFrame:
    test_map = {df["experiment"].iloc[0]: df[df["split"] == "test"].copy() for df in exp_dfs}
    names = sorted(test_map.keys())
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for metric in ["auroc", "f1", "accuracy"]:
                stats = _bootstrap_pair(test_map[a], test_map[b], metric_name=metric)
                rows.append({"cohort": cohort_name, "experiment_a": a, "experiment_b": b, "metric": metric, **stats})
    out_df = pd.DataFrame(rows).sort_values(["cohort", "metric", "experiment_a", "experiment_b"]).reset_index(drop=True)
    out_df.to_csv(out_dir / f"paired_bootstrap_{cohort_name}.csv", index=False)
    return out_df


def _build_subgroup_analysis(exp_dfs: List[pd.DataFrame], cohort_name: str, out_dir: Path) -> pd.DataFrame:
    rows = []
    for df in exp_dfs:
        exp_name = df["experiment"].iloc[0]
        exp_dir = DEFAULT_BASE_DIR / exp_name
        manifest = _load_manifest_for_dir(exp_dir)
        merged = df
        if not manifest.empty:
            merged = merged.merge(manifest, on=["sample_id", "patient_id"], how="left")

        if "num_reader_annotations" in merged.columns:
            merged["num_reader_annotations"] = pd.to_numeric(merged["num_reader_annotations"], errors="coerce")
            merged["reader_group"] = pd.cut(
                merged["num_reader_annotations"],
                bins=[-np.inf, 1, 2, 3, np.inf],
                labels=["1-or-less", "2", "3", "4-plus"],
            ).astype(str)
        else:
            merged["reader_group"] = "all"

        test_df = merged[merged["split"] == "test"].copy()
        if test_df.empty:
            continue

        threshold = float(np.nanmedian(test_df["threshold_col"]))
        for group, sub in test_df.groupby("reader_group"):
            if len(sub) == 0:
                continue
            metrics = _metric_scores(sub["y_true_bin"].to_numpy(), sub["y_prob"].to_numpy(), threshold)
            rows.append({
                "cohort": cohort_name,
                "experiment": exp_name,
                "task": sub["task"].iloc[0],
                "subgroup": group,
                "n_samples": int(len(sub)),
                "n_patients": int(sub["patient_id"].nunique()),
                **metrics,
            })

    out_df = pd.DataFrame(rows).sort_values(["cohort", "experiment", "subgroup"]).reset_index(drop=True)
    out_df.to_csv(out_dir / f"subgroup_results_{cohort_name}.csv", index=False)
    return out_df


def _run_for_root(exp_dfs: List[pd.DataFrame], out_dir: Path, prefix: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not exp_dfs:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_main = _build_main_results(exp_dfs, prefix, out_dir)
    out_balanced = _build_balanced_results(exp_dfs, prefix, out_dir)
    out_boot = _build_paired_bootstrap(exp_dfs, prefix, out_dir)
    out_sub = _build_subgroup_analysis(exp_dfs, prefix, out_dir)
    return out_main, out_balanced, out_boot, out_sub


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed fair experiments.")
    parser.add_argument("--fair-root", type=Path, default=DEFAULT_BASE_DIR, help="Path to outputs/experiments_fair_v1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_dfs: List[pd.DataFrame] = []
    plus_dfs: List[pd.DataFrame] = []

    for exp_dir in _load_experiment_dirs(args.fair_root):
        try:
            conf = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
            manifest_path = conf.get("dataset_config", {}).get("manifest_path", "")
            exp_df = _prepare_prediction_df(exp_dir)
            name = exp_dir.name
            if "2plus" in name or "2plus" in manifest_path:
                plus_dfs.append(exp_df)
            else:
                clean_dfs.append(exp_df)
        except Exception:
            continue

    clean_main, clean_bal, clean_boot, clean_sub = _run_for_root(clean_dfs, out_dir, "cleanv1")
    plus_main, plus_bal, plus_boot, plus_sub = _run_for_root(plus_dfs, out_dir, "2plus")

    lines = [
        "# FAIR analysis report",
        f"- fair root: {args.fair_root}",
        f"- n_clean_experiments: {len(clean_dfs)}",
        f"- n_2plus_experiments: {len(plus_dfs)}",
        "",
        f"- clean_v1 main rows: {len(clean_main)}",
        f"- clean_v1 balanced rows: {len(clean_bal)}",
        f"- clean_v1 bootstrap rows: {len(clean_boot)}",
        f"- clean_v1 subgroup rows: {len(clean_sub)}",
        f"- 2+ reader main rows: {len(plus_main)}",
        f"- 2+ reader balanced rows: {len(plus_bal)}",
        f"- 2+ reader bootstrap rows: {len(plus_boot)}",
        f"- 2+ reader subgroup rows: {len(plus_sub)}",
    ]
    (out_dir / "FAIR_EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
