#!/usr/bin/env python3
"""Perform threshold sweeps on existing predictions only (no training)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, precision_recall_curve, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "paper_fair_v1"
DEFAULT_FIG_DIR = DEFAULT_OUT_DIR / "threshold_analysis"
BASELINE_DIRS = [
    PROJECT_ROOT / "outputs" / "experiments" / "baseline",
    PROJECT_ROOT / "outputs" / "experiments" / "expanded",
    PROJECT_ROOT / "outputs" / "experiments" / "soft",
    PROJECT_ROOT / "outputs" / "experiments" / "uncertainty",
]
FAIR_ROOT = PROJECT_ROOT / "outputs" / "experiments_fair_v1"


def _metric_scores(y_true, y_prob, threshold):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.size == 0:
        return {k: float("nan") for k in [
            "auroc","auprc","accuracy","precision","recall","f1","sensitivity","specificity","positive_rate","n_samples","n_positive","n_negative"
        ]}
    y_pred = (y_prob >= threshold).astype(int)
    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = float("nan")
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    try:
        auprc = float(np.trapz(precision[::-1], recall[::-1]))
    except Exception:
        auprc = float("nan")
    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    except Exception:
        tn = fp = fn = tp = 0
    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
        "positive_rate": float(y_pred.mean()) if len(y_pred) else float("nan"),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
    }


def _collect_prediction_dirs(root: Path) -> List[Tuple[str, Path]]:
    out = []
    if not root.exists():
        return out
    for cfg in sorted(root.iterdir()):
        if cfg.is_dir():
            pred = cfg / "predictions.csv"
            if pred.exists():
                out.append((cfg.name, pred.parent))
        elif cfg.is_file() and cfg.name == "predictions.csv":
            # Some experiment folders may be directly flat.
            out.append((root.name, root))
            break
    return out


def _collect_all_experiments(fair_root: Path) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    for base in BASELINE_DIRS:
        if base.exists():
            for name, p in _collect_prediction_dirs(base):
                if (p / "predictions.csv").exists():
                    items.append((f"baseline::{name}" if base.name in {"baseline","expanded","soft","uncertainty"} else name, p))
    # fair_v1 may keep direct experiment directories.
    if fair_root.exists():
        for item in sorted(fair_root.iterdir()):
            if not item.is_dir():
                continue
            if (item / "predictions.csv").exists() and (item / "config.json").exists():
                items.append((f"fair::{item.name}", item))
    return items


def _load_predictions(exp_dir: Path) -> pd.DataFrame:
    pred_path = exp_dir / "predictions.csv"
    df = pd.read_csv(pred_path)
    if df.empty:
        return df
    if "y_prob" not in df.columns or "y_true" not in df.columns:
        return pd.DataFrame()
    df["y_true_bin"] = (pd.to_numeric(df["y_true"], errors="coerce").fillna(0).astype(float) >= 0.5).astype(int)
    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce").astype(float)
    return df


def _unique_threshold_grid(y_prob: np.ndarray, steps: int = 201) -> np.ndarray:
    probs = pd.Series(y_prob).dropna().to_numpy()
    if len(probs) == 0:
        return np.array([0.0, 0.5, 1.0], dtype=float)
    quantiles = np.quantile(probs, np.linspace(0, 1, num=min(steps, len(probs))))
    grid = np.unique(np.concatenate(([0.0, 1.0], quantiles)))
    return np.clip(grid, 0.0, 1.0)


def _validate_thresholds(rows: List[Dict], out_path: Path) -> None:
    if not rows:
        pd.DataFrame().to_csv(out_path, index=False)
    else:
        pd.DataFrame(rows).to_csv(out_path, index=False)


def _build_sweep_for_split(df: pd.DataFrame, experiment: str, split_name: str) -> List[Dict]:
    sub = df[df["split"] == split_name].copy()
    if sub.empty:
        return []
    threshold_grid = _unique_threshold_grid(sub["y_prob"].to_numpy())
    rows = []
    for th in threshold_grid:
        metrics = _metric_scores(sub["y_true_bin"].to_numpy(), sub["y_prob"].to_numpy(), float(th))
        rows.append(
            {
                "experiment": experiment,
                "split": split_name,
                "threshold": float(th),
                **metrics,
            }
        )
    return rows


def _find_high_threshold_points(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    val = df[df["split"] == "val"].copy()
    if val.empty:
        return pd.DataFrame()
    # keep operating points with strong precision and decent recall for conservative usage
    selected = val[(val["precision"] >= 0.6) & (val["sensitivity"] >= 0.2)].copy()
    if selected.empty:
        # fallback to top F1 points
        selected = val.sort_values("f1", ascending=False).head(10)
    selected = selected.sort_values("threshold", ascending=False).head(20)
    return selected[
        ["experiment", "split", "threshold", "auroc", "auprc", "accuracy", "precision", "recall", "f1", "sensitivity", "specificity", "positive_rate", "n_samples"]
    ]


def _build_validation_thresholds(threshold_rows: List[Dict]) -> pd.DataFrame:
    all_rows = pd.DataFrame(threshold_rows)
    if all_rows.empty:
        return pd.DataFrame()
    val = all_rows[all_rows["split"] == "val"]
    if val.empty:
        return pd.DataFrame()
    best = []
    for exp, sub in val.groupby("experiment"):
        sub = sub.copy()
        idx = sub["f1"].idxmax()
        row = sub.loc[idx].to_dict()
        row.update(
            {
                "selected_threshold": float(row["threshold"]),
                "selected_reason": "max_f1_on_val",
            }
        )
        best.append(row)
    return pd.DataFrame(best)


def _plot_curves(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        return
    test_df = df[df["split"] == "test"]
    if test_df.empty:
        return

    # Sensitivity curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for exp, sub in test_df.groupby("experiment"):
        sub = sub.sort_values("threshold")
        ax.plot(sub["threshold"], sub["sensitivity"], label=exp, alpha=0.8)
    ax.set_title("Threshold vs sensitivity (test split)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Sensitivity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_sensitivity_curves.png", dpi=160)
    plt.close(fig)

    # F1 curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for exp, sub in test_df.groupby("experiment"):
        sub = sub.sort_values("threshold")
        ax.plot(sub["threshold"], sub["f1"], label=exp, alpha=0.8)
    ax.set_title("Threshold vs F1 (test split)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_f1_curves.png", dpi=160)
    plt.close(fig)

    # Positive prediction rate curves
    fig, ax = plt.subplots(figsize=(10, 6))
    for exp, sub in test_df.groupby("experiment"):
        sub = sub.sort_values("threshold")
        ax.plot(sub["threshold"], sub["positive_rate"], label=exp, alpha=0.8)
    ax.set_title("Threshold vs positive prediction rate (test split)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Positive rate")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "positive_prediction_rate_curves.png", dpi=160)
    plt.close(fig)


def _plot_probability_histogram(pred_dfs: List[pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not pred_dfs:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    for df in pred_dfs:
        if df.empty:
            continue
        df = df.copy()
        for y, label in ((0, "negative"), (1, "positive")):
            probs = df.loc[df["y_true_bin"] == y, "y_prob"]
            if probs.empty:
                continue
            ax.hist(probs.to_numpy(), bins=40, alpha=0.35, density=True, label=f"{df['experiment'].iloc[0]}_{label}", histtype="step", linewidth=1.2)
    ax.set_title("Predicted probability by true class")
    ax.set_xlabel("y_prob")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "probability_histograms_by_class.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run threshold sweep from existing predictions")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--baseline-root", type=Path, default=PROJECT_ROOT / "outputs" / "experiments")
    parser.add_argument("--fair-root", type=Path, default=FAIR_ROOT)
    parser.add_argument("--steps", type=int, default=201, help="Number of quantile thresholds per experiment")
    args = parser.parse_args()

    sweep_out = args.output_dir / "threshold_analysis"
    sweep_out.mkdir(parents=True, exist_ok=True)

    experiments = []
    for base in BASELINE_DIRS:
        if base.exists():
            # legacy layout may place predictions directly in the same directory
            if (base / "predictions.csv").exists():
                experiments.append((base.name, base))
            else:
                experiments.extend(_collect_prediction_dirs(base))

    if args.fair_root.exists():
        experiments.extend(_collect_prediction_dirs(args.fair_root / ""))
        for item in sorted(args.fair_root.iterdir()):
            if item.is_dir() and (item / "predictions.csv").exists():
                experiments.append((f"fair::{item.name}", item))

    rows: List[Dict] = []
    prediction_frames = []
    for name, exp_dir in experiments:
        df = _load_predictions(exp_dir)
        if df.empty:
            continue
        df["experiment"] = name
        prediction_frames.append(df)

        for split_name in ("train", "val", "test"):
            rows.extend(_build_sweep_for_split(df, name, split_name))

    threshold_csv = args.output_dir / "threshold_analysis" / "threshold_sweep_full.csv"
    _validate_thresholds(rows, threshold_csv)
    full_df = pd.DataFrame(rows)

    val_sel = _build_validation_thresholds(rows)
    val_sel_path = args.output_dir / "threshold_analysis" / "validation_selected_thresholds.csv"
    val_sel.to_csv(val_sel_path, index=False)

    high_points = _find_high_threshold_points(full_df)
    high_points.to_csv(args.output_dir / "threshold_analysis" / "high_threshold_operating_points.csv", index=False)

    _plot_curves(full_df, sweep_out)
    _plot_probability_histogram(prediction_frames, sweep_out)

    # textual outputs
    sweep_df = full_df
    rpt = [
        "# Threshold sweep report",
        "",
        f"- Baseline experiments searched: {len(BASELINE_DIRS)}",
        f"- Fair_v1 experiments searched: {len([p for _, p in experiments if str(p).startswith(str(args.fair_root))])}",
        f"- Total candidate prediction files: {len(prediction_frames)}",
        "",
    ]
    if not full_df.empty:
        rpt.append("## Sweep counts")
        rpt.append(f"- Total sweep rows: {len(full_df)}")
        rpt.append(f"- Test split rows: {int((full_df['split'] == 'test').sum())}")
    (args.output_dir / "THRESHOLD_SWEEP_REPORT.md").write_text("\n".join(rpt) + "\n", encoding="utf-8")

    manuscript_lines = [
        "## Threshold sweep snapshot",
        "",
        f"- Threshold grid size (per experiment/split): up to {args.steps} quantile points.",
        f"- Total sweep records generated: {len(full_df)}.",
        f"- Validation-selected threshold rows: {len(val_sel)}.",
    ]
    if not high_points.empty:
        top = high_points.sort_values("f1", ascending=False).head(5)
        manuscript_lines.append("")
        manuscript_lines.append("Top conservative operating points by F1 (validation):")
        manuscript_lines.append(top.to_csv(index=False).strip())
    manuscript_text = "\n".join(manuscript_lines) + "\n"
    (args.output_dir / "threshold_sweep_text_for_manuscript.md").write_text(manuscript_text, encoding="utf-8")


if __name__ == "__main__":
    main()
