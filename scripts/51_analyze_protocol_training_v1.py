#!/usr/bin/env python3
"""Analyze protocol-specific Stage B training results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "outputs/experiments_protocol_v1"
PAPER_DIR = ROOT / "outputs/paper_protocol_v1"
PLAN_PATH = EXP_ROOT / "manifests/protocol_training_plan.csv"
STAGE_A_PATH = PAPER_DIR / "protocol_eval_results.csv"
BOOT_N = 1000
SEED = 42

NEW_EXPERIMENTS = {
    "protocol_hard_bce_strict_clear": "strict_clear",
    "protocol_hard_bce_high_agreement_clear": "clear_high_agreement",
    "protocol_hard_bce_high_reader_clear": "clear_high_reader_count",
    "protocol_multitask_high_agreement_clear": "clear_high_agreement",
}

EXISTING_RUNS = {
    "original baseline hard-label": ROOT / "outputs/experiments/baseline/baseline",
    "fair hard-BCE primary paired benchmark": ROOT / "outputs/experiments_fair_v1/fair_hard_bce_cleanv1",
    "fair multitask primary paired benchmark": ROOT / "outputs/experiments_fair_v1/fair_multitask_cleanv1",
    "strict hard-BCE existing training": ROOT / "outputs/experiments_strict_v1/strict_hard_bce_cleanv1",
}


def _sigmoid_if_needed(arr: Iterable[float]) -> np.ndarray:
    out = np.asarray(arr, dtype=float).reshape(-1)
    if out.size and (np.nanmin(out) < 0.0 or np.nanmax(out) > 1.0):
        out = 1.0 / (1.0 + np.exp(-out))
    return np.clip(out, 0.0, 1.0)


def _binary(y: Iterable[float]) -> np.ndarray:
    return (np.asarray(y, dtype=float).reshape(-1) >= 0.5).astype(int)


def _threshold_youden(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = _binary(y_true)
    p = _sigmoid_if_needed(y_prob)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y, p)
    idx = int(np.nanargmax(tpr - fpr))
    th = float(thresholds[idx])
    if not np.isfinite(th):
        return 0.5
    return max(0.0, min(1.0, th))


def _metrics(y_true: Iterable[float], y_prob: Iterable[float], threshold: float, patient_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    y = _binary(y_true)
    p = _sigmoid_if_needed(y_prob)
    n = int(len(y))
    positives = int(y.sum())
    negatives = int((y == 0).sum())
    prevalence = float(positives / n) if n else float("nan")
    if n == 0:
        return {"n": 0}
    pred = (p >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    auprc = float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    f1 = float(2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) else 0.0
    accuracy = float((tp + tn) / n) if n else float("nan")
    balanced_accuracy = float(np.nanmean([sensitivity, specificity]))
    patients = int(pd.Series(list(patient_ids)).nunique()) if patient_ids is not None else 0
    return {
        "n": n,
        "patients": patients,
        "positives": positives,
        "negatives": negatives,
        "prevalence": prevalence,
        "auroc": auroc,
        "auprc": auprc,
        "auprc_lift": float(auprc - prevalence) if np.isfinite(auprc) and np.isfinite(prevalence) else float("nan"),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "positive_prediction_rate": float(pred.mean()) if n else float("nan"),
        "threshold": float(threshold),
    }


def _prediction_rows(run_dir: Path, source_category: str, model: str, protocol_name: str = "native") -> List[Dict[str, Any]]:
    pred_path = run_dir / "predictions.csv"
    if not pred_path.exists():
        return []
    pred = pd.read_csv(pred_path)
    rows: List[Dict[str, Any]] = []
    if not {"split", "y_true", "y_prob"}.issubset(pred.columns):
        return rows
    val = pred[pred["split"] == "val"].copy()
    test = pred[pred["split"] == "test"].copy()
    if test.empty:
        return rows
    thresholds = [("fixed_0p5", 0.5)]
    if not val.empty:
        thresholds.append(("val_youden", _threshold_youden(val["y_true"], val["y_prob"])))
    for threshold_rule, threshold in thresholds:
        m = _metrics(test["y_true"], test["y_prob"], threshold, test.get("patient_id"))
        rows.append(
            {
                "source_category": source_category,
                "protocol_name": protocol_name,
                "model": model,
                "threshold_rule": threshold_rule,
                **m,
            }
        )
    return rows


def _new_training_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for exp, protocol in NEW_EXPERIMENTS.items():
        run_dir = EXP_ROOT / exp
        if not (run_dir / "predictions.csv").exists():
            continue
        rows.extend(_prediction_rows(run_dir, "new protocol-specific training", exp, protocol))
    return rows


def _stage_a_rows() -> List[Dict[str, Any]]:
    if not STAGE_A_PATH.exists():
        return []
    df = pd.read_csv(STAGE_A_PATH)
    protocols = {"strict_clear", "clear_high_agreement", "clear_high_reader_count", "midpoint_full"}
    models = {"hard-BCE primary", "multitask primary", "strict hard-BCE", "uncertainty-weighted BCE 2+"}
    out: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        if row.get("protocol_name") not in protocols or row.get("model") not in models:
            continue
        if str(row.get("metric_scope", "main")) != "main":
            continue
        out.append(
            {
                "source_category": "Stage A evaluation-only protocol result",
                "protocol_name": row.get("protocol_name"),
                "model": row.get("model"),
                "threshold_rule": "fixed_0p5",
                "n": row.get("n"),
                "patients": row.get("patients"),
                "positives": row.get("positives"),
                "negatives": row.get("negatives"),
                "prevalence": row.get("prevalence"),
                "auroc": row.get("auroc"),
                "auprc": row.get("auprc"),
                "auprc_lift": row.get("auprc_lift"),
                "accuracy": row.get("accuracy"),
                "balanced_accuracy": row.get("balanced_accuracy"),
                "sensitivity": row.get("sensitivity"),
                "specificity": row.get("specificity"),
                "precision": row.get("precision"),
                "f1": row.get("f1"),
                "tn": row.get("tn"),
                "fp": row.get("fp"),
                "fn": row.get("fn"),
                "tp": row.get("tp"),
                "positive_prediction_rate": row.get("positive_prediction_rate"),
                "threshold": row.get("threshold_fixed_0p5", 0.5),
            }
        )
    return out


def _bootstrap_for_run(exp: str, protocol: str, threshold_rule: str, threshold: float) -> List[Dict[str, Any]]:
    pred_path = EXP_ROOT / exp / "predictions.csv"
    if not pred_path.exists():
        return []
    df = pd.read_csv(pred_path)
    test = df[df["split"] == "test"].copy()
    if test.empty or "patient_id" not in test.columns:
        return []
    rng = np.random.default_rng(SEED)
    patients = test["patient_id"].dropna().astype(str).unique()
    if len(patients) == 0:
        return []
    metrics = ["auroc", "auprc", "auprc_lift", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]
    values = {k: [] for k in metrics}
    skipped = 0
    for _ in range(BOOT_N):
        sampled = rng.choice(patients, size=len(patients), replace=True)
        parts = [test[test["patient_id"].astype(str) == p] for p in sampled]
        boot = pd.concat(parts, ignore_index=True)
        y = _binary(boot["y_true"])
        if len(np.unique(y)) < 2:
            skipped += 1
            continue
        m = _metrics(boot["y_true"], boot["y_prob"], threshold, boot["patient_id"])
        for k in metrics:
            values[k].append(float(m[k]))
    rows: List[Dict[str, Any]] = []
    base = _metrics(test["y_true"], test["y_prob"], threshold, test["patient_id"])
    for k in metrics:
        arr = np.asarray(values[k], dtype=float)
        rows.append(
            {
                "protocol_name": protocol,
                "model": exp,
                "threshold_rule": threshold_rule,
                "metric": k,
                "n_boot": BOOT_N,
                "n_boot_valid": int(len(arr)),
                "n_boot_skipped": int(skipped),
                "point_estimate": float(base.get(k, np.nan)),
                "mean": float(np.nanmean(arr)) if len(arr) else float("nan"),
                "std": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else float("nan"),
                "ci_low": float(np.nanpercentile(arr, 2.5)) if len(arr) else float("nan"),
                "ci_high": float(np.nanpercentile(arr, 97.5)) if len(arr) else float("nan"),
                "n": base.get("n"),
                "patients": base.get("patients"),
                "positives": base.get("positives"),
                "negatives": base.get("negatives"),
                "prevalence": base.get("prevalence"),
            }
        )
    return rows


def _bootstrap_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for exp, protocol in NEW_EXPERIMENTS.items():
        pred_path = EXP_ROOT / exp / "predictions.csv"
        if not pred_path.exists():
            continue
        pred = pd.read_csv(pred_path)
        val = pred[pred["split"] == "val"]
        thresholds = [("fixed_0p5", 0.5)]
        if not val.empty:
            thresholds.append(("val_youden", _threshold_youden(val["y_true"], val["y_prob"])))
        for rule, threshold in thresholds:
            rows.extend(_bootstrap_for_run(exp, protocol, rule, threshold))
    return rows


def _write_curves_for_new_runs() -> None:
    for exp, protocol in NEW_EXPERIMENTS.items():
        run_dir = EXP_ROOT / exp
        pred_path = run_dir / "predictions.csv"
        if not pred_path.exists():
            continue
        pred = pd.read_csv(pred_path)
        for split in ["train", "val", "test"]:
            part = pred[pred["split"] == split]
            if part.empty or len(np.unique(_binary(part["y_true"]))) < 2:
                continue
            y = _binary(part["y_true"])
            p = _sigmoid_if_needed(part["y_prob"])
            # train.py already writes curves; this guard intentionally does not overwrite them.


def _existing_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for label, run_dir in EXISTING_RUNS.items():
        model = run_dir.name
        rows.extend(_prediction_rows(run_dir, label, model, "native"))
    return rows


def _safe_num(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _report(training_df: pd.DataFrame, comparison_df: pd.DataFrame) -> str:
    lines = ["# Protocol-Specific Training Report", ""]
    if PLAN_PATH.exists():
        plan = pd.read_csv(PLAN_PATH)
        lines.extend(["## Protocol Selection", ""])
        for _, row in plan.iterrows():
            rec = "trained by default" if bool(row.get("recommended_for_training")) else "skipped by default"
            lines.append(f"- `{row['experiment']}`: {rec}; {row['sufficiency_reason']}.")
        lines.append("")

    fixed = training_df[training_df["threshold_rule"] == "fixed_0p5"].copy() if not training_df.empty else pd.DataFrame()
    val = training_df[training_df["threshold_rule"] == "val_youden"].copy() if not training_df.empty else pd.DataFrame()
    lines.extend(["## Completed Training Results", ""])
    if fixed.empty:
        lines.append("No completed protocol-specific training outputs were found.")
    else:
        lines.append("| experiment | protocol | threshold | n | prevalence | AUROC | AUPRC | BACC | sensitivity | specificity | accuracy | F1 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for _, row in training_df.iterrows():
            lines.append(
                f"| {row['model']} | {row['protocol_name']} | {row['threshold_rule']} ({row['threshold']:.3f}) | "
                f"{int(row['n'])} | {row['prevalence']:.3f} | {row['auroc']:.3f} | {row['auprc']:.3f} | "
                f"{row['balanced_accuracy']:.3f} | {row['sensitivity']:.3f} | {row['specificity']:.3f} | {row['accuracy']:.3f} | {row['f1']:.3f} |"
            )
    lines.append("")

    def best_metric(metric: str) -> Optional[pd.Series]:
        if fixed.empty or metric not in fixed.columns:
            return None
        tmp = fixed.dropna(subset=[metric])
        if tmp.empty:
            return None
        return tmp.loc[tmp[metric].idxmax()]

    best_auroc = best_metric("auroc")
    best_bacc = best_metric("balanced_accuracy")
    lines.extend(["## Answers", ""])
    if best_auroc is not None:
        lines.append(f"1. Protocol-specific training highest fixed-threshold AUROC was `{best_auroc['model']}` on `{best_auroc['protocol_name']}`: AUROC {best_auroc['auroc']:.3f}, BACC {best_auroc['balanced_accuracy']:.3f}.")
    else:
        lines.append("1. No completed protocol-specific training was available for performance comparison.")
    lines.append("2. Stage B separates protocol filtering from objective changes only partially: the backbone and hard-BCE objective are fixed, but training data are protocol-specific. Improvements over Stage A fixed-output slicing suggest training-set protocol alignment matters; failures suggest filtering alone is insufficient.")
    lines.append("3. If protocol-specific training remains modest, the remaining gap to high-performing literature is more consistent with architecture, relabeling, radiomics, multi-view, ensemble, or ordinal/noise modeling differences than with simple clear-case filtering alone.")
    lines.append("4. Compare protocol-specific rows against the primary paired benchmark rows in `protocol_training_vs_existing.csv`; AUROC/BACC gains should be interpreted with smaller test sizes and prevalence changes.")
    if not fixed.empty:
        inflated = fixed[(fixed["accuracy"] >= 0.65) & ((fixed["balanced_accuracy"] < 0.55) | (fixed["sensitivity"] < 0.20))]
        if inflated.empty:
            lines.append("5. No completed fixed-threshold protocol-training row showed strong accuracy inflation by the rule accuracy >= 0.65 with BACC < 0.55 or sensitivity < 0.20.")
        else:
            names = ", ".join(inflated["model"].astype(str).tolist())
            lines.append(f"5. Accuracy inflation persists in: {names}.")
    else:
        lines.append("5. Accuracy inflation could not be assessed without completed training outputs.")
    lines.append("6. The analysis further supports task definition dependence if protocol-specific rows differ materially from the primary paired benchmark despite the same 3D ResNet18 backbone.")
    lines.append("7. This helps answer reviewer concerns by showing what changes when only the task definition/training cohort is altered, without claiming external method reproduction.")
    lines.append("8. Recommend main text only if Stage B produces a concise, stable message beyond Stage A; otherwise keep Stage B in supplement.")
    lines.append("9. The full Stage B metric matrix and bootstrap intervals are best suited for supplement.")
    lines.append("10. Update v9 only through a new v10 draft; do not overwrite v9.")
    lines.append("11. Still do not recommend reproducing full Liao/Zhang/Ai algorithms for this manuscript; cite them as different method families and keep this as protocol-level evidence.")
    lines.append("")
    return "\n".join(lines)


def _manuscript_text(training_df: pd.DataFrame) -> str:
    fixed = training_df[training_df["threshold_rule"] == "fixed_0p5"].copy() if not training_df.empty else pd.DataFrame()
    if not fixed.empty:
        best = fixed.loc[fixed["auroc"].idxmax()]
        result_sentence = (
            f"Among completed protocol-specific training runs, the highest fixed-threshold AUROC was observed for "
            f"{best['model']} on {best['protocol_name']} (AUROC {best['auroc']:.3f}, BACC {best['balanced_accuracy']:.3f})."
        )
    else:
        result_sentence = "No completed protocol-specific training run was available at the time of analysis."
    return f"""# Protocol Training Text for Manuscript

## Methods Paragraph

As a minimal Stage B analysis, we trained the same fixed 3D ResNet18 backbone on protocol-specific subsets derived from the primary patient-level split. No external LIDC-IDRI algorithms were reproduced. Protocol labels were derived from score_mean using clear benign (<=2) and clear malignant (>=4) rules, with optional reader-count or agreement filters. Thresholds were evaluated at fixed 0.5 and by selecting Youden's threshold on the validation split before applying it unchanged to the test split.

## Results Paragraph

{result_sentence} These results should be interpreted as protocol-level evidence because sample size and prevalence change with the protocol definition.

## Discussion Integration Paragraph

Protocol-specific training tests whether the Stage A fixed-output pattern persists when the training cohort is also matched to the protocol. The analysis does not claim to reproduce Liao, Zhang, Ai, radiomics, multi-view, or ensemble methods, and it does not claim that high-agreement subsets represent clinical deployment populations. Instead, it quantifies how apparent performance changes when task definition is made more restrictive under the same backbone family.

## Suggested Table

Use a supplementary table with protocol name, train/validation/test counts, prevalence, threshold rule, AUROC, AUPRC, AUPRC lift, accuracy, balanced accuracy, sensitivity, specificity, F1, and patient-clustered 95% confidence intervals. Include only the most concise comparison in the main text if it changes the Stage A conclusion.

## Abstract Recommendation

Do not add Stage B to the abstract unless it produces a stable, non-degenerate improvement over the primary paired benchmark. Stage A already carries the core protocol-dependence message more cleanly.
"""


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    training_rows = _new_training_rows()
    training_df = pd.DataFrame(training_rows)
    if not training_df.empty:
        training_df.to_csv(PAPER_DIR / "protocol_training_results.csv", index=False)
    else:
        pd.DataFrame().to_csv(PAPER_DIR / "protocol_training_results.csv", index=False)

    comparison_rows = []
    comparison_rows.extend(_existing_rows())
    comparison_rows.extend(_stage_a_rows())
    comparison_rows.extend(training_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(PAPER_DIR / "protocol_training_vs_existing.csv", index=False)

    boot_df = pd.DataFrame(_bootstrap_rows())
    boot_df.to_csv(PAPER_DIR / "protocol_training_bootstrap_ci.csv", index=False)

    (PAPER_DIR / "PROTOCOL_TRAINING_REPORT.md").write_text(_report(training_df, comparison_df), encoding="utf-8")
    (PAPER_DIR / "protocol_training_text_for_manuscript.md").write_text(_manuscript_text(training_df), encoding="utf-8")
    print(f"Wrote Stage B analysis outputs to {PAPER_DIR}")


if __name__ == "__main__":
    main()
