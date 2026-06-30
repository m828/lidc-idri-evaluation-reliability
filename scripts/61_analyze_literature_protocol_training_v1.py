#!/usr/bin/env python3
"""Analyze Stage C literature-protocol training outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "outputs" / "paper_literature_protocol_v1"
EXP_DIR = ROOT / "outputs" / "experiments_literature_protocol_v1"
MANIFEST_DIR = EXP_DIR / "manifests"


PRIMARY_BENCHMARK_AUROC = 0.587
BASELINE_AUROC = 0.942


def _safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _safe_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def _threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    bacc = np.nanmean([sens, spec])
    precision = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    prevalence = float(y_true.mean()) if len(y_true) else float("nan")
    auprc = _safe_auprc(y_true, y_prob)
    return {
        "threshold": float(threshold),
        "auroc": _safe_auroc(y_true, y_prob),
        "auprc": auprc,
        "auprc_lift": float(auprc - prevalence) if np.isfinite(auprc) and np.isfinite(prevalence) else float("nan"),
        "auprc_lift_ratio": float(auprc / prevalence) if prevalence and np.isfinite(auprc) else float("nan"),
        "accuracy": float(acc),
        "bacc": float(bacc),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(precision),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "prevalence": prevalence,
        "n": int(len(y_true)),
    }


def _youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    thresholds = np.unique(y_prob)
    best_th = 0.5
    best_j = -np.inf
    for th in thresholds:
        m = _threshold_metrics(y_true, y_prob, float(th))
        j = m["sensitivity"] + m["specificity"] - 1.0
        if np.isfinite(j) and j > best_j:
            best_j = j
            best_th = float(th)
    return best_th


def _f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    thresholds = np.unique(y_prob)
    best_th = 0.5
    best_f1 = -np.inf
    for th in thresholds:
        m = _threshold_metrics(y_true, y_prob, float(th))
        if np.isfinite(m["f1"]) and m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_th = float(th)
    return best_th


def _complete_run(path: Path) -> bool:
    required = [
        "config.json",
        "predictions.csv",
        "metrics.json",
        "roc_curve.csv",
        "pr_curve.csv",
        "confusion_matrix.csv",
        "calibration_curve.csv",
        "log.txt",
    ]
    return all((path / name).exists() for name in required)


def analyze_protocol(protocol_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    for fold in range(10):
        run_name = f"{protocol_name}_fold{fold}"
        run_dir = EXP_DIR / run_name
        if not _complete_run(run_dir):
            continue
        pred = pd.read_csv(run_dir / "predictions.csv")
        test = pred[pred["split"] == "test"].copy()
        val = pred[pred["split"] == "val"].copy()
        if test.empty or val.empty:
            continue
        y_test = test["y_true_binary"].astype(int).to_numpy()
        p_test = test["y_prob"].astype(float).to_numpy()
        y_val = val["y_true_binary"].astype(int).to_numpy()
        p_val = val["y_prob"].astype(float).to_numpy()
        thresholds = {
            "fixed_0.5": 0.5,
            "validation_youden": _youden_threshold(y_val, p_val),
            "validation_f1": _f1_threshold(y_val, p_val),
        }
        manifest = pd.read_csv(MANIFEST_DIR / f"{protocol_name}_fold{fold}_manifest.csv")
        test_manifest = manifest[manifest["split"] == "test"]
        split_type = str(test_manifest["split_type"].iloc[0]) if "split_type" in test_manifest.columns and not test_manifest.empty else ""
        leakage_sensitive = str(test_manifest["leakage_sensitive"].iloc[0]) if "leakage_sensitive" in test_manifest.columns and not test_manifest.empty else ""
        for th_name, th in thresholds.items():
            m = _threshold_metrics(y_test, p_test, th)
            rows.append(
                {
                    "paper_name": "ProCAN",
                    "study_protocol_name": protocol_name,
                    "fold": fold,
                    "reproduction_type": "protocol-matched conservative patient-level" if "patient" in protocol_name else "protocol-matched paper-style leakage-sensitive",
                    "reported_paper_auroc": 0.9805,
                    "reported_paper_acc": 0.9528,
                    "reported_paper_sens": 0.9433,
                    "reported_paper_spec": "",
                    "threshold_type": th_name,
                    "threshold": m["threshold"],
                    "auroc": m["auroc"],
                    "auprc": m["auprc"],
                    "auprc_lift": m["auprc_lift"],
                    "auprc_lift_ratio": m["auprc_lift_ratio"],
                    "accuracy": m["accuracy"],
                    "bacc": m["bacc"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                    "tn": m["tn"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tp": m["tp"],
                    "prevalence": m["prevalence"],
                    "n": m["n"],
                    "patient_count": int(test["patient_id"].nunique()),
                    "split_type": split_type,
                    "patient_level": "yes" if "patient" in protocol_name else "no",
                    "leakage_sensitive": leakage_sensitive,
                    "exact_split": "no",
                    "protocol_matched_only": "yes",
                    "label_rule": ">=3 readers; median malignancy rating != 3; median >3 malignant, median <3 benign",
                    "protocol_deviations": "No exact ProCAN fold IDs; current project has 771 ROI samples vs paper 848; existing 64x64x64 ROI preprocessing differs from 32x32x32 mm paper crop.",
                    "auroc_ge_0.80": bool(m["auroc"] >= 0.80) if np.isfinite(m["auroc"]) else False,
                    "above_primary_0.587": bool(m["auroc"] > PRIMARY_BENCHMARK_AUROC) if np.isfinite(m["auroc"]) else False,
                    "gap_to_baseline_0.942": float(BASELINE_AUROC - m["auroc"]) if np.isfinite(m["auroc"]) else float("nan"),
                    "gap_to_reported_0.9805": float(0.9805 - m["auroc"]) if np.isfinite(m["auroc"]) else float("nan"),
                }
            )

    aggregate: List[Dict[str, Any]] = []
    if rows:
        df = pd.DataFrame(rows)
        for th_name, group in df.groupby("threshold_type"):
            entry: Dict[str, Any] = {
                "paper_name": "ProCAN",
                "study_protocol_name": protocol_name,
                "fold": "mean+-std",
                "reproduction_type": "protocol-matched conservative patient-level" if "patient" in protocol_name else "protocol-matched paper-style leakage-sensitive",
                "reported_paper_auroc": 0.9805,
                "reported_paper_acc": 0.9528,
                "reported_paper_sens": 0.9433,
                "reported_paper_spec": "",
                "threshold_type": th_name,
                "threshold": float(group["threshold"].mean()),
                "n": int(group["n"].sum()),
                "patient_count": "",
                "split_type": group["split_type"].iloc[0],
                "patient_level": group["patient_level"].iloc[0],
                "leakage_sensitive": group["leakage_sensitive"].iloc[0],
                "exact_split": "no",
                "protocol_matched_only": "yes",
                "label_rule": group["label_rule"].iloc[0],
                "protocol_deviations": group["protocol_deviations"].iloc[0],
            }
            for metric in [
                "auroc",
                "auprc",
                "auprc_lift",
                "auprc_lift_ratio",
                "accuracy",
                "bacc",
                "sensitivity",
                "specificity",
                "precision",
                "f1",
                "prevalence",
            ]:
                entry[metric] = float(group[metric].mean())
                entry[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
            for metric in ["tn", "fp", "fn", "tp"]:
                entry[metric] = int(group[metric].sum())
            entry["auroc_ge_0.80"] = bool(entry["auroc"] >= 0.80)
            entry["above_primary_0.587"] = bool(entry["auroc"] > PRIMARY_BENCHMARK_AUROC)
            entry["gap_to_baseline_0.942"] = float(BASELINE_AUROC - entry["auroc"])
            entry["gap_to_reported_0.9805"] = float(0.9805 - entry["auroc"])
            aggregate.append(entry)
    return rows, aggregate


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(rows: List[Dict[str, Any]], aggregate: List[Dict[str, Any]]) -> None:
    write_csv(PAPER_DIR / "literature_protocol_training_results.csv", rows + aggregate)
    comparison = []
    for row in aggregate:
        if row["threshold_type"] != "validation_youden":
            continue
        comparison.append(
            {
                "study_name": "ProCAN",
                "reported_auroc": 0.9805,
                "reported_acc": 0.9528,
                "reported_sens": 0.9433,
                "reported_spec": "",
                "our_fixed_backbone_auroc": row["auroc"],
                "our_fixed_backbone_acc": row["accuracy"],
                "our_fixed_backbone_bacc": row["bacc"],
                "our_fixed_backbone_sens": row["sensitivity"],
                "our_fixed_backbone_spec": row["specificity"],
                "our_fixed_backbone_f1": row["f1"],
                "split_type": row["split_type"],
                "patient_level": row["patient_level"],
                "label_rule": row["label_rule"],
                "n": row["n"],
                "prevalence": row["prevalence"],
                "exact_split": row["exact_split"],
                "protocol_matched_only": row["protocol_matched_only"],
                "status": "complete" if rows else "not_run",
                "notes": row["protocol_deviations"],
            }
        )
    write_csv(PAPER_DIR / "literature_protocol_comparison_to_reported.csv", comparison)

    patient_youden = [r for r in aggregate if r["study_protocol_name"] == "procan_median3plus_patient_cv10" and r["threshold_type"] == "validation_youden"]
    if patient_youden:
        r = patient_youden[0]
        summary = [
            "# Literature Protocol Reproduction Report Rerun",
            "",
            "## Completed Benchmark",
            "",
            "Selected protocol: ProCAN protocol-matched conservative patient-level 10-fold CV.",
            "",
            f"- AUROC mean: {r['auroc']:.3f} +- {r.get('auroc_std', 0.0):.3f}",
            f"- Accuracy mean: {r['accuracy']:.3f} +- {r.get('accuracy_std', 0.0):.3f}",
            f"- BACC mean: {r['bacc']:.3f} +- {r.get('bacc_std', 0.0):.3f}",
            f"- Sensitivity mean: {r['sensitivity']:.3f} +- {r.get('sensitivity_std', 0.0):.3f}",
            f"- Specificity mean: {r['specificity']:.3f} +- {r.get('specificity_std', 0.0):.3f}",
            f"- F1 mean: {r['f1']:.3f} +- {r.get('f1_std', 0.0):.3f}",
            f"- Reached AUROC >=0.80: {'yes' if r['auroc_ge_0.80'] else 'no'}",
            f"- Above primary paired benchmark AUROC 0.587: {'yes' if r['above_primary_0.587'] else 'no'}",
            f"- Gap to baseline AUROC 0.942: {r['gap_to_baseline_0.942']:.3f}",
            f"- Gap to ProCAN reported AUC 0.9805: {r['gap_to_reported_0.9805']:.3f}",
            "",
            "## Interpretation",
            "",
            "This is not an exact split reproduction because ProCAN did not provide fold IDs locally. It is a protocol-matched reproduction using the ProCAN reader-count and median-rating label rule on the current project's extracted ROI manifest.",
            "",
            "The most likely sources of any remaining gap are differences in exact cohort membership, split design, ROI extraction, preprocessing, patch size, augmentation, curriculum learning, channel-attentive non-local architecture, and ensemble inference.",
        ]
    else:
        summary = [
            "# Literature Protocol Reproduction Report Rerun",
            "",
            "No completed selected protocol training outputs were found.",
        ]
    (PAPER_DIR / "LITERATURE_PROTOCOL_REPRODUCTION_REPORT_RERUN.md").write_text("\n".join(summary) + "\n", encoding="utf-8")

    audit_lines = ["# Low Performance Failure Audit Rerun", ""]
    if patient_youden and patient_youden[0]["auroc"] < 0.80:
        r = patient_youden[0]
        audit_lines.extend(
            [
                "Triggered because the selected ProCAN protocol-matched conservative patient-level AUROC was below 0.80.",
                "",
                "| Audit item | Finding |",
                "| --- | --- |",
                "| Sample count smaller than original paper | Yes. Current protocol-matched ROI cohort has 771 samples versus ProCAN's 848 nodules. |",
                "| Label rule matched | Partially. Reader-count and median-rating exclusion rules are implemented, but exact paper cohort membership is unavailable. |",
                "| Ambiguous score handling matched | Median rating 3 excluded; half-step medians are retained by threshold around 3, a protocol-matched implementation detail. |",
                "| Reader-count rule matched | Yes, at least three reader annotations. |",
                "| Exact split missing | Yes. No exact ProCAN fold IDs were found. |",
                "| Patient-level split stricter than original | Likely. ProCAN does not state patient-level splitting; this run uses conservative patient-level CV. |",
                "| Paper-style nodule-level split may be higher | Possible; nodule-level manifests were generated and marked leakage-sensitive. |",
                "| ROI patch size differs | Yes. ProCAN uses 32x32x32 mm crops; this benchmark uses existing 64x64x64 ROI arrays. |",
                "| HU window / normalization differs | Likely. ProCAN clips HU to [-1000, 400] and normalizes nodules; this benchmark uses existing preprocessing and loader normalization. |",
                "| Resampling spacing differs | Unknown. ProCAN reports isotropic resampling; exact current source preprocessing may differ. |",
                "| Missing multi-view | Not applicable to ProCAN. |",
                "| Missing radiomics | Not applicable to ProCAN. |",
                "| Missing ensemble | Yes. The benchmark uses one fixed 3D ResNet18, while headline ProCAN is an ensemble. |",
                "| Missing curriculum learning / A-Softmax / GAN augmentation | Yes for curriculum and progressive growing; A-Softmax/GAN are not ProCAN components. |",
                "| Missing label-noise loss | Not a main ProCAN component. |",
                f"| Train/val/test AUROC pattern | See per-fold metrics in literature_protocol_training_results.csv; aggregate AUROC {r['auroc']:.3f}. |",
                "| Fixed threshold degeneration | Check fixed_0.5 rows in literature_protocol_training_results.csv. |",
                "| Validation threshold improvement | Compare validation_youden and validation_f1 rows. |",
                "| Accuracy inflation | Reported via BACC, sensitivity, and specificity to avoid relying on accuracy alone. |",
            ]
        )
    else:
        audit_lines.append("Not triggered for the selected conservative patient-level ProCAN benchmark, or no completed training results were available.")
    (PAPER_DIR / "LOW_PERFORMANCE_FAILURE_AUDIT_RERUN.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    text_lines = ["# Literature Protocol Text For Manuscript Rerun", ""]
    if patient_youden:
        r = patient_youden[0]
        if r["auroc"] >= 0.80:
            text_lines.extend(
                [
                    "## Recommendation: Case A",
                    "",
                    "This result can be considered as a main-text sanity benchmark if the sample-size and split caveats are acceptable.",
                    "",
                    "Suggested wording:",
                    "",
                    "Under a literature-derived clean binary protocol, the fixed-backbone benchmark achieved substantially higher AUROC than the primary paired benchmark, supporting that lower performance in the primary analysis reflected task definition and cohort difficulty rather than a globally failed implementation.",
                    "",
                    "Required caveat: this is protocol-matched ProCAN-style evaluation, not exact split reproduction and not reproduction of the ProCAN model.",
                ]
            )
        elif r["auroc"] >= 0.70:
            text_lines.extend(
                [
                    "## Recommendation: Case B",
                    "",
                    "This result can be placed in the supplement or briefly mentioned in the main discussion, depending on confidence interval and narrative space.",
                    "",
                    "Suggested wording:",
                    "",
                    "Protocol-matched reproduction improved apparent performance but did not fully approach reported high-performance methods, suggesting that both protocol and model design contribute to the literature gap.",
                ]
            )
        else:
            text_lines.extend(
                [
                    "## Recommendation: Case C",
                    "",
                    "Do not use this as positive main-text evidence. Keep it as a failure audit or supplement unless the limitations are clearly explained.",
                    "",
                    "Suggested wording:",
                    "",
                    "Paper-specific protocol matching was limited by missing exact splits and architectural/preprocessing differences and was therefore not used as primary evidence.",
                ]
            )
    else:
        text_lines.append("No completed training result is available for manuscript integration.")
    (PAPER_DIR / "literature_protocol_text_for_manuscript_rerun.md").write_text("\n".join(text_lines) + "\n", encoding="utf-8")


def main() -> None:
    all_rows: List[Dict[str, Any]] = []
    all_aggregate: List[Dict[str, Any]] = []
    for protocol in ["procan_median3plus_patient_cv10", "procan_median3plus_nodule_cv10"]:
        rows, aggregate = analyze_protocol(protocol)
        all_rows.extend(rows)
        all_aggregate.extend(aggregate)
    write_reports(all_rows, all_aggregate)
    print(json.dumps({"rows": len(all_rows), "aggregate_rows": len(all_aggregate)}, indent=2))


if __name__ == "__main__":
    main()

