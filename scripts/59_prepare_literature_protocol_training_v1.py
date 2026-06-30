#!/usr/bin/env python3
"""Prepare Stage C literature-protocol manifests and reports.

This script does not train models or run inference. It scans local resources,
extracts paper-specific protocol fields from locally available PDFs/text, and
builds protocol-matched manifests only when the protocol is sufficiently clear.
"""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "outputs" / "paper_literature_protocol_v1"
EXP_DIR = ROOT / "outputs" / "experiments_literature_protocol_v1"
MANIFEST_DIR = EXP_DIR / "manifests"
PDF_TEXT_DIR = PAPER_DIR / "pdf_text"
UNPACK_DIR = PAPER_DIR / "unpacked_resources"

SOURCE_MANIFEST = ROOT / "outputs" / "experiments_fair_v1" / "manifests" / "master_cleanv1_split.csv"
EXPERIMENT_MODES = ROOT / "configs" / "experiment_modes.yaml"
DATASET_CONFIG_DIR = ROOT / "configs" / "dataset"


STUDIES = {
    "procan": {
        "study_name": "ProCAN: Progressive Growing Channel Attentive Non-Local Network for Lung Nodule Classification",
        "pdf": ROOT / "2010.15417v3.pdf",
        "text": PDF_TEXT_DIR / "2010.15417v3.txt",
        "year": "2021",
        "venue": "Pattern Recognition",
    },
    "naslung": {
        "study_name": "NASLung / Learning Efficient, Explainable and Discriminative Representations for Pulmonary Nodules Classification",
        "pdf": ROOT / "2101.07429v1.pdf",
        "text": PDF_TEXT_DIR / "2101.07429v1.txt",
        "year": "2021",
        "venue": "Pattern Recognition preprint",
    },
    "mvdar": {
        "study_name": "MV-DAR / Learning from Ambiguous Labels for Lung Nodule Malignancy Prediction",
        "pdf": ROOT / "2104.11436v1.pdf",
        "text": PDF_TEXT_DIR / "2104.11436v1.txt",
        "year": "2021",
        "venue": "IEEE TMI preprint",
    },
}


def ensure_dirs() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    PDF_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    UNPACK_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def find_resource_files() -> Dict[str, List[str]]:
    patterns = {
        "pdf": [".pdf"],
        "archives": [".zip", ".tar", ".gz", ".tgz"],
        "tables": [".csv", ".xlsx", ".json", ".mat", ".pkl"],
        "text_code": [".txt", ".md", ".py", ".ipynb"],
    }
    keywords = [
        "procan",
        "progressive",
        "channel",
        "non-local",
        "naslung",
        "nas-lung",
        "learning efficient",
        "explainable",
        "discriminative",
        "mv-dar",
        "ambiguous",
        "liao",
        "divide",
        "reliable",
        "inconsistent",
        "low-reliability",
        "pattern",
        "tmi",
        "supp",
        "supplement",
        "github",
        "code",
        "split",
        "fold",
    ]
    out: Dict[str, List[str]] = {k: [] for k in patterns}
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        if rel.startswith("outputs/full_roi_extraction/patches/"):
            continue
        suffix = path.suffix.lower()
        lower = rel.lower().replace("_", " ")
        matched_keyword = any(k in lower for k in keywords)
        for group, suffixes in patterns.items():
            if suffix in suffixes and (matched_keyword or path.parent == ROOT):
                out[group].append(str(path))
    for group in out:
        out[group] = sorted(set(out[group]))
    return out


def parse_scores(value: Any) -> List[float]:
    if isinstance(value, list):
        return [float(x) for x in value]
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except Exception:
        return []
    if isinstance(parsed, (list, tuple)):
        return [float(x) for x in parsed]
    return []


def procan_base_dataframe() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    df = pd.read_csv(SOURCE_MANIFEST)
    df = df.copy()
    scores = df["reader_scores"].apply(parse_scores)
    df["median_rating"] = scores.apply(lambda x: float(np.median(x)) if x else np.nan)
    df["reader_score_count_from_list"] = scores.apply(len)
    df["label_protocol"] = (df["median_rating"] > 3.0).astype(int)
    df["literature_study"] = "ProCAN"
    df["literature_protocol"] = "median_rating_ge3readers_exclude_median3"
    df["exact_split_reproduction"] = "no"
    df["protocol_matched_only"] = "yes"
    df["protocol_deviation"] = (
        "No exact split IDs; current project ROI manifest yields fewer samples than the paper "
        "(771 vs reported 848) and uses existing 64x64x64 ROI preprocessing."
    )
    mask = (
        (df["num_reader_annotations"].astype(float) >= 3)
        & df["median_rating"].notna()
        & (df["median_rating"] != 3.0)
        & (df.get("extraction_status", "success") == "success")
    )
    included = df.loc[mask].copy().reset_index(drop=True)
    excluded = {
        "source_rows": int(len(df)),
        "included_rows": int(len(included)),
        "excluded_rows": int(len(df) - len(included)),
        "excluded_lt3_readers": int((df["num_reader_annotations"].astype(float) < 3).sum()),
        "excluded_median3": int(((df["num_reader_annotations"].astype(float) >= 3) & (df["median_rating"] == 3.0)).sum()),
        "excluded_missing_median": int(df["median_rating"].isna().sum()),
    }
    return included, excluded


def _json_counts(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False).sort_index()
    return json.dumps({str(k): int(v) for k, v in counts.items()}, sort_keys=True)


def _split_summary_rows(df: pd.DataFrame, protocol_name: str, fold: int, split_type: str, exact: str, leakage_sensitive: str, excluded: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    split_names = ["train", "val", "test"]
    patient_sets = {s: set(df.loc[df["split"] == s, "patient_id"].astype(str)) for s in split_names}
    series_sets = {s: set(df.loc[df["split"] == s, "series_uid"].astype(str)) for s in split_names}
    patch_sets = {s: set(df.loc[df["split"] == s, "patch_path"].astype(str)) for s in split_names}
    patient_overlap = sum(len(patient_sets[a] & patient_sets[b]) for i, a in enumerate(split_names) for b in split_names[i + 1 :])
    series_overlap = sum(len(series_sets[a] & series_sets[b]) for i, a in enumerate(split_names) for b in split_names[i + 1 :])
    patch_overlap = sum(len(patch_sets[a] & patch_sets[b]) for i, a in enumerate(split_names) for b in split_names[i + 1 :])
    for split in split_names:
        part = df[df["split"] == split]
        positives = int(part["label_protocol"].sum())
        negatives = int(len(part) - positives)
        rows.append(
            {
                "study_protocol_name": protocol_name,
                "fold": int(fold),
                "split": split,
                "split_type": split_type,
                "exact_split_reproduction": exact,
                "leakage_sensitive": leakage_sensitive,
                "n": int(len(part)),
                "patients": int(part["patient_id"].nunique()),
                "positives": positives,
                "negatives": negatives,
                "prevalence": float(positives / len(part)) if len(part) else float("nan"),
                "reader_count_distribution": _json_counts(part["num_reader_annotations"]),
                "median_score_distribution": _json_counts(part["median_rating"]),
                "excluded_cases": json.dumps(excluded, sort_keys=True),
                "patient_overlap": int(patient_overlap),
                "series_overlap": int(series_overlap),
                "patch_overlap": int(patch_overlap),
                "low_sample_warning": bool(positives < 20 or negatives < 20),
            }
        )
    return rows


def _leakage_rows(df: pd.DataFrame, protocol_name: str, fold: int, split_type: str, leakage_sensitive: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    split_names = ["train", "val", "test"]
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            a_df = df[df["split"] == a]
            b_df = df[df["split"] == b]
            rows.append(
                {
                    "study_protocol_name": protocol_name,
                    "fold": int(fold),
                    "split_type": split_type,
                    "leakage_sensitive": leakage_sensitive,
                    "split_a": a,
                    "split_b": b,
                    "patient_overlap": int(len(set(a_df["patient_id"].astype(str)) & set(b_df["patient_id"].astype(str)))),
                    "series_overlap": int(len(set(a_df["series_uid"].astype(str)) & set(b_df["series_uid"].astype(str)))),
                    "patch_overlap": int(len(set(a_df["patch_path"].astype(str)) & set(b_df["patch_path"].astype(str)))),
                }
            )
    return rows


def _stratified_val_from_indices(indices: np.ndarray, labels: np.ndarray, val_fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(indices)
    labels = np.asarray(labels)
    if len(indices) < 5 or len(np.unique(labels)) < 2:
        n_val = max(1, int(round(len(indices) * val_fraction)))
        return indices[n_val:], indices[:n_val]
    try:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_rel, val_rel = next(splitter.split(indices, labels))
        return indices[train_rel], indices[val_rel]
    except Exception:
        rng = np.random.RandomState(seed)
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(indices) * val_fraction)))
        return shuffled[n_val:], shuffled[:n_val]


def build_procan_manifests() -> Dict[str, Any]:
    base, excluded = procan_base_dataframe()
    protocols = [
        ("procan_median3plus_patient_cv10", "patient_level_cv", "no", "no"),
        ("procan_median3plus_nodule_cv10", "paper_style_nodule_level_cv", "no", "yes"),
    ]
    all_summary: List[Dict[str, Any]] = []
    all_leakage: List[Dict[str, Any]] = []
    output: Dict[str, Any] = {
        "base_n": int(len(base)),
        "base_patients": int(base["patient_id"].nunique()),
        "base_positive": int(base["label_protocol"].sum()),
        "base_negative": int(len(base) - int(base["label_protocol"].sum())),
        "base_prevalence": float(base["label_protocol"].mean()),
        "excluded": excluded,
        "protocols": {},
    }

    for protocol_name, split_type, exact, leakage_sensitive in protocols:
        aggregate: List[pd.DataFrame] = []
        fold_summary: List[Dict[str, Any]] = []
        fold_leakage: List[Dict[str, Any]] = []

        if split_type == "patient_level_cv":
            patient_df = (
                base.groupby("patient_id")
                .agg(label_for_stratification=("label_protocol", "max"), n=("sample_id", "count"))
                .reset_index()
            )
            skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            split_iter = skf.split(patient_df["patient_id"], patient_df["label_for_stratification"])
            for fold, (train_val_patient_idx, test_patient_idx) in enumerate(split_iter):
                train_val_patients = patient_df.iloc[train_val_patient_idx].reset_index(drop=True)
                test_patients = set(patient_df.iloc[test_patient_idx]["patient_id"].astype(str))
                tv_indices = np.arange(len(train_val_patients))
                tv_labels = train_val_patients["label_for_stratification"].to_numpy()
                train_rel, val_rel = _stratified_val_from_indices(tv_indices, tv_labels, 0.10, 1042 + fold)
                train_patients = set(train_val_patients.iloc[train_rel]["patient_id"].astype(str))
                val_patients = set(train_val_patients.iloc[val_rel]["patient_id"].astype(str))

                fold_df = base.copy()
                fold_df["fold"] = fold
                fold_df["cv_fold"] = fold
                fold_df["split"] = "train"
                fold_df.loc[fold_df["patient_id"].astype(str).isin(val_patients), "split"] = "val"
                fold_df.loc[fold_df["patient_id"].astype(str).isin(test_patients), "split"] = "test"
                fold_df["split_type"] = split_type
                fold_df["leakage_sensitive"] = leakage_sensitive
                fold_df["study_protocol_name"] = protocol_name
                manifest_path = MANIFEST_DIR / f"{protocol_name}_fold{fold}_manifest.csv"
                fold_df.to_csv(manifest_path, index=False)
                aggregate.append(fold_df)
                rows = _split_summary_rows(fold_df, protocol_name, fold, split_type, exact, leakage_sensitive, excluded)
                leaks = _leakage_rows(fold_df, protocol_name, fold, split_type, leakage_sensitive)
                fold_summary.extend(rows)
                fold_leakage.extend(leaks)
        else:
            labels = base["label_protocol"].to_numpy()
            skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            for fold, (train_val_idx, test_idx) in enumerate(skf.split(base.index.to_numpy(), labels)):
                train_idx, val_idx = _stratified_val_from_indices(train_val_idx, labels[train_val_idx], 0.10, 2042 + fold)
                fold_df = base.copy()
                fold_df["fold"] = fold
                fold_df["cv_fold"] = fold
                fold_df["split"] = "unused"
                fold_df.loc[train_idx, "split"] = "train"
                fold_df.loc[val_idx, "split"] = "val"
                fold_df.loc[test_idx, "split"] = "test"
                fold_df["split_type"] = split_type
                fold_df["leakage_sensitive"] = leakage_sensitive
                fold_df["study_protocol_name"] = protocol_name
                manifest_path = MANIFEST_DIR / f"{protocol_name}_fold{fold}_manifest.csv"
                fold_df.to_csv(manifest_path, index=False)
                aggregate.append(fold_df)
                rows = _split_summary_rows(fold_df, protocol_name, fold, split_type, exact, leakage_sensitive, excluded)
                leaks = _leakage_rows(fold_df, protocol_name, fold, split_type, leakage_sensitive)
                fold_summary.extend(rows)
                fold_leakage.extend(leaks)

        aggregate_df = pd.concat(aggregate, ignore_index=True)
        aggregate_path = MANIFEST_DIR / f"{protocol_name}_manifest.csv"
        summary_path = MANIFEST_DIR / f"{protocol_name}_summary.csv"
        leakage_path = MANIFEST_DIR / f"{protocol_name}_leakage_audit.csv"
        aggregate_df.to_csv(aggregate_path, index=False)
        pd.DataFrame(fold_summary).to_csv(summary_path, index=False)
        pd.DataFrame(fold_leakage).to_csv(leakage_path, index=False)
        all_summary.extend(fold_summary)
        all_leakage.extend(fold_leakage)
        output["protocols"][protocol_name] = {
            "aggregate_manifest": str(aggregate_path),
            "summary": str(summary_path),
            "leakage_audit": str(leakage_path),
            "split_type": split_type,
            "leakage_sensitive": leakage_sensitive,
            "folds": 10,
        }

    pd.DataFrame(all_summary).to_csv(MANIFEST_DIR / "literature_protocol_manifest_summary.csv", index=False)
    pd.DataFrame(all_leakage).to_csv(MANIFEST_DIR / "literature_protocol_leakage_audit.csv", index=False)
    return output


def write_dataset_config(protocol_name: str, fold: int, manifest_path: Path) -> Path:
    path = DATASET_CONFIG_DIR / f"{protocol_name}_fold{fold}.yaml"
    rel_manifest = manifest_path.relative_to(ROOT)
    text = f"""manifest_path: {rel_manifest}
sample_id_column: sample_id
patient_id_column: patient_id
series_uid_column: series_uid
path_column: patch_path
task: classification
label_mode: column
label_column: label_protocol
weight_column: ""
split_strategy:
  type: existing
  require: true
data_root: .
num_workers: 4
batch_size: 8
input_size: [64, 64, 64]
augmentation:
  enabled: true
  random_flip: true
  intensity_shift: true
  intensity_scale: true
filter_query: ""
status_column: ""
status_value: success
"""
    path.write_text(text, encoding="utf-8")
    return path


def update_experiment_modes() -> None:
    start = "# BEGIN LITERATURE_PROTOCOL_STAGE_C_V1"
    end = "# END LITERATURE_PROTOCOL_STAGE_C_V1"
    existing = EXPERIMENT_MODES.read_text(encoding="utf-8")
    if start in existing and end in existing:
        pre = existing.split(start)[0].rstrip()
        post = existing.split(end)[1].lstrip()
    else:
        pre = existing.rstrip()
        post = ""

    lines = [start]
    for protocol_name in ["procan_median3plus_patient_cv10", "procan_median3plus_nodule_cv10"]:
        for fold in range(10):
            dataset_cfg = write_dataset_config(
                protocol_name,
                fold,
                MANIFEST_DIR / f"{protocol_name}_fold{fold}_manifest.csv",
            )
            mode = f"{protocol_name}_fold{fold}"
            lines.extend(
                [
                    f"{mode}:",
                    f"  dataset: {dataset_cfg.relative_to(ROOT)}",
                    "  model: configs/model/resnet3d18.yaml",
                    "  training: configs/training/default.yaml",
                    "  loss: configs/loss/classification.yaml",
                    "  output_root: outputs/experiments_literature_protocol_v1",
                    f"  experiment_name: {mode}",
                    "",
                ]
            )

        smoke_mode = f"{protocol_name}_fold0_smoke"
        smoke_dataset = DATASET_CONFIG_DIR / f"{protocol_name}_fold0.yaml"
        lines.extend(
            [
                f"{smoke_mode}:",
                f"  dataset: {smoke_dataset.relative_to(ROOT)}",
                "  model: configs/model/resnet3d18.yaml",
                "  training: configs/training/protocol_smoke.yaml",
                "  loss: configs/loss/classification.yaml",
                "  output_root: outputs/experiments_literature_protocol_v1/_smoke",
                f"  experiment_name: {protocol_name}_fold0",
                "",
            ]
        )
    lines.append(end)
    new_text = pre + "\n\n" + "\n".join(lines).rstrip() + "\n"
    if post:
        new_text += "\n" + post
    EXPERIMENT_MODES.write_text(new_text, encoding="utf-8")


def extraction_rows(manifest_info: Dict[str, Any]) -> List[Dict[str, Any]]:
    available = {
        key: str(info["pdf"]) if info["pdf"].exists() else ""
        for key, info in STUDIES.items()
    }
    return [
        {
            "study_name": STUDIES["procan"]["study_name"],
            "year": "2021",
            "venue": "Pattern Recognition",
            "available_resource_files": f"{available['procan']}; {STUDIES['procan']['text']}",
            "task_type": "binary",
            "reported_metrics": "Ensemble ProCAN AUC 98.05+-0.02, accuracy 95.28+-0.02, precision 95.75+-0.04, sensitivity 94.33+-0.04, F1 95.04+-0.02; single ProCAN AUC 97.13+-0.02, accuracy 94.11+-0.03.",
            "reported_AUROC": "0.9805",
            "reported_ACC": "0.9528",
            "reported_Sensitivity": "0.9433",
            "reported_Specificity": "",
            "reported_F1": "0.9504",
            "reported_AUPRC_if_available": "",
            "dataset_name_used": "LIDC-IDRI",
            "reported_number_of_patients": "1010 patients / 1018 CT scans in source; protocol reports nodules rather than trainable patient count",
            "reported_number_of_nodules_or_ROIs": "848 nodules total; 442 benign; 406 malignant",
            "reported_train_val_test_counts": "10-fold CV; 9 folds train, 1 fold test; 10% of training sampled as validation",
            "reported_fold_count": "10",
            "reported_split_ratio": "9 folds train / 1 fold test; 10% of training for validation",
            "patient_level_split_yes_no_unknown": "unknown",
            "nodule_level_split_yes_no_unknown": "unknown_or_likely_nodule_level",
            "exact_split_ids_available_yes_no": "no",
            "exact_split_file_path_if_any": "",
            "inclusion_criteria": "LIDC-IDRI nodules annotated by at least three out of four radiologists.",
            "exclusion_criteria": "Exclude nodules with median malignancy rating of 3.",
            "malignancy_score_label_rule": "Median of radiologist ratings used as ground truth; median rating below 3 treated as benign, above 3 treated as malignant; median exactly 3 excluded.",
            "ambiguous_score_handling": "Median 3 excluded; median half values retained by threshold around 3 in protocol-matched implementation.",
            "reader_count_requirement": "At least 3 radiologist annotations.",
            "multi_reader_score_aggregation": "Median of ratings.",
            "nodule_size_requirement": "LIDC-IDRI nodules reported between 3 and 30 mm; no additional binary inclusion by size except curriculum difficulty definitions.",
            "ROI_patch_size": "32x32x32 mm3 crop in paper; current project uses existing 64x64x64 ROI arrays.",
            "HU_window_or_clipping": "HU clamped to [-1000, 400] in paper; current project uses existing preprocessing and loader normalization.",
            "resampling_spacing": "Paper resampled CT scans to isotropic resolution with trilinear interpolation.",
            "normalization": "Zero mean and unit variance per nodule in paper; current loader normalizes arrays.",
            "augmentation": "Paper uses rotations around x/y/z axes; current fixed backbone uses local random flips and intensity augmentation.",
            "architecture_specific_features": "ProCAN channel attentive non-local network, curriculum learning, progressive growing, optional ensemble.",
            "uses_multiview": "no",
            "uses_radiomics": "no",
            "uses_ensemble": "yes for headline Ensemble ProCAN",
            "uses_curriculum_learning": "yes",
            "uses_label_noise_modeling": "no explicit label-noise objective",
            "uses_relabeling_or_pathology": "no",
            "direct_reproducibility_class": "B_protocol_reproducible_no_exact_split",
        },
        {
            "study_name": STUDIES["naslung"]["study_name"],
            "year": "2021",
            "venue": "Pattern Recognition preprint",
            "available_resource_files": f"{available['naslung']}; {STUDIES['naslung']['text']}",
            "task_type": "binary",
            "reported_metrics": "Accuracy 90.77, sensitivity 85.37, specificity 95.04, F1 89.29 across folds 1-5; AUROC not reported in extracted table.",
            "reported_AUROC": "",
            "reported_ACC": "0.9077",
            "reported_Sensitivity": "0.8537",
            "reported_Specificity": "0.9504",
            "reported_F1": "0.8929",
            "reported_AUPRC_if_available": "",
            "dataset_name_used": "LIDC-IDRI with LUNA16 settings",
            "reported_number_of_patients": "",
            "reported_number_of_nodules_or_ROIs": "1004 nodules; 450 positive",
            "reported_train_val_test_counts": "LUNA16 10-fold split; runs use 9 folds train and 1 fold test; paper evaluates folds 1-5.",
            "reported_fold_count": "10; reported folds 1-5",
            "reported_split_ratio": "9 folds train / 1 fold test",
            "patient_level_split_yes_no_unknown": "unknown",
            "nodule_level_split_yes_no_unknown": "unknown",
            "exact_split_ids_available_yes_no": "no local split file found",
            "exact_split_file_path_if_any": "",
            "inclusion_criteria": "CTs with slice thickness greater than 3 mm, inconsistent slice spacing, or missing slices removed.",
            "exclusion_criteria": "Not fully specified beyond LUNA16 settings.",
            "malignancy_score_label_rule": "Not explicitly stated in local PDF.",
            "ambiguous_score_handling": "Not explicitly stated in local PDF.",
            "reader_count_requirement": "Not explicitly stated in local PDF.",
            "multi_reader_score_aggregation": "Not explicitly stated in local PDF.",
            "nodule_size_requirement": "Not explicitly stated for malignancy classification beyond LUNA16 settings.",
            "ROI_patch_size": "32x32x32 nodule input padded to 36x36x36 and randomly cropped to 32x32x32.",
            "HU_window_or_clipping": "Not explicitly stated in local PDF.",
            "resampling_spacing": "LUNA16 settings mentioned, exact current reproduction unavailable locally.",
            "normalization": "Not explicitly stated in local PDF.",
            "augmentation": "Horizontal, vertical, and z-axis flips.",
            "architecture_specific_features": "Neural architecture search, CBAM, A-Softmax, ensemble inference.",
            "uses_multiview": "no",
            "uses_radiomics": "no",
            "uses_ensemble": "yes",
            "uses_curriculum_learning": "no",
            "uses_label_noise_modeling": "no",
            "uses_relabeling_or_pathology": "no",
            "direct_reproducibility_class": "C_insufficient_protocol_detail",
        },
        {
            "study_name": STUDIES["mvdar"]["study_name"],
            "year": "2021",
            "venue": "IEEE TMI preprint",
            "available_resource_files": f"{available['mvdar']}; {STUDIES['mvdar']['text']}",
            "task_type": "five-class",
            "reported_metrics": "LIDC-IDRI five-class MV-DAR accuracy 74.57+-0.04, AUC 83.13+-0.06, recall 58.29+-0.15, F1 56.36+-0.12.",
            "reported_AUROC": "0.8313",
            "reported_ACC": "0.7457",
            "reported_Sensitivity": "0.5829 recall macro/average",
            "reported_Specificity": "",
            "reported_F1": "0.5636",
            "reported_AUPRC_if_available": "",
            "dataset_name_used": "LIDC-IDRI; LUNGx for external extension",
            "reported_number_of_patients": "1018 CT scans",
            "reported_number_of_nodules_or_ROIs": "2568 nodules; CR-Set 394, IC-Set 1408, LR-Set 766",
            "reported_train_val_test_counts": "Five-fold CV on CR-Set; 10% of training data for validation; IC-Set and LR-Set used as external training data.",
            "reported_fold_count": "5",
            "reported_split_ratio": "5-fold CV on CR-Set; 10% train validation",
            "patient_level_split_yes_no_unknown": "unknown",
            "nodule_level_split_yes_no_unknown": "unknown_or_nodule_level",
            "exact_split_ids_available_yes_no": "no local split file found",
            "exact_split_file_path_if_any": "",
            "inclusion_criteria": "Nodules >3 mm; annotations divided into CR, IC, and LR sets by consistency and reader count.",
            "exclusion_criteria": "Non-nodules and nodules <3 mm not used for malignancy prediction.",
            "malignancy_score_label_rule": "Five-class malignancy score 1-5; CR-Set consistently annotated, IC-Set inconsistent multi-reader labels, LR-Set single-reader labels.",
            "ambiguous_score_handling": "IC-Set and LR-Set are intentionally modeled as ambiguous/unreliable training data.",
            "reader_count_requirement": "CR/IC multiple readers; LR one reader.",
            "multi_reader_score_aggregation": "No binary aggregation; five-class candidate labels modeled by divide-and-rule.",
            "nodule_size_requirement": ">3 mm",
            "ROI_patch_size": "64x64x64 cube; axial/sagittal/coronal 2D patches resized to 224x224.",
            "HU_window_or_clipping": "Not explicitly stated in extracted text.",
            "resampling_spacing": "1.0x1.0x1.0 mm3",
            "normalization": "Not explicitly stated in extracted text.",
            "augmentation": "Random horizontal/vertical flips and rotation from -90 to 90 degrees.",
            "architecture_specific_features": "Multi-view DAR, EfficientNet-B0, Prd-Net/CF-Net/LR-Net, attention transfer.",
            "uses_multiview": "yes",
            "uses_radiomics": "no",
            "uses_ensemble": "no",
            "uses_curriculum_learning": "no",
            "uses_label_noise_modeling": "yes",
            "uses_relabeling_or_pathology": "no",
            "direct_reproducibility_class": "D_not_compatible_with_current_data",
        },
    ]


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(resources: Dict[str, List[str]], manifest_info: Dict[str, Any]) -> None:
    rows = extraction_rows(manifest_info)
    write_csv(PAPER_DIR / "literature_protocol_extraction_rerun.csv", rows)

    inventory_lines = [
        "# Literature Resource Inventory Rerun",
        "",
        "Date: 2026-06-17",
        "",
        "Guardrails: paper_v9 was not modified; existing fair/strict/protocol experiment outputs were not modified; no existing metrics.json or predictions.csv was modified.",
        "",
        "## Found Local Resources",
        "",
        "| Study | PDF | Supplement | Code/README | Split/fold files | Exact IDs | Protocol information |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| ProCAN | {STUDIES['procan']['pdf']} | Not found | Not found | Not found | No | PDF provides binary label rule, sample count, preprocessing, augmentation, and 10-fold CV, but no exact split IDs. |",
        f"| NASLung | {STUDIES['naslung']['pdf']} | Not found | GitHub URL appears in PDF but no local code checkout found | Not found locally | No | PDF provides LUNA16 setting, sample count, folds 1-5 report, preprocessing input size, and metrics, but not explicit malignancy label rule. |",
        f"| MV-DAR | {STUDIES['mvdar']['pdf']} | Not found | Not found | Not found | No | PDF provides five-class CR/IC/LR protocol, set sizes, preprocessing, and five-fold CV; not a current binary benchmark. |",
        "",
        "## Files Matching Resource Scan",
        "",
    ]
    for group, files in resources.items():
        inventory_lines.append(f"### {group}")
        if not files:
            inventory_lines.append("")
            inventory_lines.append("None found.")
            inventory_lines.append("")
            continue
        inventory_lines.append("")
        for file in files[:200]:
            inventory_lines.append(f"- {file}")
        if len(files) > 200:
            inventory_lines.append(f"- ... {len(files) - 200} additional files omitted")
        inventory_lines.append("")
    inventory_lines.extend(
        [
            "## ProCAN Protocol-Matched Cohort Available In Current ROI Manifest",
            "",
            f"- Included samples: {manifest_info['base_n']}",
            f"- Patients: {manifest_info['base_patients']}",
            f"- Positives: {manifest_info['base_positive']}",
            f"- Negatives: {manifest_info['base_negative']}",
            f"- Prevalence: {manifest_info['base_prevalence']:.3f}",
            f"- Exclusions: `{json.dumps(manifest_info['excluded'], sort_keys=True)}`",
            "",
            "This differs from the paper-reported 848 nodules (442 benign, 406 malignant), so the run is protocol-matched only, not exact reproduction.",
        ]
    )
    (PAPER_DIR / "LITERATURE_RESOURCE_INVENTORY_RERUN.md").write_text("\n".join(inventory_lines) + "\n", encoding="utf-8")

    extraction_lines = [
        "# Literature Protocol Extraction Report Rerun",
        "",
        "## Summary",
        "",
        "Three local PDFs were found and converted to text for extraction:",
        "",
        f"- ProCAN: `{STUDIES['procan']['pdf'].name}`",
        f"- NASLung: `{STUDIES['naslung']['pdf'].name}`",
        f"- MV-DAR/Liao: `{STUDIES['mvdar']['pdf'].name}`",
        "",
        "## Reproducibility Classes",
        "",
        "| Study | Class | Rationale |",
        "| --- | --- | --- |",
        "| ProCAN | B_protocol_reproducible_no_exact_split | Label rule, reader requirement, sample count, preprocessing, and 10-fold CV are stated; exact fold IDs are not available. |",
        "| NASLung | C_insufficient_protocol_detail | LUNA16 split and sample count are stated, but the local PDF does not explicitly state the malignancy-score label rule and no local code/split file was found. |",
        "| MV-DAR | D_not_compatible_with_current_data | The main task is five-class ambiguous-label learning with CR/IC/LR sets and multi-view inputs, not the current hard-BCE binary fixed-backbone benchmark. |",
        "",
        "## Training Eligibility",
        "",
        "Only ProCAN enters manifest construction and training. NASLung and MV-DAR are retained for discussion and protocol contrast only.",
    ]
    (PAPER_DIR / "LITERATURE_PROTOCOL_EXTRACTION_REPORT_RERUN.md").write_text("\n".join(extraction_lines) + "\n", encoding="utf-8")

    selection_lines = [
        "# Stage C Protocol Selection Rerun",
        "",
        "## Selected For Training",
        "",
        "Selected protocol: `procan_median3plus_patient_cv10`.",
        "",
        "- Reproduction type: protocol-matched reproduction, not exact split reproduction.",
        "- Exact split IDs: not available locally.",
        "- Primary split: conservative patient-level 10-fold CV.",
        "- Additional manifest: paper-style nodule-level 10-fold CV, marked leakage-sensitive and not used as the main conclusion by default.",
        f"- Current project cohort: {manifest_info['base_n']} samples, {manifest_info['base_positive']} positive, {manifest_info['base_negative']} negative, prevalence {manifest_info['base_prevalence']:.1%}, {manifest_info['base_patients']} patients.",
        "- Paper cohort: 848 nodules, 406 malignant, 442 benign.",
        "",
        "This protocol is suitable as the high-performance sanity benchmark because it is a clean binary LIDC-IDRI protocol with an explicit reader-count rule, median-label rule, reported sample count, and reported 10-fold CV.",
        "",
        "## Not Selected For Training",
        "",
        "- NASLung: not selected because the local PDF does not explicitly state the malignancy-score label rule and no local NAS-Lung code or fold file was found.",
        "- MV-DAR: not selected as high-AUROC binary sanity benchmark because its main LIDC-IDRI experiment is five-class ambiguous-label learning with CR/IC/LR sets and multi-view architecture.",
    ]
    (PAPER_DIR / "STAGE_C_PROTOCOL_SELECTION_RERUN.md").write_text("\n".join(selection_lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dirs()
    resources = find_resource_files()
    manifest_info = build_procan_manifests()
    update_experiment_modes()
    write_reports(resources, manifest_info)
    print(json.dumps(manifest_info, indent=2))


if __name__ == "__main__":
    main()
