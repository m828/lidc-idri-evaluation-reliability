#!/usr/bin/env python3
"""Protocol emulation analysis for fixed-backbone prediction outputs (evaluation-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_PROTOCOL = ROOT / "outputs" / "paper_protocol_v1"
OUT_EMU = ROOT / "outputs" / "protocol_emulation_v1"

INPUTS: List[Tuple[str, Path]] = [
    ("manifest_primary_clean", ROOT / "outputs/experiments_fair_v1/manifests/master_cleanv1_split.csv"),
    ("manifest_2plus", ROOT / "outputs/experiments_fair_v1/manifests/master_2plus_reader_split.csv"),
    ("manifest_strict_clear", ROOT / "outputs/experiments_strict_v1/manifests/master_strict_clear_split.csv"),
]

PREDICTIONS: Dict[str, Path] = {
    "hard-BCE primary": ROOT / "outputs/experiments_fair_v1/fair_hard_bce_cleanv1/predictions.csv",
    "soft-BCE primary": ROOT / "outputs/experiments_fair_v1/fair_soft_bce_cleanv1/predictions.csv",
    "soft-MSE primary": ROOT / "outputs/experiments_fair_v1/fair_soft_mse_cleanv1/predictions.csv",
    "multitask primary": ROOT / "outputs/experiments_fair_v1/fair_multitask_cleanv1/predictions.csv",
    "hard-BCE 2+": ROOT / "outputs/experiments_fair_v1/fair_hard_bce_2plus/predictions.csv",
    "soft-BCE 2+": ROOT / "outputs/experiments_fair_v1/fair_soft_bce_2plus/predictions.csv",
    "uncertainty-weighted BCE 2+": ROOT / "outputs/experiments_fair_v1/fair_uncertainty_bce_2plus/predictions.csv",
    "multitask 2+": ROOT / "outputs/experiments_fair_v1/fair_multitask_2plus/predictions.csv",
    "strict hard-BCE": ROOT / "outputs/experiments_strict_v1/strict_hard_bce_cleanv1/predictions.csv",
    "strict multitask": ROOT / "outputs/experiments_strict_v1/strict_multitask_cleanv1/predictions.csv",
}

MANIFEST_BY_MODEL_GROUP = {
    "hard-BCE primary": "manifest_primary_clean",
    "soft-BCE primary": "manifest_primary_clean",
    "soft-MSE primary": "manifest_primary_clean",
    "multitask primary": "manifest_primary_clean",
    "hard-BCE 2+": "manifest_2plus",
    "soft-BCE 2+": "manifest_2plus",
    "uncertainty-weighted BCE 2+": "manifest_2plus",
    "multitask 2+": "manifest_2plus",
    "strict hard-BCE": "manifest_strict_clear",
    "strict multitask": "manifest_strict_clear",
}


REQ_FIELDS = [
    "sample_id",
    "patient_id",
    "series_uid",
    "patch_path",
    "score_mean",
    "score_std",
    "reader_scores",
    "num_reader_annotations",
    "label_binary_midpoint",
    "label_strict",
    "soft_label",
    "split",
    "y_true",
    "y_prob",
]

FIELD_ALIASES = {
    "sample_id": ("sample_id",),
    "patient_id": ("patient_id",),
    "series_uid": ("series_uid", "seriesuid"),
    "patch_path": ("patch_path", "patch", "patch_file", "path"),
    "score_mean": ("score_mean", "score"),
    "score_std": ("score_std", "std_score", "score_stddev"),
    "reader_scores": ("reader_scores", "reader_score", "reader_scores_list"),
    "num_reader_annotations": ("num_reader_annotations", "reader_count", "num_readers", "n_readers"),
    "label_binary_midpoint": ("label_binary_midpoint", "y_true_binary", "binary_label"),
    "label_strict": ("label_strict",),
    "soft_label": ("soft_label", "soft_y_true", "y_soft_true"),
    "split": ("split",),
    "y_true": ("y_true", "label", "target", "y_true_binary"),
    "y_prob": ("y_prob", "probability", "score", "y_prob_mean", "pred", "soft_y_prob"),
}


PROTO_ORDER = [
    "midpoint_full",
    "strict_clear",
    "clear_high_agreement",
    "clear_high_reader_count",
    "four_reader_clear",
    "ambiguous_midrange",
    "high_disagreement",
    "reader_count_2plus_midpoint",
    "reader_count_3plus_midpoint",
    "reader_count_4plus_midpoint",
    "balanced_midpoint_full",
    "balanced_strict_clear",
]

BOOT_PROTOCOLS = [
    "midpoint_full",
    "strict_clear",
    "clear_high_agreement",
    "clear_high_reader_count",
    "reader_count_2plus_midpoint",
    "reader_count_3plus_midpoint",
]

BOOT_MODELS = [
    "hard-BCE primary",
    "multitask primary",
    "uncertainty-weighted BCE 2+",
    "strict hard-BCE",
]


def _safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _pick_field(cols: Iterable[str], key: str) -> str:
    lower = {c.lower(): c for c in cols}
    for cand in FIELD_ALIASES.get(key, (key,)):
        if cand.lower() in lower:
            return lower[cand.lower()]
    return ""


def _metric_suite(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask]
    y_prob = y_prob[mask]
    if len(y_true) == 0:
        return {
            "auroc": np.nan,
            "auprc": np.nan,
            "auprc_lift": np.nan,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "sensitivity": np.nan,
            "specificity": np.nan,
            "precision": np.nan,
            "f1": np.nan,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "positive_prediction_rate": np.nan,
            "positives": 0,
            "negatives": 0,
            "prevalence": np.nan,
        }

    y_pred = (y_prob >= threshold).astype(int)
    positives = int(np.sum(y_true == 1))
    negatives = int(np.sum(y_true == 0))
    n = len(y_true)
    prevalence = positives / n if n > 0 else np.nan

    try:
        auroc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auroc = np.nan

    try:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
        auprc = float(np.trapz(precision_curve, recall_curve))
    except Exception:
        auprc = np.nan

    try:
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    except Exception:
        tn = fp = fn = tp = 0

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan

    try:
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        balanced_accuracy = np.nan

    return {
        "auroc": auroc,
        "auprc": auprc,
        "auprc_lift": (auprc - prevalence) if np.isfinite(auprc) and np.isfinite(prevalence) else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": balanced_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "positive_prediction_rate": float(y_pred.mean()),
        "positives": positives,
        "negatives": negatives,
        "prevalence": prevalence,
    }


def _balanced_sample_indices(df: pd.DataFrame, label_col: str, repeats: int = 100, seed: int = 42) -> List[pd.Index]:
    if len(df) == 0:
        return []
    y = pd.to_numeric(df[label_col], errors="coerce")
    pos = df.index[y >= 0.5]
    neg = df.index[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return []
    n = min(len(pos), len(neg))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeats):
        sel = np.concatenate([rng.choice(pos, size=n, replace=False), rng.choice(neg, size=n, replace=False)])
        out.append(pd.Index(sel))
    return out


def _protocol_prob_summary(probs: pd.Series) -> Dict[str, float]:
    p = _safe_num(probs).dropna().to_numpy()
    if len(p) == 0:
        return {
            "prob_mean": np.nan,
            "prob_std": np.nan,
            "prob_min": np.nan,
            "prob_max": np.nan,
            "prob_p5": np.nan,
            "prob_p10": np.nan,
            "prob_p25": np.nan,
            "prob_p50": np.nan,
            "prob_p75": np.nan,
            "prob_p90": np.nan,
            "prob_p95": np.nan,
        }
    return {
        "prob_mean": float(np.mean(p)),
        "prob_std": float(np.std(p)),
        "prob_min": float(np.min(p)),
        "prob_max": float(np.max(p)),
        "prob_p5": float(np.quantile(p, 0.05)),
        "prob_p10": float(np.quantile(p, 0.10)),
        "prob_p25": float(np.quantile(p, 0.25)),
        "prob_p50": float(np.quantile(p, 0.50)),
        "prob_p75": float(np.quantile(p, 0.75)),
        "prob_p90": float(np.quantile(p, 0.90)),
        "prob_p95": float(np.quantile(p, 0.95)),
    }


def _patient_cluster_bootstrap(
    df: pd.DataFrame,
    label_col: str,
    n_boot: int = 1000,
    threshold: float = 0.5,
) -> Dict[str, float]:
    if len(df) == 0:
        return {
            "n_boot": n_boot,
            "n_boot_valid": 0,
            "n_boot_skipped": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }

    patient_ids = df["patient_id"].astype(str).unique()
    if len(patient_ids) == 0:
        return {
            "n_boot": n_boot,
            "n_boot_valid": 0,
            "n_boot_skipped": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }

    y_prob = _safe_num(df["y_prob_norm"]).to_numpy()
    y_eval = _safe_num(df[label_col]).to_numpy()
    pats = df["patient_id"].astype(str).to_numpy()

    # precompute patient->row positions
    pat_to_rows = {p: np.where(pats == p)[0] for p in patient_ids}

    rng = np.random.default_rng(2026)
    stats = []
    skipped = 0
    for _ in range(n_boot):
        sampled_patients = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        idx = np.concatenate([pat_to_rows[p] for p in sampled_patients])
        y = y_eval[idx]
        p = y_prob[idx]
        m = _metric_suite(y, p, threshold=threshold)
        if not np.isfinite(m["prevalence"]):
            skipped += 1
            continue
        if m["positives"] == 0 or m["negatives"] == 0:
            skipped += 1
            continue
        stats.append((m["auroc"], m["auprc"], m["auprc_lift"], m["accuracy"], m["balanced_accuracy"], m["sensitivity"], m["specificity"], m["precision"], m["f1"]))

    arr = np.asarray(stats, dtype=float)
    if arr.size == 0:
        return {
            "n_boot": n_boot,
            "n_boot_valid": 0,
            "n_boot_skipped": skipped,
            "mean": np.nan,
            "std": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }
    # caller computes per-metric from returned vectorized draws
    return {"arr": arr, "n_boot": n_boot, "n_boot_valid": len(arr), "n_boot_skipped": skipped}


def main() -> None:
    OUT_PROTOCOL.mkdir(parents=True, exist_ok=True)
    OUT_EMU.mkdir(parents=True, exist_ok=True)

    # ----------------- Phase 1: Input inventory -----------------
    inv_rows = []
    files_to_check = [(n, p) for n, p in INPUTS] + [(n, p) for n, p in PREDICTIONS.items()]
    for name, path in files_to_check:
        exists = path.exists()
        if exists:
            df = pd.read_csv(path)
            mapping = {req: _pick_field(df.columns, req) for req in REQ_FIELDS}
            missing = [k for k, v in mapping.items() if not v]
        else:
            df = None
            mapping = {req: "" for req in REQ_FIELDS}
            missing = ["all"]
        inv_rows.append(
            {
                "artifact": name,
                "path": str(path),
                "exists": exists,
                "num_rows": int(len(df)) if df is not None else 0,
                **{f"mapped_{k}": mapping[k] for k in REQ_FIELDS},
                "missing_required": "; ".join(missing),
            }
        )
    inv_df = pd.DataFrame(inv_rows)
    inv_md = [
        "# PROTOCOL INPUT INVENTORY",
        "",
        "| artifact | path | exists | num_rows | sample_id | patient_id | series_uid | patch_path | score_mean | score_std | reader_scores | num_reader_annotations | label_binary_midpoint | label_strict | soft_label | split | y_true/label | y_prob/probability/score | missing_required_fields |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in inv_df.iterrows():
        inv_md.append(
            "| "
            + " | ".join(
                [
                    str(row["artifact"]),
                    str(row["path"]),
                    str(row["exists"]),
                    str(row["num_rows"]),
                    str(row["mapped_sample_id"]),
                    str(row["mapped_patient_id"]),
                    str(row["mapped_series_uid"]),
                    str(row["mapped_patch_path"]),
                    str(row["mapped_score_mean"]),
                    str(row["mapped_score_std"]),
                    str(row["mapped_reader_scores"]),
                    str(row["mapped_num_reader_annotations"]),
                    str(row["mapped_label_binary_midpoint"]),
                    str(row["mapped_label_strict"]),
                    str(row["mapped_soft_label"]),
                    str(row["mapped_split"]),
                    str(row["mapped_y_true"]),
                    str(row["mapped_y_prob"]),
                    str(row["missing_required"]),
                ]
            )
            + " |"
        )
    inv_md.extend(
        [
            "",
            "备注：字段名为“映射列名=原始字段名”；空值表示该文件中未找到该字段。",
        ]
    )
    (OUT_PROTOCOL / "PROTOCOL_INPUT_INVENTORY.md").write_text("\n".join(inv_md), encoding="utf-8")

    # ----------------- Phase 2: load manifests -----------------
    manifests: Dict[str, pd.DataFrame] = {}
    for name, path in INPUTS:
        if not path.exists():
            raise FileNotFoundError(f"manifest missing: {path}")
        df = pd.read_csv(path)
        df["sample_id"] = df["sample_id"].astype(str)
        df["patient_id"] = df["patient_id"].astype(str)
        df["split"] = df["split"].astype(str)
        df["score_mean"] = _safe_num(df["score_mean"])
        df["score_std"] = _safe_num(df["score_std"]) if "score_std" in df.columns else np.nan
        df["num_reader_annotations"] = _safe_num(df["num_reader_annotations"]) if "num_reader_annotations" in df.columns else np.nan
        if "label_binary_midpoint" in df.columns:
            df["label_binary_midpoint"] = _safe_num(df["label_binary_midpoint"])
        else:
            df["label_binary_midpoint"] = np.nan
        if "label_strict" in df.columns:
            df["label_strict"] = _safe_num(df["label_strict"])
        else:
            df["label_strict"] = np.nan
        df["midpoint_label"] = (df["score_mean"] >= 3).astype(float)
        strict = pd.Series(np.nan, index=df.index, dtype=float)
        strict.loc[df["score_mean"] <= 2] = 0.0
        strict.loc[df["score_mean"] >= 4] = 1.0
        df["strict_label_derived"] = strict
        df["ambiguous_midrange"] = (df["score_mean"] > 2) & (df["score_mean"] < 4)
        manifests[name] = df

    clean = manifests["manifest_primary_clean"]
    clean_test = clean[clean["split"].eq("test")].copy()

    protocols: Dict[str, pd.Series] = {}
    protocols["midpoint_full"] = clean["split"].eq("test")
    protocols["strict_clear"] = protocols["midpoint_full"] & clean["strict_label_derived"].notna()
    protocols["clear_high_agreement"] = protocols["strict_clear"] & (clean["num_reader_annotations"] >= 2) & (clean["score_std"] <= 0.5)
    protocols["clear_high_reader_count"] = protocols["strict_clear"] & (clean["num_reader_annotations"] >= 3)
    protocols["four_reader_clear"] = protocols["strict_clear"] & (clean["num_reader_annotations"] >= 4)
    protocols["ambiguous_midrange"] = protocols["midpoint_full"] & clean["ambiguous_midrange"]
    protocols["high_disagreement"] = protocols["midpoint_full"] & (clean["num_reader_annotations"] >= 2) & (clean["score_std"] > 0.5)
    protocols["reader_count_2plus_midpoint"] = protocols["midpoint_full"] & (clean["num_reader_annotations"] >= 2)
    protocols["reader_count_3plus_midpoint"] = protocols["midpoint_full"] & (clean["num_reader_annotations"] >= 3)
    protocols["reader_count_4plus_midpoint"] = protocols["midpoint_full"] & (clean["num_reader_annotations"] >= 4)
    protocols["balanced_midpoint_full"] = protocols["midpoint_full"]
    protocols["balanced_strict_clear"] = protocols["strict_clear"]

    protocol_desc = {
        "midpoint_full": ("any", "score_mean any", "midpoint (>=3)", True, "Primary cohort test, midpoint binary"),
        "strict_clear": ("any", "score_mean <=2 or >=4", "strict", True, "Clear cases only"),
        "clear_high_agreement": ("num_reader_annotations >=2", "strict + score_std <=0.5", "strict", True, "Clear + better reader agreement"),
        "clear_high_reader_count": ("num_reader_annotations >=3", "strict", "strict", True, "Clear + reader-count filter"),
        "four_reader_clear": ("num_reader_annotations >=4", "strict", "strict", True, "Strict + at least 4 readers"),
        "ambiguous_midrange": ("any", "2 < score_mean < 4", "midpoint (exploratory only)", False, "Not reliable binary"),
        "high_disagreement": ("num_reader_annotations >=2", "score_std >0.5", "midpoint (exploratory)", False, "Not reliable binary"),
        "reader_count_2plus_midpoint": ("num_reader_annotations >=2", "any", "midpoint", True, "Reader-count filtered + midpoint"),
        "reader_count_3plus_midpoint": ("num_reader_annotations >=3", "any", "midpoint", True, "Reader-count filtered + midpoint"),
        "reader_count_4plus_midpoint": ("num_reader_annotations >=4", "any", "midpoint", True, "Reader-count filtered + midpoint"),
        "balanced_midpoint_full": ("any", "strict balancing applied", "midpoint", True, "100 repeats, 1:1 pos/neg"),
        "balanced_strict_clear": ("any", "strict balancing applied", "strict", True, "100 repeats, 1:1 pos/neg"),
    }

    # cohort summary for first pass with deterministic one-time counts
    cohort_rows = []
    for pname in PROTO_ORDER:
        if pname in ("balanced_midpoint_full", "balanced_strict_clear"):
            subset = clean.loc[protocols[pname]].copy()
            if pname == "balanced_midpoint_full":
                label_col = "midpoint_label"
                y = subset[label_col]
            else:
                label_col = "strict_label_derived"
                y = subset[label_col]
            y = y.dropna()
            n1 = int((y == 1).sum())
            n0 = int((y == 0).sum())
            bal = min(n1, n0) * 2 if (n1 > 0 and n0 > 0) else 0
            if bal > 0:
                rng = np.random.default_rng(42)
                if pname == "balanced_midpoint_full":
                    pos = subset.index[subset["midpoint_label"] == 1]
                    neg = subset.index[subset["midpoint_label"] == 0]
                else:
                    pos = subset.index[subset["strict_label_derived"] == 1]
                    neg = subset.index[subset["strict_label_derived"] == 0]
                sel = np.concatenate([rng.choice(pos, size=min(n1, n0), replace=False), rng.choice(neg, size=min(n1, n0), replace=False)])
                patients = int(subset.loc[sel, "patient_id"].nunique())
            else:
                patients = 0
            cohort_rows.append(
                {
                    "protocol_name": pname,
                    "n": bal,
                    "patients": patients,
                    "positives": bal // 2 if bal else 0,
                    "negatives": bal // 2 if bal else 0,
                    "prevalence": 0.5 if bal else np.nan,
                    "reader_count_rule": protocol_desc[pname][0],
                    "score_rule": protocol_desc[pname][1],
                    "label_rule": protocol_desc[pname][2],
                    "is_binary_evaluable": protocol_desc[pname][3],
                    "notes": protocol_desc[pname][4],
                }
            )
            continue

        subset = clean.loc[protocols[pname]]
        if pname in ("strict_clear", "clear_high_agreement", "clear_high_reader_count", "four_reader_clear"):
            y = subset["strict_label_derived"]
        else:
            y = subset["midpoint_label"]
        y = y.dropna()
        n = int(len(y))
        patients = int(subset.loc[y.index, "patient_id"].nunique()) if n > 0 else 0
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        prev = (pos / n) if n > 0 else np.nan
        cohort_rows.append(
            {
                "protocol_name": pname,
                "n": n,
                "patients": patients,
                "positives": pos,
                "negatives": neg,
                "prevalence": prev,
                "reader_count_rule": protocol_desc[pname][0],
                "score_rule": protocol_desc[pname][1],
                "label_rule": protocol_desc[pname][2],
                "is_binary_evaluable": protocol_desc[pname][3],
                "notes": protocol_desc[pname][4],
            }
        )
    cohort_summary = pd.DataFrame(cohort_rows)
    cohort_summary.to_csv(OUT_PROTOCOL / "protocol_cohort_summary.csv", index=False)

    # ----------------- load prediction tables -----------------
    pred_dfs: Dict[str, pd.DataFrame] = {}
    for model_name, path in PREDICTIONS.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["sample_id"] = df["sample_id"].astype(str)
        df["patient_id"] = df["patient_id"].astype(str)
        df["split"] = df["split"].astype(str)
        df["y_true_binary_norm"] = pd.to_numeric(df.get("y_true_binary", df.get("y_true")), errors="coerce")
        df["y_prob_norm"] = pd.to_numeric(df["y_prob"], errors="coerce") if "y_prob" in df.columns else np.nan
        df["threshold_norm"] = pd.to_numeric(df["threshold"], errors="coerce") if "threshold" in df.columns else 0.5

        base_name = MANIFEST_BY_MODEL_GROUP[model_name]
        base = manifests[base_name][["sample_id", "score_mean", "score_std", "num_reader_annotations", "split"]].copy()
        merged = df.merge(base, on="sample_id", how="left", suffixes=("", "_meta"))
        if merged["score_mean"].isna().all():
            merged = df.merge(base, on=["sample_id", "patient_id"], how="left", suffixes=("", "_meta"))
        merged["score_mean"] = _safe_num(merged["score_mean"])
        merged["score_std"] = _safe_num(merged["score_std"])
        merged["num_reader_annotations"] = _safe_num(merged["num_reader_annotations"])
        merged["midpoint_label"] = (merged["score_mean"] >= 3).astype(float)
        strict = pd.Series(np.nan, index=merged.index, dtype=float)
        strict.loc[merged["score_mean"] <= 2] = 0.0
        strict.loc[merged["score_mean"] >= 4] = 1.0
        merged["strict_label_derived"] = strict
        pred_dfs[model_name] = merged

    # ----------------- Phase 3: protocol evaluation -----------------
    eval_rows = []
    prob_rows = []
    protocol_repeat_stats = {pname: {} for pname in PROTO_ORDER}

    for pname in PROTO_ORDER:
        idx = set(clean.index[protocols[pname]].astype(int))
        # precompute balanced indices per protocol
        if pname == "balanced_midpoint_full":
            base_idx = clean.loc[protocols["midpoint_full"]]
            rep_sets = _balanced_sample_indices(
                base_idx,
                label_col="midpoint_label",
                repeats=100,
                seed=42,
            )
            protocol_repeat_stats[pname] = {"label": "midpoint_label", "indices": rep_sets, "type": "balanced"}
        elif pname == "balanced_strict_clear":
            base_idx = clean.loc[protocols["strict_clear"]]
            rep_sets = _balanced_sample_indices(
                base_idx,
                label_col="strict_label_derived",
                repeats=100,
                seed=42,
            )
            protocol_repeat_stats[pname] = {"label": "strict_label_derived", "indices": rep_sets, "type": "balanced"}
        else:
            protocol_repeat_stats[pname] = {
                "label": "strict_label_derived" if pname in ("strict_clear", "clear_high_agreement", "clear_high_reader_count", "four_reader_clear") else "midpoint_label",
                "indices": [],
                "type": "single",
            }

        for model_name, df in pred_dfs.items():
            # enforce test only by both prediction split and clean manifest split
            dsub = df[df["split"].eq("test")].copy()
            dsub = dsub[dsub["sample_id"].isin(set(clean.loc[clean["split"].eq("test"), "sample_id"])]
            dsub = dsub[dsub["sample_id"].isin(set(clean.loc[clean.index.tolist(), "sample_id"]))].copy()
            # intersect protocol set
            protocol_filter = dsub["sample_id"].isin([str(clean.loc[i, "sample_id"]) for i in idx])
            dsub = dsub.loc[protocol_filter].copy()
            if dsub.empty:
                continue

            if protocol_repeat_stats[pname]["type"] == "single":
                label_col = protocol_repeat_stats[pname]["label"]
                dsub = dsub[dsub[label_col].isin([0.0, 1.0])].copy()
                if dsub.empty:
                    continue
                m = _metric_suite(dsub[label_col].to_numpy(), dsub["y_prob_norm"].to_numpy(), threshold=0.5)
                row = {
                    "protocol_name": pname,
                    "model": model_name,
                    "n": int(len(dsub)),
                    "patients": int(dsub["patient_id"].nunique()),
                    "positives": m["positives"],
                    "negatives": m["negatives"],
                    "prevalence": m["prevalence"],
                    "auroc": m["auroc"],
                    "auprc": m["auprc"],
                    "auprc_lift": m["auprc_lift"],
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "sensitivity": m["sensitivity"],
                    "specificity": m["specificity"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                    "tn": m["tn"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tp": m["tp"],
                    "positive_prediction_rate": m["positive_prediction_rate"],
                    "threshold_fixed": 0.5,
                    "threshold_selected": float(np.nanmedian(dsub["threshold_norm"])) if dsub["threshold_norm"].notna().any() else 0.5,
                }
                # set non-reliable protocol metrics as exploratory-only in binary-only table
                row["is_binary_evaluable"] = protocol_desc[pname][3]
                row["metric_scope"] = "main" if row["is_binary_evaluable"] else "exploratory"
                eval_rows.append(row)
            else:
                # balanced repeat protocol: keep mean and std only
                rep_stats = protocol_repeat_stats[pname]["indices"]
                if not rep_stats:
                    continue
                label_col = protocol_repeat_stats[pname]["label"]
                per_metric: Dict[str, List[float]] = {}
                per_row = []
                for rep_idx in rep_stats:
                    rep_sample = dsub.loc[dsub.index.intersection(rep_idx.astype(str),)].copy()
                # safer explicit repeat by sample_id mapping
                metrics_accum = []
                for rep_idx in rep_stats:
                    d_rep = dsub.iloc[rep_idx].copy()
                    d_rep = d_rep[d_rep[label_col].isin([0.0, 1.0])].copy()
                    if len(d_rep) == 0:
                        continue
                    m = _metric_suite(d_rep[label_col].to_numpy(), d_rep["y_prob_norm"].to_numpy(), threshold=0.5)
                    metrics_accum.append(m)
                if not metrics_accum:
                    continue
                for key in [
                    "auroc",
                    "auprc",
                    "auprc_lift",
                    "accuracy",
                    "balanced_accuracy",
                    "sensitivity",
                    "specificity",
                    "precision",
                    "f1",
                ]:
                    per_metric[key] = [x[key] for x in metrics_accum]
                m0 = metrics_accum[-1]
                row = {
                    "protocol_name": pname,
                    "model": model_name,
                    "n": int(np.mean([x["positives"] + x["negatives"] for x in metrics_accum])),
                    "patients": int(np.mean([x["positives"] + x["negatives"] for x in metrics_accum])),
                    "positives": int(np.mean([x["positives"] for x in metrics_accum])),
                    "negatives": int(np.mean([x["negatives"] for x in metrics_accum])),
                    "prevalence": float(np.mean([x["prevalence"] for x in metrics_accum])),
                    "auroc": float(np.mean(per_metric["auroc"])),
                    "auprc": float(np.mean(per_metric["auprc"])),
                    "auprc_lift": float(np.mean(per_metric["auprc_lift"])),
                    "accuracy": float(np.mean(per_metric["accuracy"])),
                    "balanced_accuracy": float(np.mean(per_metric["balanced_accuracy"])),
                    "sensitivity": float(np.mean(per_metric["sensitivity"])),
                    "specificity": float(np.mean(per_metric["specificity"])),
                    "precision": float(np.mean(per_metric["precision"])),
                    "f1": float(np.mean(per_metric["f1"])),
                    "tn": int(np.round(np.mean([x["tn"] for x in metrics_accum]))),
                    "fp": int(np.round(np.mean([x["fp"] for x in metrics_accum]))),
                    "fn": int(np.round(np.mean([x["fn"] for x in metrics_accum]))),
                    "tp": int(np.round(np.mean([x["tp"] for x in metrics_accum]))),
                    "positive_prediction_rate": float(np.mean([x["positive_prediction_rate"] for x in metrics_accum])),
                    "auroc_std": float(np.std(per_metric["auroc"])),
                    "auprc_std": float(np.std(per_metric["auprc"])),
                    "auprc_lift_std": float(np.std(per_metric["auprc_lift"])),
                    "accuracy_std": float(np.std(per_metric["accuracy"])),
                    "balanced_accuracy_std": float(np.std(per_metric["balanced_accuracy"])),
                    "sensitivity_std": float(np.std(per_metric["sensitivity"])),
                    "specificity_std": float(np.std(per_metric["specificity"])),
                    "precision_std": float(np.std(per_metric["precision"])),
                    "f1_std": float(np.std(per_metric["f1"])),
                    "threshold_fixed": 0.5,
                    "threshold_selected": float(np.nanmedian(dsub["threshold_norm"])) if dsub["threshold_norm"].notna().any() else 0.5,
                    "is_binary_evaluable": True,
                    "metric_scope": "main",
                }
                eval_rows.append(row)

            p_summary = _protocol_prob_summary(dsub["y_prob_norm"])
            p_row = {
                "protocol_name": pname,
                "model": model_name,
                **p_summary,
                "n": int(len(dsub)),
                "patients": int(dsub["patient_id"].nunique()),
                "positives": int(np.sum(dsub[protocol_repeat_stats[pname]["label"]] == 1)) if protocol_repeat_stats[pname]["label"] else 0,
                "negatives": int(np.sum(dsub[protocol_repeat_stats[pname]["label"]] == 0)) if protocol_repeat_stats[pname]["label"] else 0,
                "prevalence": float(np.mean(dsub[protocol_repeat_stats[pname]["label"]] == 1)) if protocol_repeat_stats[pname]["label"] else np.nan,
                "is_binary_evaluable": protocol_desc[pname][3],
                "metric_scope": "main" if protocol_desc[pname][3] else "exploratory",
                "notes": protocol_desc[pname][4],
            }
            prob_rows.append(p_row)

    eval_df = pd.DataFrame(eval_rows)
    prob_df = pd.DataFrame(prob_rows)
    eval_df.to_csv(OUT_PROTOCOL / "protocol_eval_results.csv", index=False)
    prob_df.to_csv(OUT_PROTOCOL / "protocol_probability_summary.csv", index=False)
    eval_df.to_csv(OUT_EMU / "protocol_eval_results.csv", index=False)
    prob_df.to_csv(OUT_EMU / "protocol_probability_summary.csv", index=False)

    # binary-only (main protocols + exploratory rows for ambiguous / high_disagreement)
    binary_rows = eval_df[eval_df["is_binary_evaluable"] | (eval_df["metric_scope"].eq("exploratory"))].copy()
    binary_rows.to_csv(OUT_PROTOCOL / "protocol_eval_results_binary_only.csv", index=False)
    binary_rows.to_csv(OUT_EMU / "protocol_eval_results_binary_only.csv", index=False)

    # ----------------- Phase 4: patient-clustered bootstrap -----------------
    metric_keys = ["auroc", "auprc", "auprc_lift", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1"]
    boot_rows = []
    for model_name in BOOT_MODELS:
        if model_name not in pred_dfs:
            continue
        dfull = pred_dfs[model_name]
        dfull = dfull[dfull["split"].eq("test")].copy()
        for pname in BOOT_PROTOCOLS:
            idx = set(clean.index[protocols[pname]].astype(int))
            dsub = dfull[dfull["sample_id"].isin([str(clean.loc[i, "sample_id"]) for i in idx])].copy()
            if dsub.empty:
                continue
            # label choice
            if pname in ("midpoint_full", "reader_count_2plus_midpoint", "reader_count_3plus_midpoint"):
                label_col = "midpoint_label"
            else:
                label_col = "strict_label_derived"
            dsub = dsub[dsub[label_col].isin([0.0, 1.0])].copy()
            if dsub.empty:
                continue
            arr = _patient_cluster_bootstrap(dsub, label_col, n_boot=1000, threshold=0.5)
            if "arr" not in arr:
                for k in metric_keys:
                    boot_rows.append(
                        {
                            "protocol_name": pname,
                            "model": model_name,
                            "metric": k,
                            "n_boot": arr["n_boot"],
                            "n_boot_valid": arr["n_boot_valid"],
                            "n_boot_skipped": arr["n_boot_skipped"],
                            "mean": np.nan,
                            "std": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "n": int(len(dsub)),
                            "patients": int(dsub["patient_id"].nunique()),
                            "positives": int((dsub[label_col] == 1).sum()),
                            "negatives": int((dsub[label_col] == 0).sum()),
                            "prevalence": float((dsub[label_col] == 1).mean()) if len(dsub) else np.nan,
                        }
                    )
                continue
            arrm = arr["arr"]
            n_valid = arr["n_boot_valid"]
            n_skip = arr["n_boot_skipped"]
            for mi, mkey in enumerate(metric_keys):
                col = arrm[:, mi]
                # remove non-finite
                col = col[np.isfinite(col)]
                if len(col) == 0:
                    boot_rows.append(
                        {
                            "protocol_name": pname,
                            "model": model_name,
                            "metric": mkey,
                            "n_boot": arr["n_boot"],
                            "n_boot_valid": n_valid,
                            "n_boot_skipped": n_skip,
                            "mean": np.nan,
                            "std": np.nan,
                            "ci_low": np.nan,
                            "ci_high": np.nan,
                            "n": int(len(dsub)),
                            "patients": int(dsub["patient_id"].nunique()),
                            "positives": int((dsub[label_col] == 1).sum()),
                            "negatives": int((dsub[label_col] == 0).sum()),
                            "prevalence": float((dsub[label_col] == 1).mean()) if len(dsub) else np.nan,
                        }
                    )
                else:
                    boot_rows.append(
                        {
                            "protocol_name": pname,
                            "model": model_name,
                            "metric": mkey,
                            "n_boot": arr["n_boot"],
                            "n_boot_valid": n_valid,
                            "n_boot_skipped": n_skip,
                            "mean": float(np.mean(col)),
                            "std": float(np.std(col)),
                            "ci_low": float(np.percentile(col, 2.5)),
                            "ci_high": float(np.percentile(col, 97.5)),
                            "n": int(len(dsub)),
                            "patients": int(dsub["patient_id"].nunique()),
                            "positives": int((dsub[label_col] == 1).sum()),
                            "negatives": int((dsub[label_col] == 0).sum()),
                            "prevalence": float((dsub[label_col] == 1).mean()) if len(dsub) else np.nan,
                        }
                    )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_PROTOCOL / "protocol_bootstrap_ci.csv", index=False)
    boot_df.to_csv(OUT_EMU / "protocol_bootstrap_ci.csv", index=False)

    # quick summary
    summary = {
        "protocol_count": len(PROTO_ORDER),
        "pred_models": len(pred_dfs),
        "missing_files": [name for name, path in PREDICTIONS.items() if not path.exists()],
        "outputs": [
            "PROTOCOL_INPUT_INVENTORY.md",
            "protocol_cohort_summary.csv",
            "protocol_eval_results.csv",
            "protocol_eval_results_binary_only.csv",
            "protocol_probability_summary.csv",
            "protocol_bootstrap_ci.csv",
            "literature_protocol_mapping.csv",
            "LITERATURE_PROTOCOL_MAPPING.md",
            "PROTOCOL_EMULATION_REPORT.md",
            "protocol_emulation_text_for_manuscript.md",
        ],
    }
    (OUT_EMU / "analysis_execution_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
