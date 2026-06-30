#!/usr/bin/env python3
"""Build fair experiment manifests for clean_v1 and 2+ readers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL_ROI = PROJECT_ROOT / "outputs" / "full_roi_extraction" / "full_roi_manifest.csv"
DEFAULT_CONSENSUS = (
    PROJECT_ROOT / "outputs" / "consensus_clean_v1" / "consensus_lesions_clean_v1.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiments_fair_v1" / "manifests"


def _read_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manifest missing: {path}")
    return pd.read_csv(path)


def _ensure_columns(df: pd.DataFrame, columns: List[str], source_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{source_name} missing columns: {missing}")


def _resolve_paths(path_series: pd.Series) -> pd.Series:
    resolved = []
    for value in path_series.fillna(""):
        v = str(value).strip()
        if not v:
            resolved.append("")
            continue
        p = Path(v)
        if p.is_absolute():
            resolved.append(str(p))
        else:
            resolved.append(str((PROJECT_ROOT / v).resolve()))
    return pd.Series(resolved)


def _augment_from_consensus(
    base_df: pd.DataFrame,
    consensus_df: pd.DataFrame,
    on_column: str,
    required_columns: List[str],
) -> pd.DataFrame:
    """Fill required columns from consensus when missing in base manifest."""

    merged = base_df.copy()
    for col in required_columns:
        if col in merged.columns:
            continue
        if col in consensus_df.columns:
            if on_column not in merged.columns or on_column not in consensus_df.columns:
                continue
            lookup = consensus_df[[on_column, col]].dropna().drop_duplicates(on_column)
            merged = merged.merge(
                lookup,
                on=on_column,
                how="left",
                suffixes=("", f"_from_consensus"),
            )
            if f"{col}_from_consensus" in merged.columns:
                merged[col] = merged[col].where(~merged[col].isna(), merged[f"{col}_from_consensus"])
                merged = merged.drop(columns=[f"{col}_from_consensus"])
        # Keep optional columns nullable when still missing.
    return merged


def _derive_binary_midpoint(df: pd.DataFrame) -> pd.DataFrame:
    """Create label_binary_midpoint from score_mean using midpoint split at 3.0."""
    out = df.copy()
    score = pd.to_numeric(out.get("score_mean"), errors="coerce")
    if "label_binary_midpoint" not in out.columns:
        out["label_binary_midpoint"] = np.nan
    out["label_binary_midpoint"] = out["label_binary_midpoint"].where(
        ~out["label_binary_midpoint"].isna(),
        (score >= 3.0).astype(float),
    )
    return out


def _coerce_boolish(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            continue
        out[col] = out[col].apply(
            lambda v: bool(v) if isinstance(v, (bool, np.bool_)) else str(v).lower() in {"true", "1", "yes"}
            if pd.notna(v)
            else False
        )
    return out


def _filter_existing_paths(df: pd.DataFrame, path_col: str = "patch_path") -> pd.DataFrame:
    if path_col not in df.columns:
        raise ValueError("Missing patch_path column; cannot filter by image path existence.")
    exists = df[path_col].astype(str).map(lambda p: bool(p) and Path(p).is_file())
    return df.loc[exists].copy()


def _patient_level_label(df: pd.DataFrame, patient_col: str, label_col: str) -> pd.DataFrame:
    valid = df[[patient_col, label_col]].copy()
    valid = valid[pd.to_numeric(valid[label_col], errors="coerce").notna()]
    if valid.empty:
        raise ValueError("No labeled patients available for split construction.")
    by_patient = (
        valid.groupby(patient_col)[label_col]
        .apply(lambda v: int(np.round(float(np.nanmean(v.astype(float)))))
        )
        .rename("patient_label")
        .astype(int)
    )
    return by_patient


def _split_patients_stratified(
    patient_labels: pd.Series,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> Dict[str, str]:
    patients = patient_labels.index.tolist()
    labels = patient_labels.astype(int).tolist()

    label_values = set(labels)
    enough_classes = len(label_values) >= 2
    for ratio in (train_ratio, val_ratio, test_ratio):
        if not 0.0 <= ratio <= 1.0:
            raise ValueError("Split ratios must be in [0, 1].")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios should sum to 1.0.")

    if len(patients) < 3 or not enough_classes:
        rng = np.random.default_rng(seed)
        shuffled = np.array(patients)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_patients = shuffled[:n_train]
        val_patients = shuffled[n_train : n_train + n_val]
        test_patients = shuffled[n_train + n_val :]
    else:
        train_patients, temp_patients, _, temp_labels = train_test_split(
            patients,
            labels,
            test_size=(val_ratio + test_ratio),
            random_state=seed,
            stratify=labels,
        )
        val_ratio_adj = val_ratio / (val_ratio + test_ratio)
        val_patients, test_patients, _, _ = train_test_split(
            temp_patients,
            temp_labels,
            test_size=1.0 - val_ratio_adj,
            random_state=seed,
            stratify=temp_labels,
        )

    mapping = {
        **{str(pid): "train" for pid in np.asarray(train_patients).tolist()},
        **{str(pid): "val" for pid in np.asarray(val_patients).tolist()},
        **{str(pid): "test" for pid in np.asarray(test_patients).tolist()},
    }
    return mapping


def _build_split(df: pd.DataFrame, patient_col: str = "patient_id", label_col: str = "label_binary_midpoint", seed: int = 42,
                 train_ratio: float = 0.7, val_ratio: float = 0.1, test_ratio: float = 0.2) -> pd.DataFrame:
    patient_labels = _patient_level_label(df, patient_col, label_col)
    split_map = _split_patients_stratified(patient_labels, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)
    out = df.copy()
    out["split"] = out[patient_col].astype(str).map(split_map).fillna("test")
    return out


def _check_patient_leakage(df: pd.DataFrame, patient_col: str = "patient_id") -> Dict[str, int]:
    splits = ["train", "val", "test"]
    leakage = {}
    for i, s1 in enumerate(splits):
        set1 = set(df.loc[df["split"] == s1, patient_col].astype(str).tolist())
        for s2 in splits[i + 1 :]:
            set2 = set(df.loc[df["split"] == s2, patient_col].astype(str).tolist())
            overlap = set1.intersection(set2)
            leakage[f"{s1}_vs_{s2}"] = len(overlap)
    return leakage


def _cohort_stats(df: pd.DataFrame) -> Dict[str, float]:
    total = len(df)
    positives = pd.to_numeric(df["label_binary_midpoint"], errors="coerce").fillna(0).astype(int).sum()
    prevalence = (positives / total) if total > 0 else np.nan
    patient_counts = df["patient_id"].nunique()
    return {
        "num_samples": int(total),
        "num_patients": int(patient_counts),
        "num_positive": int(positives),
        "num_negative": int(total - positives),
        "positive_prevalence": float(prevalence),
    }


def _build_summary(df: pd.DataFrame, split: str, patient_col: str = "patient_id") -> Dict[str, float]:
    subset = df[df["split"] == split]
    total = len(subset)
    positives = pd.to_numeric(subset["label_binary_midpoint"], errors="coerce").fillna(0).astype(int).sum()
    return {
        "split": split,
        "num_samples": int(total),
        "num_patients": int(subset[patient_col].nunique()),
        "num_positive": int(positives),
        "num_negative": int(total - positives),
        "positive_prevalence": float((positives / total) if total > 0 else np.nan),
    }


def _save_leakage( df: pd.DataFrame, path: Path, cohort_name: str) -> None:
    leak = _check_patient_leakage(df)
    rows = [
        {"cohort": cohort_name, "pair": k, "n_patient_overlap": int(v), "status": "PASS" if v == 0 else "FAIL"}
        for k, v in sorted(leak.items())
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def _append_split_summary(summary_rows: List[Dict[str, float]], cohort_name: str, split_df: pd.DataFrame) -> None:
    global_stats = _cohort_stats(split_df)
    for split in ("train", "val", "test"):
        summary_rows.append(
            {
                "cohort": cohort_name,
                "split": split,
                **_build_summary(split_df, split),
            }
        )
    summary_rows.append(
        {
            "cohort": cohort_name,
            "split": "all",
            **global_stats,
        }
    )


def _build_single_cohort(
    full_df: pd.DataFrame,
    out_dir: Path,
    cohort_name: str,
    base_filters: List[Tuple[str, object]],
    required_columns: List[str],
    seed: int,
) -> Tuple[pd.DataFrame, List[Dict[str, float]], List[Dict[str, int]]]:
    cohort = full_df.copy()
    for col, cond in base_filters:
        if col in cohort.columns:
            cohort = cohort[cohort[col] == cond]
    cohort = _derive_binary_midpoint(cohort)

    for col in required_columns:
        if col not in cohort.columns:
            # Keep the cohort but ensure requested columns exist for downstream scripts.
            cohort[col] = np.nan

    cohort = _filter_existing_paths(_coerce_boolish(cohort, ["is_clean_for_main"]), "patch_path")

    if len(cohort) == 0:
        raise ValueError(f"{cohort_name} cohort is empty after filtering.")

    split_df = _build_split(
        cohort,
        patient_col="patient_id",
        label_col="label_binary_midpoint",
        seed=seed,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
    )
    split_path = out_dir / f"master_{cohort_name}_split.csv"
    split_df.to_csv(split_path, index=False)

    summary_path = out_dir / f"master_{cohort_name}_split_summary.csv"
    summary_rows: List[Dict[str, float]] = []
    _append_split_summary(summary_rows, cohort_name, split_df)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    leakage_path = out_dir / f"master_{cohort_name}_leakage_check.csv"
    _save_leakage(split_df, leakage_path, cohort_name)

    return split_df, summary_rows, [{"cohort": cohort_name, **_cohort_stats(split_df)}]


def _build_cleanv1_and_two_plus(
    full_df: pd.DataFrame,
    consensus_df: pd.DataFrame,
    out_dir: Path,
    seed: int = 42,
) -> None:
    required = [
        "sample_id",
        "patient_id",
        "patch_path",
        "label_binary_midpoint",
        "soft_label",
        "num_reader_annotations",
    ]
    full_df = _augment_from_consensus(full_df, consensus_df, "consensus_lesion_id", required)

    # If fallback fields are still unavailable, create placeholder columns to keep
    # downstream processing robust (empty values are handled explicitly).
    for col in required:
        if col not in full_df.columns:
            full_df[col] = np.nan

    # Ensure binary midpoint exists even when source did not provide it.
    full_df = _derive_binary_midpoint(full_df)

    out_dir.mkdir(parents=True, exist_ok=True)
    full_df["patch_path"] = _resolve_paths(full_df["patch_path"])

    clean_filters = [("is_clean_for_main", True)]
    _build_single_cohort(
        full_df,
        out_dir=out_dir,
        cohort_name="cleanv1",
        base_filters=clean_filters,
        required_columns=required,
        seed=seed,
    )

    two_plus_df = full_df[full_df["is_clean_for_main"] == True].copy()
    two_plus_df = two_plus_df[pd.to_numeric(two_plus_df.get("num_reader_annotations"), errors="coerce") >= 2]
    two_plus_df = _derive_binary_midpoint(two_plus_df)

    two_plus_df["patch_path"] = _resolve_paths(two_plus_df["patch_path"])
    two_plus_df = _filter_existing_paths(_coerce_boolish(two_plus_df, ["is_clean_for_main", "is_invalid_score"] if "is_invalid_score" in two_plus_df.columns else ["is_clean_for_main"]), "patch_path")
    if len(two_plus_df) == 0:
        raise ValueError("2+ reader cohort is empty after filtering.")
    split_two = _build_split(
        two_plus_df,
        patient_col="patient_id",
        label_col="label_binary_midpoint",
        seed=seed,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
    )
    split_two.to_csv(out_dir / "master_2plus_reader_split.csv", index=False)

    summary_rows = []
    _append_split_summary(summary_rows, "2plus_reader", split_two)
    pd.DataFrame(summary_rows).to_csv(
        out_dir / "master_2plus_reader_split_summary.csv", index=False
    )
    _save_leakage(split_two, out_dir / "master_2plus_reader_leakage_check.csv", "2plus_reader")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-roi-manifest",
        type=Path,
        default=DEFAULT_FULL_ROI,
        help="Path to full ROI extraction manifest.",
    )
    parser.add_argument(
        "--consensus-file",
        type=Path,
        default=DEFAULT_CONSENSUS,
        help="Consensus CSV used for fallback field completion.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output manifest directory.")
    parser.add_argument("--seed", type=int, default=42, help="Split seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_df = _read_manifest(args.full_roi_manifest)
    consensus_df = _read_manifest(args.consensus_file)

    # Normalize patch paths to a single absolute form.
    if "patch_path" in consensus_df.columns:
        consensus_df["patch_path"] = _resolve_paths(consensus_df["patch_path"])

    _build_cleanv1_and_two_plus(full_df, consensus_df, args.output_dir, seed=args.seed)

    # Keep a single combined report to simplify stage0 checks.
    report = {
        "full_roi_manifest": str(args.full_roi_manifest),
        "consensus_file": str(args.consensus_file),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "status": "completed",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with open(args.output_dir / "build_report.md", "w", encoding="utf-8") as f:
        f.write("# Fair manifest build report\n\n")
        for key, value in report.items():
            f.write(f"- {key}: {value}\n")


if __name__ == "__main__":
    main()
