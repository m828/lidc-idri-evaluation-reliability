#!/usr/bin/env python3
"""Build expanded manifests from full ROI extraction.

This script:
1. Loads the full ROI manifest
2. Generates four manifests: strict hard-label, relaxed hard-label, soft-label, uncertainty 2+ readers
3. Performs patient-level stratified split
4. Checks for data leakage
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def assign_patient_level_splits(patients: list, labels: list, seed: int = 42,
                                 train_ratio: float = 0.7, val_ratio: float = 0.1) -> dict:
    """Assign patient-level stratified splits."""
    np.random.seed(seed)

    test_ratio = 1.0 - train_ratio - val_ratio

    # First split: train vs (val+test)
    train_patients, temp_patients, _, _ = train_test_split(
        patients, labels,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
        stratify=labels,
    )

    # Second split: val vs test
    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    temp_labels = [labels[patients.index(p)] for p in temp_patients]
    val_patients, test_patients, _, _ = train_test_split(
        temp_patients, temp_labels,
        test_size=(1 - relative_val_ratio),
        random_state=seed,
        stratify=temp_labels,
    )

    split_map = {}
    for p in train_patients:
        split_map[p] = 'train'
    for p in val_patients:
        split_map[p] = 'val'
    for p in test_patients:
        split_map[p] = 'test'

    return split_map


def check_leakage(df: pd.DataFrame) -> str:
    """Check for patient-level leakage across splits."""
    splits = df['split'].unique()
    for i, s1 in enumerate(splits):
        for s2 in splits[i+1:]:
            p1 = set(df[df['split'] == s1]['patient_id'])
            p2 = set(df[df['split'] == s2]['patient_id'])
            overlap = p1 & p2
            if overlap:
                return f"FAIL: {len(overlap)} patients overlap between {s1} and {s2}"
    return "PASS: No patient-level leakage"


def build_manifest(df: pd.DataFrame, filter_fn, manifest_name: str, seed: int = 42) -> tuple:
    """Build a single manifest with patient-level splits."""
    # Apply filter
    filtered = df[filter_fn(df)].copy()

    if len(filtered) == 0:
        return filtered, {"manifest_name": manifest_name, "num_samples": 0}

    # Get patient-level labels for stratification
    patient_labels = filtered.groupby('patient_id')['score_mean'].agg(
        lambda x: 0 if x.mean() <= 2.5 else (1 if x.mean() >= 3.5 else 0.5)
    )

    # Filter to patients with valid labels for stratification
    valid_patients = patient_labels[patient_labels != 0.5].index.tolist()
    valid_labels = patient_labels[patient_labels != 0.5].values.tolist()

    if len(valid_patients) < 10:
        # Not enough patients for stratified split, use random
        valid_patients = filtered['patient_id'].unique().tolist()
        valid_labels = [0] * len(valid_patients)

    # Assign splits
    split_map = assign_patient_level_splits(valid_patients, valid_labels, seed=seed)

    # Map splits to all rows
    filtered['split'] = filtered['patient_id'].map(split_map)

    # Remove patients without split assignment
    filtered = filtered[filtered['split'].notna()].copy()

    # Compute statistics
    stats = {
        "manifest_name": manifest_name,
        "num_samples": len(filtered),
        "num_patients": filtered['patient_id'].nunique(),
        "num_benign": int((filtered['label_hard_strict'] == 0).sum()) if 'label_hard_strict' in filtered.columns else 0,
        "num_malignant": int((filtered['label_hard_strict'] == 1).sum()) if 'label_hard_strict' in filtered.columns else 0,
        "num_uncertain": int(filtered['label_hard_strict'].isna().sum()) if 'label_hard_strict' in filtered.columns else 0,
        "num_train_samples": int((filtered['split'] == 'train').sum()),
        "num_val_samples": int((filtered['split'] == 'val').sum()),
        "num_test_samples": int((filtered['split'] == 'test').sum()),
        "num_train_patients": int(filtered[filtered['split'] == 'train']['patient_id'].nunique()),
        "num_val_patients": int(filtered[filtered['split'] == 'val']['patient_id'].nunique()),
        "num_test_patients": int(filtered[filtered['split'] == 'test']['patient_id'].nunique()),
        "leakage_status": check_leakage(filtered),
    }

    return filtered, stats


def main():
    parser = argparse.ArgumentParser(description="Build expanded manifests")
    parser.add_argument("--full-roi-manifest", type=str, required=True, help="Full ROI manifest CSV")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load full ROI manifest
    print("Loading full ROI manifest...")
    df = pd.read_csv(args.full_roi_manifest)
    print(f"  Total samples: {len(df)}")
    print(f"  Unique patients: {df['patient_id'].nunique()}")

    # Build four manifests
    print("\n=== Building Manifests ===\n")

    # 1. Strict hard-label
    print("1. Strict hard-label...")
    strict_df, strict_stats = build_manifest(
        df,
        lambda d: (d['is_clean_for_main'] == True) & (d['label_hard_strict'].isin([0, 1])),
        "strict_hard_label",
        seed=args.seed,
    )
    strict_df.to_csv(os.path.join(args.out_dir, "manifest_strict_hard_label.csv"), index=False)
    print(f"   Samples: {strict_stats['num_samples']}, Patients: {strict_stats['num_patients']}")

    # 2. Relaxed hard-label
    print("2. Relaxed hard-label...")
    relaxed_df, relaxed_stats = build_manifest(
        df,
        lambda d: (d['is_clean_for_main'] == True) & (d['label_hard_relaxed'].isin([0, 1])),
        "relaxed_hard_label",
        seed=args.seed,
    )
    relaxed_df.to_csv(os.path.join(args.out_dir, "manifest_relaxed_hard_label.csv"), index=False)
    print(f"   Samples: {relaxed_stats['num_samples']}, Patients: {relaxed_stats['num_patients']}")

    # 3. Soft-label
    print("3. Soft-label...")
    soft_df, soft_stats = build_manifest(
        df,
        lambda d: (d['is_clean_for_main'] == True) & (d['soft_label'].notna()),
        "soft_label",
        seed=args.seed,
    )
    soft_df.to_csv(os.path.join(args.out_dir, "manifest_soft_label.csv"), index=False)
    print(f"   Samples: {soft_stats['num_samples']}, Patients: {soft_stats['num_patients']}")

    # 4. Uncertainty 2+ readers
    print("4. Uncertainty 2+ readers...")
    unc_df, unc_stats = build_manifest(
        df,
        lambda d: (d['is_clean_for_main'] == True) & (d['num_reader_annotations'] >= 2) & (d['soft_label'].notna()) & (d['uncertainty_weight'].notna()),
        "uncertainty_2plus_readers",
        seed=args.seed,
    )
    unc_df.to_csv(os.path.join(args.out_dir, "manifest_uncertainty_2plus_readers.csv"), index=False)
    print(f"   Samples: {unc_stats['num_samples']}, Patients: {unc_stats['num_patients']}")

    # Save summary
    summary_df = pd.DataFrame([strict_stats, relaxed_stats, soft_stats, unc_stats])
    summary_df.to_csv(os.path.join(args.out_dir, "expanded_split_summary.csv"), index=False)

    print(f"\n=== Summary ===")
    print(summary_df.to_string(index=False))

    print(f"\nOutputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
