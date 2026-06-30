#!/usr/bin/env python3
"""QC and clean consensus lesions.

This script:
1. Removes exact duplicate rows
2. Ensures consensus_lesion_id uniqueness
3. Flags suspicious 5+ reader lesions
4. Flags invalid score lesions
5. Recalculates labels on clean data
"""

import argparse
import ast
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_reader_scores(score_str: str) -> list:
    """Parse reader_scores string to list."""
    try:
        return ast.literal_eval(score_str)
    except:
        return []


def has_invalid_score(score_str: str) -> bool:
    """Check if any reader score is outside 1-5 range."""
    scores = parse_reader_scores(score_str)
    if not scores:
        return False
    return any(s < 1 or s > 5 for s in scores)


def compute_labels(row: pd.Series) -> pd.Series:
    """Compute label fields for a single row."""
    if row['has_invalid_score']:
        return pd.Series({
            'label_hard_strict': None,
            'label_hard_relaxed': None,
            'label_three_class': None,
            'soft_label': None,
            'uncertainty_weight': None,
        })

    score_mean = row['score_mean']
    score_std = row['score_std']

    if pd.isna(score_mean):
        return pd.Series({
            'label_hard_strict': None,
            'label_hard_relaxed': None,
            'label_three_class': None,
            'soft_label': None,
            'uncertainty_weight': None,
        })

    # Strict hard label
    if score_mean <= 2:
        label_hard_strict = 0
    elif score_mean >= 4:
        label_hard_strict = 1
    else:
        label_hard_strict = None

    # Relaxed hard label
    if score_mean <= 2.5:
        label_hard_relaxed = 0
    elif score_mean >= 3.5:
        label_hard_relaxed = 1
    else:
        label_hard_relaxed = None

    # Three-class
    if score_mean <= 2:
        label_three_class = 'benign'
    elif score_mean >= 4:
        label_three_class = 'malignant'
    else:
        label_three_class = 'uncertain'

    # Soft label
    soft_label = (score_mean - 1) / 4

    # Uncertainty weight
    if pd.isna(score_std) or score_std == 0:
        uncertainty_weight = 1.0
    else:
        uncertainty_weight = 1 / (1 + score_std)

    return pd.Series({
        'label_hard_strict': label_hard_strict,
        'label_hard_relaxed': label_hard_relaxed,
        'label_three_class': label_three_class,
        'soft_label': round(soft_label, 4),
        'uncertainty_weight': round(uncertainty_weight, 4),
    })


def main():
    parser = argparse.ArgumentParser(description="QC and clean consensus lesions")
    parser.add_argument("--input", type=str, required=True, help="Input consensus_lesions.csv")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Load data
    print("Loading consensus lesions...")
    df = pd.read_csv(args.input)
    print(f"  Original rows: {len(df)}")

    # Step 1: Identify exact duplicates
    print("\nStep 1: Identifying exact duplicates...")
    exact_dup_mask = df.duplicated(keep=False)
    exact_dup_df = df[exact_dup_mask].copy()
    n_exact_dup = df.duplicated().sum()
    print(f"  Exact duplicate rows: {n_exact_dup}")
    print(f"  Rows involved in duplicates: {exact_dup_mask.sum()}")

    # Save duplicate rows
    exact_dup_df.to_csv(os.path.join(args.out_dir, "duplicate_consensus_lesions.csv"), index=False)

    # Step 2: Remove exact duplicates
    df_dedup = df.drop_duplicates(keep='first').copy()
    df_dedup['is_duplicate_removed'] = False
    print(f"  After removing exact duplicates: {len(df_dedup)}")

    # Step 3: Handle remaining duplicate consensus_lesion_id
    print("\nStep 3: Handling duplicate consensus_lesion_id...")
    dup_ids = df_dedup[df_dedup['consensus_lesion_id'].duplicated(keep=False)]
    n_dup_ids = df_dedup['consensus_lesion_id'].duplicated().sum()
    print(f"  Duplicate consensus_lesion_id (after exact dedup): {n_dup_ids}")

    if n_dup_ids > 0:
        # For each duplicate ID, keep the one with most reader annotations
        # If tied, keep the one with longer annotation_ids
        df_dedup['ann_id_len'] = df_dedup['annotation_ids'].astype(str).str.len()
        df_dedup = df_dedup.sort_values(['consensus_lesion_id', 'num_reader_annotations', 'ann_id_len'],
                                         ascending=[True, False, False])
        df_clean = df_dedup.drop_duplicates(subset='consensus_lesion_id', keep='first').copy()
        df_clean.drop(columns=['ann_id_len'], inplace=True)
        print(f"  After deduplication by ID: {len(df_clean)}")
    else:
        df_clean = df_dedup.copy()

    # Step 4: Flag suspicious 5+ reader lesions
    print("\nStep 4: Flagging suspicious 5+ reader lesions...")
    df_clean['is_suspicious_5plus_reader'] = df_clean['num_reader_annotations'] > 4
    n_suspicious = df_clean['is_suspicious_5plus_reader'].sum()
    print(f"  Suspicious lesions (>4 readers): {n_suspicious}")

    suspicious_df = df_clean[df_clean['is_suspicious_5plus_reader']].copy()
    suspicious_df.to_csv(os.path.join(args.out_dir, "suspicious_5plus_reader_lesions.csv"), index=False)

    # Step 5: Flag invalid score lesions
    print("\nStep 5: Flagging invalid score lesions...")
    df_clean['has_invalid_score'] = df_clean['reader_scores'].apply(has_invalid_score)
    n_invalid = df_clean['has_invalid_score'].sum()
    print(f"  Invalid score lesions: {n_invalid}")

    invalid_df = df_clean[df_clean['has_invalid_score']].copy()
    invalid_df.to_csv(os.path.join(args.out_dir, "invalid_score_lesions.csv"), index=False)

    # Step 6: Compute is_clean_for_main
    print("\nStep 6: Computing is_clean_for_main...")
    df_clean['is_clean_for_main'] = (
        ~df_clean['is_duplicate_removed'] &
        ~df_clean['is_suspicious_5plus_reader'] &
        ~df_clean['has_invalid_score'] &
        df_clean['score_mean'].notna()
    )
    n_clean = df_clean['is_clean_for_main'].sum()
    print(f"  Clean for main: {n_clean}")

    # Step 7: Recompute labels
    print("\nStep 7: Recomputing labels...")
    label_cols = ['label_hard_strict', 'label_hard_relaxed', 'label_three_class', 'soft_label', 'uncertainty_weight']
    labels_df = df_clean.apply(compute_labels, axis=1)
    for col in label_cols:
        df_clean[col] = labels_df[col]

    # Step 8: Compute statistics
    print("\nStep 8: Computing statistics...")
    clean_df = df_clean[df_clean['is_clean_for_main']]

    stats = {
        'original_rows': len(df),
        'exact_duplicate_rows': int(n_exact_dup),
        'rows_involved_in_duplicates': int(exact_dup_mask.sum()),
        'after_exact_dedup': len(df_dedup),
        'duplicate_consensus_lesion_id': int(n_dup_ids),
        'after_id_dedup': len(df_clean),
        'suspicious_5plus_reader': int(n_suspicious),
        'invalid_score': int(n_invalid),
        'clean_for_main': int(n_clean),
        'clean_strict_benign': int((clean_df['label_hard_strict'] == 0).sum()),
        'clean_strict_malignant': int((clean_df['label_hard_strict'] == 1).sum()),
        'clean_strict_ambiguous': int(clean_df['label_hard_strict'].isna().sum()),
        'clean_relaxed_benign': int((clean_df['label_hard_relaxed'] == 0).sum()),
        'clean_relaxed_malignant': int((clean_df['label_hard_relaxed'] == 1).sum()),
        'clean_relaxed_ambiguous': int(clean_df['label_hard_relaxed'].isna().sum()),
        'clean_soft_label_available': int(clean_df['soft_label'].notna().sum()),
        'clean_uncertainty_2plus': int((clean_df['is_clean_for_main'] & (clean_df['num_reader_annotations'] >= 2)).sum()),
        'clean_unique_patients': int(clean_df['patient_id'].nunique()),
    }

    # Save QC summary
    with open(os.path.join(args.out_dir, "consensus_qc_summary.json"), "w") as f:
        json.dump(stats, f, indent=2)

    # Save clean consensus lesions
    df_clean.to_csv(os.path.join(args.out_dir, "consensus_lesions_clean.csv"), index=False)

    print("\n=== QC Summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print(f"\nOutputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
