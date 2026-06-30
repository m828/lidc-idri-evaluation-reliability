#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLEANV1_SPLIT = (
    PROJECT_ROOT / 'outputs' / 'experiments_fair_v1' / 'manifests' / 'master_cleanv1_split.csv'
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / 'outputs' / 'experiments_strict_v1' / 'manifests'
)


def _cohort_stats(df: pd.DataFrame) -> dict[str, float | int | str]:
    if len(df) == 0:
        return {
            'num_samples': 0,
            'num_patients': 0,
            'num_positive': 0,
            'num_negative': 0,
            'positive_prevalence': float('nan'),
        }

    y = pd.to_numeric(df['label_strict'], errors='coerce').fillna(0).astype(int)
    total = int(len(df))
    pos = int(y.sum())
    return {
        'num_samples': total,
        'num_patients': int(df['patient_id'].nunique()),
        'num_positive': pos,
        'num_negative': int(total - pos),
        'positive_prevalence': float(pos / total),
    }


def _check_overlap(df: pd.DataFrame, left: str, right: str) -> dict[str, int]:
    l = df.loc[df['split'] == left]
    r = df.loc[df['split'] == right]
    out: dict[str, int] = {}

    lpid = set(l['patient_id'].astype(str).tolist())
    rpid = set(r['patient_id'].astype(str).tolist())
    out['patient_id'] = int(len(lpid.intersection(rpid)))

    if 'series_uid' in df.columns:
        lser = set(l['series_uid'].astype(str).tolist())
        rser = set(r['series_uid'].astype(str).tolist())
        out['series_uid'] = int(len(lser.intersection(rser)))
    else:
        out['series_uid'] = 0

    if 'patch_path' in df.columns:
        lpath = set(l['patch_path'].astype(str).tolist())
        rpath = set(r['patch_path'].astype(str).tolist())
        out['patch_path'] = int(len(lpath.intersection(rpath)))
    else:
        out['patch_path'] = 0

    return out


def _summary_list(vals):
    return ', '.join(map(str, vals))


def build_strict_manifest(cleanv1_split_csv: Path, output_dir: Path) -> None:
    df = pd.read_csv(cleanv1_split_csv)
    required = {'patient_id', 'patch_path', 'split', 'score_mean', 'label_binary_midpoint'}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError('cleanv1 split missing columns: ' + ', '.join(missing))

    # preserve all existing fields from fair clean-v1 split
    df = df.copy()
    df['score_mean'] = pd.to_numeric(df['score_mean'], errors='coerce')
    df['label_binary_midpoint'] = pd.to_numeric(df['label_binary_midpoint'], errors='coerce').fillna(0)

    # strict labels: benign (<=2) and malignant (>=4)
    df['label_strict'] = pd.NA
    df.loc[df['score_mean'] <= 2, 'label_strict'] = 0
    df.loc[df['score_mean'] >= 4, 'label_strict'] = 1

    strict_df = df[df['label_strict'].notna()].copy()
    ambiguous_df = df[df['label_strict'].isna()].copy()
    strict_df['label_strict'] = strict_df['label_strict'].astype(int)

    if len(strict_df) == 0:
        raise ValueError('No strict clear cases found from fair cleanv1 split.')

    strict_df = strict_df.sort_values(['split', 'patient_id', 'score_mean']).reset_index(drop=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    strict_csv = output_dir / 'master_strict_clear_split.csv'
    strict_df.to_csv(strict_csv, index=False)

    rows = []
    for split_name in ['train', 'val', 'test']:
        base_df = df[df['split'] == split_name]
        cur_df = strict_df[strict_df['split'] == split_name]
        amb_df = ambiguous_df[ambiguous_df['split'] == split_name]

        b = _cohort_stats(base_df)
        c = _cohort_stats(cur_df)

        rows.append({
            'cohort': 'strict_clear',
            'split': split_name,
            'fair_num_samples': b['num_samples'],
            'fair_num_patients': b['num_patients'],
            'fair_num_positive': b['num_positive'],
            'fair_num_negative': b['num_negative'],
            'fair_positive_prevalence': b['positive_prevalence'],
            'strict_num_samples': c['num_samples'],
            'strict_num_patients': c['num_patients'],
            'strict_num_positive': c['num_positive'],
            'strict_num_negative': c['num_negative'],
            'strict_positive_prevalence': c['positive_prevalence'],
            'ambiguous_excluded_num': int(len(amb_df)),
            'diff_num_samples': int(c['num_samples'] - b['num_samples']),
            'diff_num_patients': int(c['num_patients'] - b['num_patients']),
        })

    summary_csv = output_dir / 'master_strict_clear_split_summary.csv'
    pd.DataFrame(rows).to_csv(summary_csv, index=False)

    leak_records = []
    for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        ov = _check_overlap(strict_df, left, right)
        for key, val in ov.items():
            leak_records.append({
                'cohort': 'strict_clear',
                'pair': f'{left}_vs_{right}',
                'field': key,
                'n_overlap': int(val),
                'status': 'PASS' if int(val) == 0 else 'FAIL',
            })
    pd.DataFrame(leak_records).to_csv(
        output_dir / 'master_strict_clear_leakage_check.csv', index=False
    )

    report_path = output_dir / 'build_strict_manifest_report.txt'
    with report_path.open('w', encoding='utf-8') as f:
        f.write(f'input_cleanv1_split: {cleanv1_split_csv}\n')
        f.write(f'num_samples_fair_cleanv1: {len(df)}\n')
        f.write(f'num_samples_strict_clear: {len(strict_df)}\n')
        f.write(f'num_ambiguous_excluded: {len(ambiguous_df)}\n')
        f.write("train/val/test strict counts: %s\n" % (_summary_list([r['strict_num_samples'] for r in rows])))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Build strict clear-case manifest from fair clean_v1 split.')
    p.add_argument('--cleanv1-split', type=Path, default=DEFAULT_CLEANV1_SPLIT)
    p.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    build_strict_manifest(args.cleanv1_split, args.output_dir)


if __name__ == '__main__':
    main()
