#!/usr/bin/env python3
"""Prepare protocol-specific manifests and sufficiency report for Stage B."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "outputs/experiments_fair_v1/manifests/master_cleanv1_split.csv"
STAGE_A_COHORTS = ROOT / "outputs/paper_protocol_v1/protocol_cohort_summary.csv"
STAGE_A_REPORT = ROOT / "outputs/paper_protocol_v1/PROTOCOL_EMULATION_REPORT.md"
OUT_MANIFEST_DIR = ROOT / "outputs/experiments_protocol_v1/manifests"
OUT_PAPER_DIR = ROOT / "outputs/paper_protocol_v1"


PROTOCOLS = {
    "strict_clear": {
        "manifest": "protocol_strict_clear_split.csv",
        "summary": "protocol_strict_clear_split_summary.csv",
        "experiment": "protocol_hard_bce_strict_clear",
        "rule": "score_mean <= 2 or score_mean >= 4",
        "mask": lambda df: (df["score_mean"] <= 2.0) | (df["score_mean"] >= 4.0),
    },
    "clear_high_agreement": {
        "manifest": "protocol_high_agreement_clear_split.csv",
        "summary": "protocol_high_agreement_clear_split_summary.csv",
        "experiment": "protocol_hard_bce_high_agreement_clear",
        "rule": "score_mean <= 2 or >= 4; num_reader_annotations >= 2; score_std <= 0.5",
        "mask": lambda df: (
            ((df["score_mean"] <= 2.0) | (df["score_mean"] >= 4.0))
            & (df["num_reader_annotations"] >= 2)
            & (df["score_std"] <= 0.5)
        ),
    },
    "clear_high_reader_count": {
        "manifest": "protocol_high_reader_clear_split.csv",
        "summary": "protocol_high_reader_clear_split_summary.csv",
        "experiment": "protocol_hard_bce_high_reader_clear",
        "rule": "score_mean <= 2 or >= 4; num_reader_annotations >= 3",
        "mask": lambda df: (
            ((df["score_mean"] <= 2.0) | (df["score_mean"] >= 4.0))
            & (df["num_reader_annotations"] >= 3)
        ),
    },
}


def _as_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _split_summary(df: pd.DataFrame, protocol_name: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split].copy()
        positives = int((part["label_protocol"] == 1).sum())
        negatives = int((part["label_protocol"] == 0).sum())
        rows.append(
            {
                "protocol_name": protocol_name,
                "split": split,
                "samples": int(len(part)),
                "patients": int(part["patient_id"].nunique()),
                "series": int(part["series_uid"].nunique()),
                "positives": positives,
                "negatives": negatives,
                "prevalence": float(positives / len(part)) if len(part) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _overlap_rows(df: pd.DataFrame, protocol_name: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    split_pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    columns = {"patient_id": "patient_overlap", "series_uid": "series_overlap", "patch_path": "patch_path_overlap"}
    for left, right in split_pairs:
        left_df = df[df["split"] == left]
        right_df = df[df["split"] == right]
        row: Dict[str, object] = {"protocol_name": protocol_name, "split_pair": f"{left}_vs_{right}"}
        for col, out_col in columns.items():
            if col in df.columns:
                row[out_col] = int(len(set(left_df[col].dropna().astype(str)).intersection(set(right_df[col].dropna().astype(str)))))
            else:
                row[out_col] = -1
        rows.append(row)
    return rows


def _is_sufficient(summary_df: pd.DataFrame) -> tuple[bool, str]:
    reasons: List[str] = []
    for split in ["train", "test"]:
        row = summary_df[summary_df["split"] == split].iloc[0]
        if int(row["positives"]) < 20:
            reasons.append(f"{split} positives < 20")
        if int(row["negatives"]) < 20:
            reasons.append(f"{split} negatives < 20")
    return (len(reasons) == 0), "; ".join(reasons) if reasons else "sufficient"


def _all_splits_have_20_per_class(summary_df: pd.DataFrame) -> bool:
    for split in ["train", "val", "test"]:
        row = summary_df[summary_df["split"] == split].iloc[0]
        if int(row["positives"]) < 20 or int(row["negatives"]) < 20:
            return False
    return True


def main() -> None:
    OUT_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PAPER_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SOURCE_MANIFEST)
    df = _as_numeric(df, ["score_mean", "score_std", "num_reader_annotations", "soft_label"])
    required = {"sample_id", "patient_id", "series_uid", "patch_path", "score_mean", "score_std", "num_reader_annotations", "split"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Source manifest missing required columns: {missing}")

    all_audit_rows: List[Dict[str, object]] = []
    selection_rows: List[Dict[str, object]] = []
    trainable_experiments: List[str] = []

    for protocol_name, cfg in PROTOCOLS.items():
        mask = cfg["mask"](df)
        proto = df[mask].copy()
        proto["label_protocol"] = proto["score_mean"].map(lambda x: 0 if x <= 2.0 else 1)
        proto["protocol_name"] = protocol_name
        proto = proto.sort_values(["split", "patient_id", "sample_id"]).reset_index(drop=True)

        manifest_path = OUT_MANIFEST_DIR / str(cfg["manifest"])
        proto.to_csv(manifest_path, index=False)

        summary_df = _split_summary(proto, protocol_name)
        summary_path = OUT_MANIFEST_DIR / str(cfg["summary"])
        summary_df.to_csv(summary_path, index=False)

        audit_rows = _overlap_rows(proto, protocol_name)
        all_audit_rows.extend(audit_rows)
        sufficient, reason = _is_sufficient(summary_df)
        if sufficient:
            trainable_experiments.append(str(cfg["experiment"]))

        row = {
            "protocol_name": protocol_name,
            "manifest": str(manifest_path.relative_to(ROOT)),
            "experiment": cfg["experiment"],
            "score_rule": cfg["rule"],
            "recommended_for_training": bool(sufficient),
            "sufficiency_reason": reason,
            "patient_overlap_total": int(sum(int(r["patient_overlap"]) for r in audit_rows)),
            "series_overlap_total": int(sum(int(r["series_overlap"]) for r in audit_rows)),
            "patch_path_overlap_total": int(sum(int(r["patch_path_overlap"]) for r in audit_rows)),
        }
        for split in ["train", "val", "test"]:
            srow = summary_df[summary_df["split"] == split].iloc[0]
            row[f"{split}_samples"] = int(srow["samples"])
            row[f"{split}_patients"] = int(srow["patients"])
            row[f"{split}_positives"] = int(srow["positives"])
            row[f"{split}_negatives"] = int(srow["negatives"])
            row[f"{split}_prevalence"] = float(srow["prevalence"])
        selection_rows.append(row)

    high_agreement_summary = pd.read_csv(OUT_MANIFEST_DIR / "protocol_high_agreement_clear_split_summary.csv")
    high_agreement_row = selection_rows[1]
    multitask_recommended = _all_splits_have_20_per_class(high_agreement_summary)
    if multitask_recommended:
        trainable_experiments.append("protocol_multitask_high_agreement_clear")
        multitask_reason = "sufficient for optional multitask"
    else:
        multitask_reason = "optional multitask skipped: at least one train/val/test class count < 20"
    selection_rows.append(
        {
            "protocol_name": "clear_high_agreement",
            "manifest": "outputs/experiments_protocol_v1/manifests/protocol_high_agreement_clear_split.csv",
            "experiment": "protocol_multitask_high_agreement_clear",
            "score_rule": PROTOCOLS["clear_high_agreement"]["rule"],
            "recommended_for_training": bool(multitask_recommended),
            "sufficiency_reason": multitask_reason,
            "patient_overlap_total": high_agreement_row["patient_overlap_total"],
            "series_overlap_total": high_agreement_row["series_overlap_total"],
            "patch_path_overlap_total": high_agreement_row["patch_path_overlap_total"],
            **{f"{split}_{field}": high_agreement_row[f"{split}_{field}"] for split in ["train", "val", "test"] for field in ["samples", "patients", "positives", "negatives", "prevalence"]},
        }
    )

    pd.DataFrame(all_audit_rows).to_csv(OUT_MANIFEST_DIR / "protocol_split_leakage_audit.csv", index=False)
    selection_df = pd.DataFrame(selection_rows)
    selection_df.to_csv(OUT_MANIFEST_DIR / "protocol_training_plan.csv", index=False)

    with (OUT_MANIFEST_DIR / "protocol_trainable_experiments.txt").open("w", encoding="utf-8") as f:
        for exp in trainable_experiments:
            f.write(exp + "\n")

    stage_a_note = ""
    if STAGE_A_COHORTS.exists():
        stage_a_note += f"- Stage A cohort summary: `{STAGE_A_COHORTS.relative_to(ROOT)}`\n"
    if STAGE_A_REPORT.exists():
        stage_a_note += f"- Stage A report: `{STAGE_A_REPORT.relative_to(ROOT)}`\n"

    lines = [
        "# Stage B Protocol Selection Report",
        "",
        "Source manifest: `outputs/experiments_fair_v1/manifests/master_cleanv1_split.csv`.",
        "The original patient-level split was preserved; no new random split was generated.",
        "",
        stage_a_note.strip(),
        "",
        "## Training Sufficiency",
        "",
        "| protocol | train n/pat/pos/neg/prev | val n/pat/pos/neg/prev | test n/pat/pos/neg/prev | overlap patient/series/patch | recommendation | reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in selection_rows:
        def fmt(split: str) -> str:
            return f"{row[f'{split}_samples']}/{row[f'{split}_patients']}/{row[f'{split}_positives']}/{row[f'{split}_negatives']}/{row[f'{split}_prevalence']:.3f}"

        lines.append(
            "| {protocol_name} | {train} | {val} | {test} | {ovp}/{ovs}/{ovx} | {rec} | {reason} |".format(
                protocol_name=row["experiment"],
                train=fmt("train"),
                val=fmt("val"),
                test=fmt("test"),
                ovp=row["patient_overlap_total"],
                ovs=row["series_overlap_total"],
                ovx=row["patch_path_overlap_total"],
                rec="train" if row["recommended_for_training"] else "insufficient",
                reason=row["sufficiency_reason"],
            )
        )

    lines.extend(
        [
            "",
            "## Decision",
            "",
            "Default training includes only experiments with at least 20 positive and 20 negative samples in both train and test.",
            "`clear_high_agreement` remains available as a manifest for analysis, but is skipped by default if the sufficiency rule fails.",
        ]
    )
    (OUT_PAPER_DIR / "STAGE_B_PROTOCOL_SELECTION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote manifests and selection report under {OUT_MANIFEST_DIR} and {OUT_PAPER_DIR}")


if __name__ == "__main__":
    main()
