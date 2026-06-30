#!/usr/bin/env python3
"""Analyze raw LIDC-IDRI XML annotations.

This script:
1. Recursively finds all XML files in the LIDC-IDRI directory
2. Parses the XML structure to extract nodule annotations
3. Extracts malignancy scores, reader information, and nodule characteristics
4. Computes statistics on reader agreement and malignancy distribution
"""

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def parse_xml_file(xml_path: str) -> dict:
    """Parse a single LIDC-IDRI XML file.

    Returns:
        Dictionary with parsed data or error information.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Get namespace if present
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0] + "}"

        result = {
            "xml_path": xml_path,
            "parse_success": True,
            "reading_sessions": [],
            "error": None,
        }

        # Extract response header info
        header = root.find(f"{ns}ResponseHeader")
        if header is not None:
            series_uid = header.find(f"{ns}SeriesInstanceUid")
            study_uid = header.find(f"{ns}StudyInstanceUID")
            result["series_uid"] = series_uid.text.strip() if series_uid is not None else None
            result["study_uid"] = study_uid.text.strip() if study_uid is not None else None

        # Parse each reading session
        for session in root.findall(f"{ns}readingSession"):
            session_data = {
                "reader_id": None,
                "nodules": [],
                "non_nodules": [],
            }

            # Get reader ID
            reader_id = session.find(f"{ns}servicingRadiologistID")
            if reader_id is not None:
                session_data["reader_id"] = reader_id.text.strip()

            # Parse nodules
            for nodule in session.findall(f"{ns}unblindedReadNodule"):
                nodule_data = {
                    "nodule_id": None,
                    "characteristics": {},
                    "roi_count": 0,
                    "roi_slices": [],
                }

                # Nodule ID
                nodule_id = nodule.find(f"{ns}noduleID")
                if nodule_id is not None:
                    nodule_data["nodule_id"] = nodule_id.text.strip()

                # Characteristics
                chars = nodule.find(f"{ns}characteristics")
                if chars is not None:
                    for char_name in ["subtlety", "internalStructure", "calcification",
                                       "sphericity", "margin", "lobulation", "spiculation",
                                       "texture", "malignancy"]:
                        char_elem = chars.find(f"{ns}{char_name}")
                        if char_elem is not None:
                            try:
                                nodule_data["characteristics"][char_name] = int(char_elem.text.strip())
                            except (ValueError, AttributeError):
                                pass

                # ROIs
                for roi in nodule.findall(f"{ns}roi"):
                    nodule_data["roi_count"] += 1
                    z_pos = roi.find(f"{ns}imageZposition")
                    if z_pos is not None:
                        try:
                            nodule_data["roi_slices"].append(float(z_pos.text.strip()))
                        except (ValueError, AttributeError):
                            pass

                session_data["nodules"].append(nodule_data)

            # Parse non-nodules
            for non_nodule in session.findall(f"{ns}nonNodule"):
                non_nodule_id = non_nodule.find(f"{ns}nonNoduleID")
                if non_nodule_id is not None:
                    session_data["non_nodules"].append(non_nodule_id.text.strip())

            result["reading_sessions"].append(session_data)

        return result

    except ET.ParseError as e:
        return {
            "xml_path": xml_path,
            "parse_success": False,
            "error": f"XML Parse Error: {str(e)}",
            "reading_sessions": [],
        }
    except Exception as e:
        return {
            "xml_path": xml_path,
            "parse_success": False,
            "error": f"Error: {str(e)}",
            "reading_sessions": [],
        }


def extract_patient_id_from_path(xml_path: str) -> str:
    """Extract patient ID from XML file path."""
    parts = xml_path.replace("\\", "/").split("/")
    for part in parts:
        if part.startswith("LIDC-IDRI-"):
            return part
    return "UNKNOWN"


def main():
    parser = argparse.ArgumentParser(description="Analyze raw LIDC-IDRI XML annotations")
    parser.add_argument("--lidc-root", type=str, required=True, help="Root LIDC-IDRI directory")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Find all XML files
    print("Finding XML files...")
    xml_files = []
    for root, dirs, files in os.walk(args.lidc_root):
        for f in files:
            if f.endswith(".xml"):
                xml_files.append(os.path.join(root, f))

    print(f"Found {len(xml_files)} XML files")

    # Parse all XML files
    print("Parsing XML files...")
    all_parsed = []
    parse_errors = []
    nodule_records = []
    reader_records = []

    for i, xml_path in enumerate(xml_files):
        if (i + 1) % 100 == 0:
            print(f"  Parsed {i + 1}/{len(xml_files)} files...")

        result = parse_xml_file(xml_path)
        patient_id = extract_patient_id_from_path(xml_path)

        if result["parse_success"]:
            all_parsed.append(result)

            # Extract nodule and reader info
            for session in result["reading_sessions"]:
                reader_id = session["reader_id"]

                for nodule in session["nodules"]:
                    nodule_record = {
                        "patient_id": patient_id,
                        "series_uid": result.get("series_uid", ""),
                        "xml_path": xml_path,
                        "reader_id": reader_id,
                        "nodule_id": nodule["nodule_id"],
                        "roi_count": nodule["roi_count"],
                        "malignancy": nodule["characteristics"].get("malignancy"),
                        "subtlety": nodule["characteristics"].get("subtlety"),
                        "internalStructure": nodule["characteristics"].get("internalStructure"),
                        "calcification": nodule["characteristics"].get("calcification"),
                        "sphericity": nodule["characteristics"].get("sphericity"),
                        "margin": nodule["characteristics"].get("margin"),
                        "lobulation": nodule["characteristics"].get("lobulation"),
                        "spiculation": nodule["characteristics"].get("spiculation"),
                        "texture": nodule["characteristics"].get("texture"),
                    }
                    nodule_records.append(nodule_record)

                    reader_record = {
                        "patient_id": patient_id,
                        "series_uid": result.get("series_uid", ""),
                        "reader_id": reader_id,
                        "nodule_id": nodule["nodule_id"],
                        "malignancy": nodule["characteristics"].get("malignancy"),
                    }
                    reader_records.append(reader_record)
        else:
            parse_errors.append({
                "xml_path": xml_path,
                "patient_id": patient_id,
                "error": result["error"],
            })

    # Save parse errors
    if parse_errors:
        errors_df = pd.DataFrame(parse_errors)
        errors_df.to_csv(os.path.join(args.out_dir, "xml_parse_errors.csv"), index=False)
        print(f"\nParse errors: {len(parse_errors)}")

    # Create nodule DataFrame
    nodule_df = pd.DataFrame(nodule_records)
    reader_df = pd.DataFrame(reader_records)

    print(f"\nTotal parsed XML files: {len(all_parsed)}")
    print(f"Total nodule records: {len(nodule_records)}")
    print(f"Total reader records: {len(reader_records)}")

    # 1. Basic statistics
    print("\n=== Basic Statistics ===")
    unique_patients = nodule_df["patient_id"].nunique()
    unique_series = nodule_df["series_uid"].nunique()
    unique_readers = nodule_df["reader_id"].nunique()
    print(f"Unique patients: {unique_patients}")
    print(f"Unique series: {unique_series}")
    print(f"Unique readers: {unique_readers}")

    # 2. Malignancy score distribution
    print("\n=== Malignancy Score Distribution ===")
    malignancy_dist = nodule_df["malignancy"].value_counts().sort_index()
    print(malignancy_dist)

    # Save malignancy distribution
    malignancy_df = pd.DataFrame({
        "malignancy_score": malignancy_dist.index,
        "count": malignancy_dist.values,
    })
    malignancy_df.to_csv(os.path.join(args.out_dir, "malignancy_score_distribution.csv"), index=False)

    # 3. Nodules per patient
    print("\n=== Nodules per Patient ===")
    nodules_per_patient = nodule_df.groupby("patient_id")["nodule_id"].nunique()
    print(f"Mean: {nodules_per_patient.mean():.2f}")
    print(f"Max: {nodules_per_patient.max()}")
    print(f"Min: {nodules_per_patient.min()}")

    # 4. Readers per nodule
    print("\n=== Readers per Nodule ===")
    readers_per_nodule = nodule_df.groupby(["patient_id", "nodule_id"])["reader_id"].nunique()
    print(readers_per_nodule.value_counts().sort_index())

    # 5. Malignancy score statistics per nodule
    print("\n=== Malignancy Score Statistics per Nodule ===")
    nodule_stats = nodule_df.groupby(["patient_id", "nodule_id"]).agg(
        malignancy_mean=("malignancy", "mean"),
        malignancy_std=("malignancy", "std"),
        malignancy_min=("malignancy", "min"),
        malignancy_max=("malignancy", "max"),
        reader_count=("reader_id", "nunique"),
        roi_count=("roi_count", "sum"),
    ).reset_index()

    print(f"Total unique nodules: {len(nodule_stats)}")
    print(f"Nodules with malignancy score: {nodule_stats['malignancy_mean'].notna().sum()}")

    # 6. Malignancy mean distribution
    print("\n=== Malignancy Mean Distribution ===")
    mean_dist = nodule_stats["malignancy_mean"].round().value_counts().sort_index()
    print(mean_dist)

    # 7. Reader agreement analysis
    print("\n=== Reader Agreement Analysis ===")
    nodule_stats_with_score = nodule_stats[nodule_stats["malignancy_mean"].notna()].copy()
    nodule_stats_with_score["malignancy_std"] = nodule_stats_with_score["malignancy_std"].fillna(0)

    high_agreement = nodule_stats_with_score[nodule_stats_with_score["malignancy_std"] <= 0.5]
    low_agreement = nodule_stats_with_score[nodule_stats_with_score["malignancy_std"] > 1.5]
    print(f"High agreement (std <= 0.5): {len(high_agreement)}")
    print(f"Low agreement (std > 1.5): {len(low_agreement)}")

    # 8. Hard-label candidates
    print("\n=== Hard-Label Candidates ===")
    benign_candidates = nodule_stats_with_score[nodule_stats_with_score["malignancy_mean"] <= 2.0]
    malignant_candidates = nodule_stats_with_score[nodule_stats_with_score["malignancy_mean"] >= 4.0]
    ambiguous = nodule_stats_with_score[
        (nodule_stats_with_score["malignancy_mean"] > 2.0) &
        (nodule_stats_with_score["malignancy_mean"] < 4.0)
    ]
    print(f"Benign (mean <= 2): {len(benign_candidates)}")
    print(f"Malignant (mean >= 4): {len(malignant_candidates)}")
    print(f"Ambiguous (2 < mean < 4): {len(ambiguous)}")

    # 9. Reader score distribution
    print("\n=== Reader Score Distribution ===")
    reader_score_dist = reader_df["malignancy"].value_counts().sort_index()
    reader_score_df = pd.DataFrame({
        "malignancy_score": reader_score_dist.index,
        "count": reader_score_dist.values,
    })
    reader_score_df.to_csv(os.path.join(args.out_dir, "reader_score_distribution.csv"), index=False)

    # 10. Nodule-patient distribution
    nodule_patient_df = pd.DataFrame({
        "patient_id": nodules_per_patient.index,
        "nodule_count": nodules_per_patient.values,
    })
    nodule_patient_df.to_csv(os.path.join(args.out_dir, "nodule_patient_distribution.csv"), index=False)

    # 11. Save raw XML summary
    summary_data = {
        "metric": [
            "Total XML files",
            "Successfully parsed",
            "Parse errors",
            "Unique patients",
            "Unique series",
            "Unique readers",
            "Total nodule records",
            "Unique nodules",
            "Nodules with malignancy score",
            "Benign candidates (mean <= 2)",
            "Malignant candidates (mean >= 4)",
            "Ambiguous (2 < mean < 4)",
            "High agreement (std <= 0.5)",
            "Low agreement (std > 1.5)",
        ],
        "value": [
            len(xml_files),
            len(all_parsed),
            len(parse_errors),
            unique_patients,
            unique_series,
            unique_readers,
            len(nodule_records),
            len(nodule_stats),
            nodule_stats["malignancy_mean"].notna().sum(),
            len(benign_candidates),
            len(malignant_candidates),
            len(ambiguous),
            len(high_agreement),
            len(low_agreement),
        ],
    }
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(os.path.join(args.out_dir, "raw_lidc_xml_summary.csv"), index=False)

    # 12. Save detailed nodule statistics
    nodule_stats.to_csv(os.path.join(args.out_dir, "nodule_malignancy_details.csv"), index=False)

    print(f"\nOutputs saved to: {args.out_dir}")
    print("  - raw_lidc_xml_summary.csv")
    print("  - malignancy_score_distribution.csv")
    print("  - reader_score_distribution.csv")
    print("  - nodule_patient_distribution.csv")
    print("  - nodule_malignancy_details.csv")
    if parse_errors:
        print("  - xml_parse_errors.csv")


if __name__ == "__main__":
    main()
