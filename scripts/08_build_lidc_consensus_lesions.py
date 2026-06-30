#!/usr/bin/env python3
"""Build consensus lesion-level manifest from LIDC-IDRI XML annotations.

This script:
1. Parses all CT XML files from LIDC-IDRI
2. Extracts reader-level annotations with proper reader_index (0-3)
3. Computes centroids for each annotation
4. Merges annotations across readers using spatial proximity
5. Generates consensus lesion-level manifest with multiple label definitions
"""

import argparse
import csv
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def parse_ct_xml_file(xml_path: str) -> dict:
    """Parse a single CT XML file from LIDC-IDRI.

    Returns:
        Dictionary with parsed data or error information.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Get namespace
        ns = ""
        if root.tag.startswith("{"):
            ns = root.tag.split("}")[0] + "}"

        # Only parse CT XML files (with readingSession, not CXRreadingSession)
        if not root.findall(f"{ns}readingSession"):
            return {"xml_path": xml_path, "is_ct": False, "reading_sessions": []}

        result = {
            "xml_path": xml_path,
            "is_ct": True,
            "parse_success": True,
            "series_uid": None,
            "study_uid": None,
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

        # Parse each reading session (use index as reader_index)
        for session_idx, session in enumerate(root.findall(f"{ns}readingSession")):
            session_data = {
                "reader_index": session_idx,
                "reader_id": None,  # Anonymized, not useful
                "annotations": [],
                "non_nodules": [],
            }

            # Get reader ID (anonymized)
            reader_id = session.find(f"{ns}servicingRadiologistID")
            if reader_id is not None:
                session_data["reader_id"] = reader_id.text.strip()

            # Parse nodules/annotations
            for nodule in session.findall(f"{ns}unblindedReadNodule"):
                annotation = {
                    "raw_nodule_id": None,
                    "is_nodule_ge_3mm": True,  # Default assumption
                    "characteristics": {},
                    "rois": [],
                    "centroid_x": None,
                    "centroid_y": None,
                    "centroid_z": None,
                    "bbox_xmin": None,
                    "bbox_xmax": None,
                    "bbox_ymin": None,
                    "bbox_ymax": None,
                    "bbox_zmin": None,
                    "bbox_zmax": None,
                    "num_roi_slices": 0,
                }

                # Nodule ID
                nodule_id = nodule.find(f"{ns}noduleID")
                if nodule_id is not None:
                    annotation["raw_nodule_id"] = nodule_id.text.strip()

                # Check if it's a nodule >= 3mm (has characteristics)
                chars = nodule.find(f"{ns}characteristics")
                if chars is not None:
                    annotation["is_nodule_ge_3mm"] = True
                    for char_name in ["subtlety", "internalStructure", "calcification",
                                       "sphericity", "margin", "lobulation", "spiculation",
                                       "texture", "malignancy"]:
                        char_elem = chars.find(f"{ns}{char_name}")
                        if char_elem is not None:
                            try:
                                annotation["characteristics"][char_name] = int(char_elem.text.strip())
                            except (ValueError, AttributeError):
                                pass
                else:
                    annotation["is_nodule_ge_3mm"] = False

                # Parse ROIs
                all_x = []
                all_y = []
                all_z = []

                for roi in nodule.findall(f"{ns}roi"):
                    roi_data = {}

                    z_pos = roi.find(f"{ns}imageZposition")
                    if z_pos is not None:
                        try:
                            z_val = float(z_pos.text.strip())
                            roi_data["z"] = z_val
                            all_z.append(z_val)
                        except (ValueError, AttributeError):
                            pass

                    inclusion = roi.find(f"{ns}inclusion")
                    if inclusion is not None:
                        roi_data["inclusion"] = inclusion.text.strip().upper() == "TRUE"

                    # Parse edge maps
                    edge_maps = roi.findall(f"{ns}edgeMap")
                    roi_data["edge_count"] = len(edge_maps)

                    for em in edge_maps:
                        x = em.find(f"{ns}xCoord")
                        y = em.find(f"{ns}yCoord")
                        if x is not None and y is not None:
                            try:
                                x_val = int(x.text.strip())
                                y_val = int(y.text.strip())
                                all_x.append(x_val)
                                all_y.append(y_val)
                            except (ValueError, AttributeError):
                                pass

                    annotation["rois"].append(roi_data)

                # Compute centroid and bounding box
                if all_x and all_y and all_z:
                    annotation["centroid_x"] = sum(all_x) / len(all_x)
                    annotation["centroid_y"] = sum(all_y) / len(all_y)
                    annotation["centroid_z"] = sum(all_z) / len(all_z)
                    annotation["bbox_xmin"] = min(all_x)
                    annotation["bbox_xmax"] = max(all_x)
                    annotation["bbox_ymin"] = min(all_y)
                    annotation["bbox_ymax"] = max(all_y)
                    annotation["bbox_zmin"] = min(all_z)
                    annotation["bbox_zmax"] = max(all_z)
                    annotation["num_roi_slices"] = len(set(all_z))

                session_data["annotations"].append(annotation)

            # Parse non-nodules
            for non_nodule in session.findall(f"{ns}nonNodule"):
                nn_id = non_nodule.find(f"{ns}nonNoduleID")
                if nn_id is not None:
                    session_data["non_nodules"].append(nn_id.text.strip())

            result["reading_sessions"].append(session_data)

        return result

    except ET.ParseError as e:
        return {
            "xml_path": xml_path,
            "is_ct": True,
            "parse_success": False,
            "error": f"XML Parse Error: {str(e)}",
            "reading_sessions": [],
        }
    except Exception as e:
        return {
            "xml_path": xml_path,
            "is_ct": True,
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


def compute_distance_3d(x1, y1, z1, x2, y2, z2) -> float:
    """Compute Euclidean distance between two 3D points."""
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)


def merge_annotations_by_proximity(annotations: list, merge_distance: float) -> list:
    """Merge annotations across readers by spatial proximity.

    Args:
        annotations: List of reader-level annotations
        merge_distance: Maximum distance to consider annotations as same lesion

    Returns:
        List of consensus lesions, each containing merged annotations
    """
    if not annotations:
        return []

    # Group by patient_id + series_uid
    groups = defaultdict(list)
    for ann in annotations:
        key = (ann["patient_id"], ann["series_uid"])
        groups[key].append(ann)

    consensus_lesions = []

    for (patient_id, series_uid), group_annotations in groups.items():
        # Simple greedy merging
        used = set()
        clusters = []

        for i, ann in enumerate(group_annotations):
            if i in used:
                continue

            # Start a new cluster
            cluster = [ann]
            used.add(i)

            # Find nearby annotations
            for j, other_ann in enumerate(group_annotations):
                if j in used:
                    continue

                # Check if same reader
                if ann["reader_index"] == other_ann["reader_index"]:
                    continue

                # Check distance
                if (ann["centroid_x"] is not None and other_ann["centroid_x"] is not None):
                    dist = compute_distance_3d(
                        ann["centroid_x"], ann["centroid_y"], ann["centroid_z"],
                        other_ann["centroid_x"], other_ann["centroid_y"], other_ann["centroid_z"]
                    )

                    if dist <= merge_distance:
                        cluster.append(other_ann)
                        used.add(j)

            clusters.append(cluster)

        # Create consensus lesions from clusters
        for cluster in clusters:
            lesion = create_consensus_lesion(patient_id, series_uid, cluster)
            consensus_lesions.append(lesion)

    return consensus_lesions


def create_consensus_lesion(patient_id: str, series_uid: str, annotations: list) -> dict:
    """Create a consensus lesion from a cluster of annotations."""
    # Collect all reader scores
    reader_scores = []
    for ann in annotations:
        malignancy = ann.get("malignancy")
        if malignancy is not None:
            reader_scores.append(malignancy)

    # Compute centroid (average across all annotations)
    centroids_x = [a["centroid_x"] for a in annotations if a["centroid_x"] is not None]
    centroids_y = [a["centroid_y"] for a in annotations if a["centroid_y"] is not None]
    centroids_z = [a["centroid_z"] for a in annotations if a["centroid_z"] is not None]

    centroid_x = sum(centroids_x) / len(centroids_x) if centroids_x else None
    centroid_y = sum(centroids_y) / len(centroids_y) if centroids_y else None
    centroid_z = sum(centroids_z) / len(centroids_z) if centroids_z else None

    # Compute bounding box (union of all annotations)
    bbox_xmin = min([a["bbox_xmin"] for a in annotations if a["bbox_xmin"] is not None], default=None)
    bbox_xmax = max([a["bbox_xmax"] for a in annotations if a["bbox_xmax"] is not None], default=None)
    bbox_ymin = min([a["bbox_ymin"] for a in annotations if a["bbox_ymin"] is not None], default=None)
    bbox_ymax = max([a["bbox_ymax"] for a in annotations if a["bbox_ymax"] is not None], default=None)
    bbox_zmin = min([a["bbox_zmin"] for a in annotations if a["bbox_zmin"] is not None], default=None)
    bbox_zmax = max([a["bbox_zmax"] for a in annotations if a["bbox_zmax"] is not None], default=None)

    # Estimate diameter from bounding box
    if all(v is not None for v in [bbox_xmin, bbox_xmax, bbox_ymin, bbox_ymax, bbox_zmin, bbox_zmax]):
        dx = bbox_xmax - bbox_xmin
        dy = bbox_ymax - bbox_ymin
        dz = bbox_zmax - bbox_zmin
        diameter = max(dx, dy, dz)
    else:
        diameter = None

    # Compute score statistics
    if reader_scores:
        score_mean = sum(reader_scores) / len(reader_scores)
        score_std = (sum((s - score_mean) ** 2 for s in reader_scores) / len(reader_scores)) ** 0.5 if len(reader_scores) > 1 else 0.0
        score_min = min(reader_scores)
        score_max = max(reader_scores)
        score_range = score_max - score_min
    else:
        score_mean = None
        score_std = None
        score_min = None
        score_max = None
        score_range = None

    # Generate labels
    if score_mean is not None:
        # Strict hard label
        if score_mean <= 2:
            label_hard_strict = 0  # benign
        elif score_mean >= 4:
            label_hard_strict = 1  # malignant
        else:
            label_hard_strict = None  # ambiguous

        # Relaxed hard label
        if score_mean <= 2.5:
            label_hard_relaxed = 0  # benign
        elif score_mean >= 3.5:
            label_hard_relaxed = 1  # malignant
        else:
            label_hard_relaxed = None  # ambiguous

        # Three-class label
        if score_mean <= 2:
            label_three_class = "benign"
        elif score_mean >= 4:
            label_three_class = "malignant"
        else:
            label_three_class = "uncertain"

        # Soft label
        soft_label = (score_mean - 1) / 4

        # Uncertainty weight
        uncertainty_weight = 1 / (1 + score_std) if score_std is not None else 1.0
    else:
        label_hard_strict = None
        label_hard_relaxed = None
        label_three_class = None
        soft_label = None
        uncertainty_weight = None

    # Generate consensus lesion ID
    annotation_ids = [f"{a['patient_id']}_{a['reader_index']}_{a['raw_nodule_id']}" for a in annotations]
    raw_nodule_ids = [a["raw_nodule_id"] for a in annotations]

    # Create unique ID based on patient and position
    if centroid_x is not None and centroid_z is not None:
        consensus_lesion_id = f"{patient_id}_{series_uid}_{int(centroid_x)}_{int(centroid_y)}_{int(centroid_z)}"
    else:
        consensus_lesion_id = f"{patient_id}_{series_uid}_{len(annotations)}"

    return {
        "patient_id": patient_id,
        "series_uid": series_uid,
        "consensus_lesion_id": consensus_lesion_id,
        "num_reader_annotations": len(annotations),
        "reader_scores": str(reader_scores),
        "score_mean": round(score_mean, 4) if score_mean is not None else None,
        "score_std": round(score_std, 4) if score_std is not None else None,
        "score_min": score_min,
        "score_max": score_max,
        "score_range": score_range,
        "consensus_centroid_x": round(centroid_x, 2) if centroid_x is not None else None,
        "consensus_centroid_y": round(centroid_y, 2) if centroid_y is not None else None,
        "consensus_centroid_z": round(centroid_z, 2) if centroid_z is not None else None,
        "consensus_diameter_estimate": diameter,
        "label_hard_strict": label_hard_strict,
        "label_hard_relaxed": label_hard_relaxed,
        "label_three_class": label_three_class,
        "soft_label": round(soft_label, 4) if soft_label is not None else None,
        "uncertainty_weight": round(uncertainty_weight, 4) if uncertainty_weight is not None else None,
        "annotation_ids": str(annotation_ids),
        "raw_nodule_ids": str(raw_nodule_ids),
        "bbox_xmin": bbox_xmin,
        "bbox_xmax": bbox_xmax,
        "bbox_ymin": bbox_ymin,
        "bbox_ymax": bbox_ymax,
        "bbox_zmin": bbox_zmin,
        "bbox_zmax": bbox_zmax,
    }


def main():
    parser = argparse.ArgumentParser(description="Build consensus lesion-level manifest")
    parser.add_argument("--lidc-root", type=str, required=True, help="Root LIDC-IDRI directory")
    parser.add_argument("--xml-summary", type=str, help="Existing XML summary (not used, for compatibility)")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--merge-distance-mm", type=float, nargs="+", default=[5, 10, 15],
                        help="Merge distances in mm (default: 5 10 15)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Find all XML files
    print("Finding CT XML files...")
    xml_files = []
    lidc_dir = os.path.join(args.lidc_root, "LIDC-IDRI")
    if not os.path.isdir(lidc_dir):
        lidc_dir = args.lidc_root

    for root, dirs, files in os.walk(lidc_dir):
        for f in files:
            if f.endswith(".xml"):
                xml_files.append(os.path.join(root, f))

    print(f"Found {len(xml_files)} XML files total")

    # Parse all CT XML files
    print("Parsing CT XML files...")
    all_reader_annotations = []
    parse_errors = []
    ct_file_count = 0
    cxr_file_count = 0
    other_file_count = 0
    sessions_per_file = []

    for i, xml_path in enumerate(xml_files):
        if (i + 1) % 200 == 0:
            print(f"  Parsed {i + 1}/{len(xml_files)} files...")

        result = parse_ct_xml_file(xml_path)

        if not result["is_ct"]:
            cxr_file_count += 1
            continue

        if not result["parse_success"]:
            parse_errors.append({
                "xml_path": xml_path,
                "error": result["error"],
            })
            other_file_count += 1
            continue

        ct_file_count += 1
        patient_id = extract_patient_id_from_path(xml_path)
        series_uid = result["series_uid"]

        sessions_per_file.append(len(result["reading_sessions"]))

        # Extract reader-level annotations
        for session in result["reading_sessions"]:
            reader_index = session["reader_index"]

            for ann in session["annotations"]:
                # Skip non-nodules (no characteristics) and small nodules without malignancy
                if not ann["is_nodule_ge_3mm"] and "malignancy" not in ann["characteristics"]:
                    continue

                reader_annotation = {
                    "patient_id": patient_id,
                    "xml_file": xml_path,
                    "study_uid": result["study_uid"],
                    "series_uid": series_uid,
                    "reading_session_id": f"{patient_id}_{reader_index}",
                    "reader_index": reader_index,
                    "raw_nodule_id": ann["raw_nodule_id"],
                    "annotation_id": f"{patient_id}_{reader_index}_{ann['raw_nodule_id']}",
                    "is_nodule_ge_3mm": ann["is_nodule_ge_3mm"],
                    "malignancy": ann["characteristics"].get("malignancy"),
                    "subtlety": ann["characteristics"].get("subtlety"),
                    "internal_structure": ann["characteristics"].get("internalStructure"),
                    "calcification": ann["characteristics"].get("calcification"),
                    "sphericity": ann["characteristics"].get("sphericity"),
                    "margin": ann["characteristics"].get("margin"),
                    "lobulation": ann["characteristics"].get("lobulation"),
                    "spiculation": ann["characteristics"].get("spiculation"),
                    "texture": ann["characteristics"].get("texture"),
                    "num_roi_slices": ann["num_roi_slices"],
                    "z_positions": str([r.get("z") for r in ann["rois"] if "z" in r]),
                    "centroid_x": ann["centroid_x"],
                    "centroid_y": ann["centroid_y"],
                    "centroid_z": ann["centroid_z"],
                    "bbox_xmin": ann["bbox_xmin"],
                    "bbox_xmax": ann["bbox_xmax"],
                    "bbox_ymin": ann["bbox_ymin"],
                    "bbox_ymax": ann["bbox_ymax"],
                    "bbox_zmin": ann["bbox_zmin"],
                    "bbox_zmax": ann["bbox_zmax"],
                }
                all_reader_annotations.append(reader_annotation)

    print(f"\nParsing complete:")
    print(f"  CT XML files: {ct_file_count}")
    print(f"  CXR XML files (skipped): {cxr_file_count}")
    print(f"  Parse errors: {len(parse_errors)}")
    print(f"  Total reader annotations: {len(all_reader_annotations)}")

    # Save reader-level annotations
    print("\nSaving reader-level annotations...")
    reader_df = pd.DataFrame(all_reader_annotations)
    reader_df.to_csv(os.path.join(args.out_dir, "reader_level_annotations.csv"), index=False)
    print(f"  Saved {len(reader_df)} reader-level annotations")

    # Print statistics
    print("\n=== Reader-level Statistics ===")
    print(f"Unique patients: {reader_df['patient_id'].nunique()}")
    print(f"Unique series: {reader_df['series_uid'].nunique()}")
    print(f"Annotations with malignancy score: {reader_df['malignancy'].notna().sum()}")

    # Sessions per file
    if sessions_per_file:
        from collections import Counter
        session_counts = Counter(sessions_per_file)
        print(f"\nSessions per CT XML file:")
        for count, n_files in sorted(session_counts.items()):
            print(f"  {count} sessions: {n_files} files")

    # Malignancy distribution
    if reader_df['malignancy'].notna().any():
        print(f"\nMalignancy score distribution (reader level):")
        mal_dist = reader_df['malignancy'].value_counts().sort_index()
        for score, count in mal_dist.items():
            print(f"  Score {int(score)}: {count}")

    # Merge annotations by proximity for different thresholds
    print("\n=== Merging Annotations by Proximity ===")
    summary_rows = []

    for merge_distance in args.merge_distance_mm:
        print(f"\nMerge distance: {merge_distance} mm")

        consensus_lesions = merge_annotations_by_proximity(all_reader_annotations, merge_distance)
        consensus_df = pd.DataFrame(consensus_lesions)

        # Save consensus lesions (only for default distance)
        if merge_distance == 10:
            consensus_df.to_csv(os.path.join(args.out_dir, "consensus_lesions.csv"), index=False)
            print(f"  Saved {len(consensus_df)} consensus lesions")

        # Compute statistics
        lesions_with_score = consensus_df[consensus_df['score_mean'].notna()]
        reader_counts = consensus_df['num_reader_annotations'].value_counts().sort_index()

        strict_benign = (consensus_df['label_hard_strict'] == 0).sum()
        strict_malignant = (consensus_df['label_hard_strict'] == 1).sum()
        relaxed_benign = (consensus_df['label_hard_relaxed'] == 0).sum()
        relaxed_malignant = (consensus_df['label_hard_relaxed'] == 1).sum()
        ambiguous = consensus_df['label_hard_strict'].isna().sum()

        print(f"  Total consensus lesions: {len(consensus_df)}")
        print(f"  Lesions with score: {len(lesions_with_score)}")
        print(f"  Reader counts: {dict(reader_counts)}")
        print(f"  Strict benign: {strict_benign}")
        print(f"  Strict malignant: {strict_malignant}")
        print(f"  Relaxed benign: {relaxed_benign}")
        print(f"  Relaxed malignant: {relaxed_malignant}")

        summary_rows.append({
            "merge_threshold": merge_distance,
            "reader_level_annotations": len(all_reader_annotations),
            "consensus_lesions": len(consensus_df),
            "lesions_with_1_reader": reader_counts.get(1, 0),
            "lesions_with_2_readers": reader_counts.get(2, 0),
            "lesions_with_3_readers": reader_counts.get(3, 0),
            "lesions_with_4_readers": reader_counts.get(4, 0),
            "lesions_with_score": len(lesions_with_score),
            "strict_benign": strict_benign,
            "strict_malignant": strict_malignant,
            "ambiguous_score3": ambiguous,
            "relaxed_benign": relaxed_benign,
            "relaxed_malignant": relaxed_malignant,
            "soft_label_available": consensus_df['soft_label'].notna().sum(),
        })

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(args.out_dir, "consensus_summary_by_threshold.csv"), index=False)
    print(f"\nSaved consensus summary by threshold")

    # Save parse errors
    if parse_errors:
        errors_df = pd.DataFrame(parse_errors)
        errors_df.to_csv(os.path.join(args.out_dir, "xml_parse_errors_new.csv"), index=False)

    print(f"\nOutputs saved to: {args.out_dir}")
    print("  - reader_level_annotations.csv")
    print("  - consensus_lesions.csv")
    print("  - consensus_summary_by_threshold.csv")


if __name__ == "__main__":
    main()
