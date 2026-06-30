#!/usr/bin/env python3
"""Full ROI extraction from LIDC-IDRI DICOM files.

This script:
1. Loads clean consensus lesions
2. Extracts 3D ROI patches from DICOM
3. Saves patches as .npy files
4. Generates sample PNGs for visual inspection
"""

import argparse
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    print("WARNING: pydicom not available.")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def find_dicom_files(lidc_root: str, patient_id: str) -> list:
    """Find all DICOM files for a patient."""
    patient_dir = os.path.join(lidc_root, "LIDC-IDRI", patient_id)
    if not os.path.isdir(patient_dir):
        patient_dir = os.path.join(lidc_root, patient_id)
        if not os.path.isdir(patient_dir):
            return []

    dicom_files = []
    for root, dirs, files in os.walk(patient_dir):
        for f in files:
            fpath = os.path.join(root, f)
            # Check common DICOM extensions or try to read
            if f.lower().endswith(('.dcm', '.dicom')):
                dicom_files.append(fpath)
            elif not f.startswith('.'):
                # Try to read as DICOM
                try:
                    ds = pydicom.dcmread(fpath, force=True, stop_before_pixels=True)
                    if hasattr(ds, 'SOPInstanceUID'):
                        dicom_files.append(fpath)
                except:
                    pass

    return dicom_files


def load_dicom_volume(dicom_files: list, series_uid: str = None) -> tuple:
    """Load a 3D volume from DICOM files."""
    slices = []
    for fpath in dicom_files:
        try:
            ds = pydicom.dcmread(fpath, force=True)
            if hasattr(ds, 'pixel_array'):
                # Filter by series UID if provided
                if series_uid and hasattr(ds, 'SeriesInstanceUID'):
                    if ds.SeriesInstanceUID != series_uid:
                        continue
                slices.append(ds)
        except:
            continue

    if not slices:
        return None, None, None, None

    # Filter to consistent shape
    shapes = [s.pixel_array.shape for s in slices]
    shape_counts = Counter(shapes)
    most_common_shape = shape_counts.most_common(1)[0][0]
    slices = [s for s, shape in zip(slices, shapes) if shape == most_common_shape]

    if not slices:
        return None, None, None, None

    # Sort slices
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except:
        try:
            slices.sort(key=lambda s: int(s.InstanceNumber))
        except:
            pass

    # Get metadata
    try:
        pixel_spacing = [float(slices[0].PixelSpacing[0]), float(slices[0].PixelSpacing[1])]
    except:
        pixel_spacing = [1.0, 1.0]

    try:
        slice_thickness = float(slices[0].SliceThickness)
    except:
        try:
            slice_thickness = abs(float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2]))
        except:
            slice_thickness = 1.0

    # Build volume
    volume = []
    slice_positions = []

    for s in slices:
        try:
            pixel_array = s.pixel_array.astype(np.float32)
            rescale_slope = float(getattr(s, 'RescaleSlope', 1.0))
            rescale_intercept = float(getattr(s, 'RescaleIntercept', 0.0))
            hu_array = pixel_array * rescale_slope + rescale_intercept
            volume.append(hu_array)
            slice_positions.append(float(s.ImagePositionPatient[2]))
        except:
            continue

    if not volume:
        return None, None, None, None

    volume = np.stack(volume, axis=0)
    return volume, slice_positions, pixel_spacing, slice_thickness


def extract_roi_patch(volume: np.ndarray, centroid: tuple, patch_size: tuple) -> tuple:
    """Extract a 3D ROI patch from a volume."""
    cx, cy, cz = centroid
    pz, py, px = patch_size

    # Convert to voxel coordinates
    try:
        # Find closest slice
        slice_idx = int(round(cz))
        voxel_x = int(round(cx))
        voxel_y = int(round(cy))
        voxel_z = slice_idx
    except Exception as e:
        return None, False, f"Coordinate conversion error: {str(e)}"

    # Compute patch bounds
    half_pz = pz // 2
    half_py = py // 2
    half_px = px // 2

    z_start = voxel_z - half_pz
    z_end = z_start + pz
    y_start = voxel_y - half_py
    y_end = y_start + py
    x_start = voxel_x - half_px
    x_end = x_start + px

    # Check bounds
    vol_shape = volume.shape

    # Compute padding
    pad_z_before = max(0, -z_start)
    pad_z_after = max(0, z_end - vol_shape[0])
    pad_y_before = max(0, -y_start)
    pad_y_after = max(0, y_end - vol_shape[1])
    pad_x_before = max(0, -x_start)
    pad_x_after = max(0, x_end - vol_shape[2])

    # Clamp to volume bounds
    z_start_c = max(0, z_start)
    z_end_c = min(vol_shape[0], z_end)
    y_start_c = max(0, y_start)
    y_end_c = min(vol_shape[1], y_end)
    x_start_c = max(0, x_start)
    x_end_c = min(vol_shape[2], x_end)

    # Extract patch
    patch = volume[z_start_c:z_end_c, y_start_c:y_end_c, x_start_c:x_end_c]

    # Apply padding if needed
    if any([pad_z_before, pad_z_after, pad_y_before, pad_y_after, pad_x_before, pad_x_after]):
        patch = np.pad(patch,
                      ((pad_z_before, pad_z_after),
                       (pad_y_before, pad_y_after),
                       (pad_x_before, pad_x_after)),
                      mode='constant', constant_values=-1024)

    return patch, True, None


def save_patch_png(patch: np.ndarray, output_path: str, title: str = ""):
    """Save a center slice PNG."""
    if not HAS_MATPLOTLIB:
        return
    try:
        center_slice = patch.shape[0] // 2
        slice_2d = patch[center_slice]
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(slice_2d, cmap='gray', vmin=-1000, vmax=400)
        ax.set_title(title, fontsize=8)
        ax.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
    except:
        pass


def main():
    parser = argparse.ArgumentParser(description="Full ROI extraction from LIDC-IDRI")
    parser.add_argument("--lidc-root", type=str, required=True, help="Root LIDC-IDRI directory")
    parser.add_argument("--consensus-clean", type=str, required=True, help="Clean consensus lesions CSV")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--patch-size", type=int, nargs=3, default=[64, 64, 64], help="Patch size")
    parser.add_argument("--only-clean-main", action="store_true", help="Only extract clean_for_main=True")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "patches"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "sample_pngs"), exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Load clean consensus lesions
    print("Loading clean consensus lesions...")
    df = pd.read_csv(args.consensus_clean)
    print(f"  Total lesions: {len(df)}")

    if args.only_clean_main:
        df = df[df['is_clean_for_main'] == True].copy()
        print(f"  After filtering clean_for_main: {len(df)}")

    # Filter to lesions with scores
    df = df[df['score_mean'].notna()].copy()
    print(f"  With score_mean: {len(df)}")

    # Add label_group for PNG sampling
    df['label_group'] = df.apply(
        lambda r: 'benign' if r['score_mean'] <= 2 else ('malignant' if r['score_mean'] >= 4 else 'ambiguous'),
        axis=1
    )

    print(f"\nLabel group distribution:")
    for group, count in df['label_group'].value_counts().items():
        print(f"  {group}: {count}")

    # Cache for DICOM files per patient
    dicom_cache = {}
    manifest_rows = []
    failed_extractions = []
    success_count = 0
    fail_count = 0

    # PNG sampling: save 20 per group
    png_budget = {'benign': 20, 'ambiguous': 20, 'malignant': 20}
    png_saved = {'benign': 0, 'ambiguous': 0, 'malignant': 0}

    print(f"\nExtracting ROIs for {len(df)} lesions...")

    for idx, row in df.iterrows():
        patient_id = row['patient_id']
        series_uid = row['series_uid']
        lesion_id = row['consensus_lesion_id']
        label_group = row['label_group']

        if (success_count + fail_count + 1) % 100 == 0:
            print(f"  Processed {success_count + fail_count + 1}/{len(df)}... ({success_count} ok, {fail_count} fail)")

        # Generate unique sample_id
        sample_id = f"{patient_id}_{lesion_id}"

        # Find DICOM files (cached)
        if patient_id not in dicom_cache:
            dicom_cache[patient_id] = find_dicom_files(args.lidc_root, patient_id)
        dicom_files = dicom_cache[patient_id]

        if not dicom_files:
            failed_extractions.append({
                "sample_id": sample_id,
                "patient_id": patient_id,
                "consensus_lesion_id": lesion_id,
                "failure_reason": "DICOM files not found",
            })
            fail_count += 1
            continue

        # Load volume
        volume, slice_positions, pixel_spacing, slice_thickness = load_dicom_volume(dicom_files, series_uid)

        if volume is None:
            failed_extractions.append({
                "sample_id": sample_id,
                "patient_id": patient_id,
                "consensus_lesion_id": lesion_id,
                "failure_reason": "Failed to load DICOM volume",
            })
            fail_count += 1
            continue

        # Extract centroid
        centroid = (row['consensus_centroid_x'], row['consensus_centroid_y'], row['consensus_centroid_z'])

        # Extract patch
        patch, success, failure_reason = extract_roi_patch(volume, centroid, tuple(args.patch_size))

        if not success:
            failed_extractions.append({
                "sample_id": sample_id,
                "patient_id": patient_id,
                "consensus_lesion_id": lesion_id,
                "failure_reason": failure_reason,
            })
            fail_count += 1
            continue

        # Save patch
        patch_filename = f"{sample_id}.npy"
        patch_path = os.path.join(args.out_dir, "patches", patch_filename)

        # Check for existing file
        if os.path.exists(patch_path):
            patch_filename = f"{sample_id}_{idx}.npy"
            patch_path = os.path.join(args.out_dir, "patches", patch_filename)

        np.save(patch_path, patch)

        # Save sample PNG (limited per group)
        if png_saved[label_group] < png_budget[label_group]:
            png_filename = f"{sample_id}.png"
            png_path = os.path.join(args.out_dir, "sample_pngs", png_filename)
            save_patch_png(patch, png_path,
                          title=f"{patient_id} | {label_group} | score={row['score_mean']:.2f}")
            png_saved[label_group] += 1

        manifest_rows.append({
            "sample_id": sample_id,
            "patient_id": patient_id,
            "series_uid": series_uid,
            "consensus_lesion_id": lesion_id,
            "patch_path": patch_path,
            "score_mean": row['score_mean'],
            "score_std": row['score_std'],
            "score_min": row['score_min'],
            "score_max": row['score_max'],
            "score_range": row['score_range'],
            "num_reader_annotations": row['num_reader_annotations'],
            "reader_scores": row['reader_scores'],
            "label_hard_strict": row['label_hard_strict'],
            "label_hard_relaxed": row['label_hard_relaxed'],
            "label_three_class": row['label_three_class'],
            "soft_label": row['soft_label'],
            "uncertainty_weight": row['uncertainty_weight'],
            "is_clean_for_main": row['is_clean_for_main'],
            "label_group": label_group,
            "patch_shape": str(patch.shape),
            "patch_min": float(patch.min()),
            "patch_max": float(patch.max()),
            "patch_mean": float(patch.mean()),
            "patch_std": float(patch.std()),
            "extraction_status": "success",
            "failure_reason": None,
        })
        success_count += 1

    # Save manifest
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(os.path.join(args.out_dir, "full_roi_manifest.csv"), index=False)

    # Save failed extractions
    if failed_extractions:
        failed_df = pd.DataFrame(failed_extractions)
        failed_df.to_csv(os.path.join(args.out_dir, "failed_extractions.csv"), index=False)

    # Compute summary
    print(f"\n=== Extraction Summary ===")
    print(f"Total attempted: {len(df)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {fail_count}")
    print(f"Success rate: {success_count / max(len(df), 1) * 100:.1f}%")
    print(f"Patch files: {len(os.listdir(os.path.join(args.out_dir, 'patches')))}")
    print(f"Sample PNGs: {len(os.listdir(os.path.join(args.out_dir, 'sample_pngs')))}")

    # Verification
    if manifest_rows:
        print(f"\nVerification:")
        print(f"  Manifest rows: {len(manifest_df)}")
        print(f"  Success rows: {(manifest_df['extraction_status'] == 'success').sum()}")
        print(f"  Unique sample_ids: {manifest_df['sample_id'].nunique()}")
        print(f"  Unique consensus_lesion_ids: {manifest_df['consensus_lesion_id'].nunique()}")
        print(f"  Patch files on disk: {len(os.listdir(os.path.join(args.out_dir, 'patches')))}")

    # Summary by group
    summary_rows = []
    for group in ['benign', 'ambiguous', 'malignant']:
        group_manifest = manifest_df[manifest_df['label_group'] == group] if len(manifest_df) > 0 else pd.DataFrame()
        summary_rows.append({
            "label_group": group,
            "attempted": len(df[df['label_group'] == group]),
            "successful": len(group_manifest),
            "success_rate": len(group_manifest) / max(len(df[df['label_group'] == group]), 1) * 100,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(args.out_dir, "full_extraction_summary.csv"), index=False)

    print(f"\nOutputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
