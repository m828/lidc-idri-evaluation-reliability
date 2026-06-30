#!/usr/bin/env python3
"""Extract ProCAN-style diagnostic ROIs without overwriting existing ROI files.

Outputs:
- outputs/procan_faithful_rois_v1/patches32/*.npy
- outputs/procan_faithful_rois_v1/patches64/*.npy
- outputs/paper_diagnostics_v1/procan_style_roi_extraction_summary.csv

Default coordinate mode is `dicom_pixel_zworld`, matching the local LIDC XML
parsing convention: x/y are in image pixel coordinates and z is DICOM physical
slice position. The older full ROI extraction incorrectly treated z as a slice
index; this script does not reuse that behavior unless explicitly requested.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "outputs" / "paper_diagnostics_v1" / "best_procan_candidate_manifest.csv"
DEFAULT_OUT = ROOT / "outputs" / "procan_faithful_rois_v1"
DEFAULT_REPORT = ROOT / "outputs" / "paper_diagnostics_v1" / "procan_style_roi_extraction_summary.csv"


def find_dicom_files(dicom_root: Path, patient_id: str) -> List[Path]:
    patient_dir = dicom_root / patient_id
    if patient_dir.exists():
        return sorted(patient_dir.rglob("*.dcm"))
    return sorted(dicom_root.rglob(f"{patient_id}/**/*.dcm"))


def load_dicom_series(dicom_root: Path, patient_id: str, series_uid: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import pydicom  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime dependency
        raise RuntimeError("pydicom is required for DICOM extraction") from exc

    files = find_dicom_files(dicom_root, patient_id)
    if not files:
        raise FileNotFoundError(f"DICOM files not found for patient_id={patient_id}")

    selected: List[Tuple[Path, float, int]] = []
    for path in files:
        try:
            ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            if str(getattr(ds, "SeriesInstanceUID", "")) != series_uid:
                continue
            try:
                z = float(ds.ImagePositionPatient[2])
            except Exception:
                z = float(getattr(ds, "SliceLocation", getattr(ds, "InstanceNumber", len(selected))))
            inst = int(getattr(ds, "InstanceNumber", len(selected)))
            selected.append((path, z, inst))
        except Exception:
            continue
    if not selected:
        raise FileNotFoundError(f"Series {series_uid} not found for patient_id={patient_id}")

    selected.sort(key=lambda item: (item[1], item[2]))
    arrays: List[np.ndarray] = []
    z_positions: List[float] = []
    pixel_spacing = np.asarray([1.0, 1.0], dtype=float)
    ref_shape: Optional[Tuple[int, int]] = None
    for path, z, _inst in selected:
        try:
            ds = pydicom.dcmread(str(path), force=True)
            arr = ds.pixel_array.astype(np.float32)
            if ref_shape is None:
                ref_shape = tuple(arr.shape)
                try:
                    pixel_spacing = np.asarray([float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1])], dtype=float)
                except Exception:
                    pixel_spacing = np.asarray([1.0, 1.0], dtype=float)
            if tuple(arr.shape) != ref_shape:
                continue
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            arrays.append(arr * slope + intercept)
            z_positions.append(z)
        except Exception:
            continue
    if not arrays:
        raise RuntimeError(f"No readable DICOM slices for patient_id={patient_id}, series_uid={series_uid}")
    return np.stack(arrays, axis=0).astype(np.float32), np.asarray(z_positions, dtype=float), pixel_spacing


def find_mhd(series_uid: str, luna_root: Path) -> Optional[Path]:
    candidates = list(luna_root.glob(f"subset*/subset*/{series_uid}.mhd"))
    if candidates:
        return candidates[0]
    candidates = list(luna_root.glob(f"**/{series_uid}.mhd"))
    return candidates[0] if candidates else None


def read_mhd(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        import SimpleITK as sitk  # type: ignore
    except Exception as exc:
        raise RuntimeError("SimpleITK is required to read MHD files") from exc
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # z, y, x
    spacing_xyz = np.asarray(img.GetSpacing(), dtype=float)
    origin_xyz = np.asarray(img.GetOrigin(), dtype=float)
    return arr, spacing_xyz, origin_xyz


def world_to_zyx(world_xyz: np.ndarray, spacing_xyz: np.ndarray, origin_xyz: np.ndarray) -> np.ndarray:
    index_xyz = (world_xyz - origin_xyz) / spacing_xyz
    return np.asarray([index_xyz[2], index_xyz[1], index_xyz[0]], dtype=float)


def crop_with_padding(arr: np.ndarray, center_zyx: np.ndarray, size_zyx: np.ndarray, pad_value: float = -1000.0) -> Tuple[np.ndarray, float]:
    size = np.maximum(np.asarray(size_zyx, dtype=int), 1)
    center = np.asarray(np.round(center_zyx), dtype=int)
    start = center - size // 2
    end = start + size
    out = np.full(tuple(size.tolist()), pad_value, dtype=np.float32)
    pad_mask = np.ones(tuple(size.tolist()), dtype=bool)

    src_start = np.maximum(start, 0)
    src_end = np.minimum(end, np.asarray(arr.shape, dtype=int))
    dst_start = src_start - start
    dst_end = dst_start + (src_end - src_start)

    if np.all(src_end > src_start):
        out[dst_start[0]:dst_end[0], dst_start[1]:dst_end[1], dst_start[2]:dst_end[2]] = arr[src_start[0]:src_end[0], src_start[1]:src_end[1], src_start[2]:src_end[2]]
        pad_mask[dst_start[0]:dst_end[0], dst_start[1]:dst_end[1], dst_start[2]:dst_end[2]] = False
    return out, float(pad_mask.mean())


def resize_to_zyx(arr: np.ndarray, size: Tuple[int, int, int]) -> np.ndarray:
    x = torch.from_numpy(arr.astype(np.float32))[None, None]
    y = torch.nn.functional.interpolate(x, size=size, mode="trilinear", align_corners=False)
    return y[0, 0].numpy().astype(np.float32)


def normalize_procan(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, -1000.0, 400.0)
    return ((arr + 1000.0) / 1400.0).astype(np.float32)


def label_from_row(row: pd.Series) -> Optional[int]:
    for col in ["label_candidate", "label_protocol", "label_hard_strict"]:
        if col in row.index and not pd.isna(row[col]):
            return int(float(row[col]) >= 0.5)
    if "median_rating" in row.index and not pd.isna(row["median_rating"]):
        m = float(row["median_rating"])
        if m == 3.0:
            return None
        return int(m > 3.0)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--dicom-root", required=True, help="Path to the local LIDC-IDRI DICOM directory.")
    parser.add_argument("--luna-root", default="", help="Optional path to local LUNA16/LIDC MHD files for MHD coordinate modes.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--summary", default=str(DEFAULT_REPORT))
    parser.add_argument("--centroid-mode", choices=["dicom_pixel_zworld", "dicom_pixel_zindex", "mhd_world", "mhd_index"], default="dicom_pixel_zworld")
    parser.add_argument("--limit", type=int, default=0, help="Optional small-sample extraction limit for validation.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    patches32 = out_dir / "patches32"
    patches64 = out_dir / "patches64"
    patches32.mkdir(parents=True, exist_ok=True)
    patches64.mkdir(parents=True, exist_ok=True)
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    if args.limit and args.limit > 0:
        df = df.head(args.limit).copy()

    required = {"series_uid", "centroid_x", "centroid_y", "centroid_z", "patient_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    rows: List[Dict[str, Any]] = []
    dicom_root = Path(args.dicom_root)
    luna_root = Path(args.luna_root)
    dicom_cache: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    mhd_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for i, row in df.iterrows():
        sample_id = str(row.get("sample_id", row.get("consensus_lesion_id", f"sample_{i:06d}")))
        patient_id = str(row["patient_id"])
        series_uid = str(row["series_uid"])
        out32 = patches32 / f"{sample_id}.npy"
        out64 = patches64 / f"{sample_id}.npy"
        label = label_from_row(row)
        base: Dict[str, Any] = {
            "sample_id": sample_id,
            "patient_id": patient_id,
            "series_uid": series_uid,
            "label": "" if label is None else label,
            "patch32_path": str(out32),
            "patch64_path": str(out64),
            "success": False,
            "failure_reason": "",
            "centroid_mode": args.centroid_mode,
        }
        try:
            centroid_xyz = np.asarray([float(row["centroid_x"]), float(row["centroid_y"]), float(row["centroid_z"])], dtype=float)
            if args.centroid_mode.startswith("dicom"):
                key = (patient_id, series_uid)
                if key not in dicom_cache:
                    dicom_cache[key] = load_dicom_series(dicom_root, patient_id, series_uid)
                arr, z_positions, pixel_spacing_yx = dicom_cache[key]
                z_spacing = float(np.median(np.abs(np.diff(np.sort(z_positions))))) if len(z_positions) > 1 else 1.0
                if not np.isfinite(z_spacing) or z_spacing <= 0:
                    z_spacing = 1.0
                z_idx = int(round(centroid_xyz[2])) if args.centroid_mode == "dicom_pixel_zindex" else int(np.argmin(np.abs(z_positions - centroid_xyz[2])))
                center_zyx = np.asarray([z_idx, centroid_xyz[1], centroid_xyz[0]], dtype=float)
                size_zyx = np.ceil(np.asarray([32.0 / z_spacing, 32.0 / pixel_spacing_yx[0], 32.0 / pixel_spacing_yx[1]], dtype=float)).astype(int)
                crop, padding_fraction = crop_with_padding(arr, center_zyx, size_zyx, pad_value=-1000.0)
                base.update({
                    "z_spacing": z_spacing,
                    "pixel_spacing_yx": json.dumps(pixel_spacing_yx.tolist()),
                    "center_zyx": json.dumps(center_zyx.tolist()),
                    "crop_size_zyx_vox": json.dumps(size_zyx.astype(int).tolist()),
                })
            else:
                mhd = find_mhd(series_uid, luna_root)
                if mhd is None:
                    raise FileNotFoundError(f"MHD not found for series_uid={series_uid}")
                if series_uid not in mhd_cache:
                    mhd_cache[series_uid] = read_mhd(mhd)
                arr, spacing_xyz, origin_xyz = mhd_cache[series_uid]
                center_zyx = world_to_zyx(centroid_xyz, spacing_xyz, origin_xyz) if args.centroid_mode == "mhd_world" else np.asarray([centroid_xyz[2], centroid_xyz[1], centroid_xyz[0]], dtype=float)
                size_zyx = np.ceil(np.asarray([32.0 / spacing_xyz[2], 32.0 / spacing_xyz[1], 32.0 / spacing_xyz[0]], dtype=float)).astype(int)
                crop, padding_fraction = crop_with_padding(arr, center_zyx, size_zyx, pad_value=-1000.0)
                base.update({
                    "spacing_xyz": json.dumps(spacing_xyz.tolist()),
                    "origin_xyz": json.dumps(origin_xyz.tolist()),
                    "center_zyx": json.dumps(center_zyx.tolist()),
                    "crop_size_zyx_vox": json.dumps(size_zyx.astype(int).tolist()),
                    "mhd_path": str(mhd),
                })

            norm_crop = normalize_procan(crop)
            patch32 = resize_to_zyx(norm_crop, (32, 32, 32))
            patch64 = resize_to_zyx(norm_crop, (64, 64, 64))
            np.save(out32, patch32)
            np.save(out64, patch64)
            base.update({
                "success": True,
                "padding_fraction": padding_fraction,
                "raw_min": float(np.min(crop)),
                "raw_max": float(np.max(crop)),
                "raw_mean": float(np.mean(crop)),
                "raw_std": float(np.std(crop)),
                "norm_min": float(np.min(patch32)),
                "norm_max": float(np.max(patch32)),
                "norm_mean": float(np.mean(patch32)),
                "norm_std": float(np.std(patch32)),
            })
        except Exception as exc:
            base["failure_reason"] = str(exc)
        rows.append(base)

    fieldnames: List[str] = []
    for result in rows:
        for key in result:
            if key not in fieldnames:
                fieldnames.append(key)
    with Path(args.summary).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    success = sum(1 for result in rows if result.get("success"))
    padding = [float(result.get("padding_fraction", np.nan)) for result in rows if result.get("success")]
    print(json.dumps({
        "rows": len(rows),
        "success": success,
        "success_rate": success / max(len(rows), 1),
        "padding_fraction_mean": float(np.nanmean(padding)) if padding else None,
    }, indent=2))


if __name__ == "__main__":
    main()
