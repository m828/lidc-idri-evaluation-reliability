"""Unified 3D nodule dataset loader and patient-level split helpers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data_utils import ensure_4d, load_array


def _to_bool_series(series: pd.Series) -> pd.Series:
    if series is None:
        return pd.Series(dtype=bool)
    return series.fillna(False).astype(bool)


def _safe_float(value) -> Optional[float]:
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _resolve_numeric_label(row: pd.Series, label_mode: str, label_column: str, threshold: float = 3.0) -> Optional[float]:
    if label_mode == "column":
        return _safe_float(row.get(label_column))
    if label_mode == "hard_strict":
        v = _safe_float(row.get(label_column, np.nan))
        if v is None:
            return None
        if v <= 2:
            return 0.0
        if v >= 4:
            return 1.0
        return None
    if label_mode == "hard_relaxed":
        v = _safe_float(row.get(label_column, np.nan))
        if v is None:
            return None
        if v <= 2.5:
            return 0.0
        if v >= 3.5:
            return 1.0
        return None
    if label_mode == "midpoint_binary":
        v = _safe_float(row.get(label_column, np.nan))
        if v is None:
            return None
        return 1.0 if v >= threshold else 0.0
    return _safe_float(row.get(label_column))


def build_patient_splits(
    df: pd.DataFrame,
    *,
    patient_col: str,
    label_col: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    num_buckets: int = 5,
) -> Dict[str, int]:
    if "split" in df.columns:
        existing = set(df["split"].dropna().unique())
        if {"train", "val", "test"}.issubset(existing):
            return {
                "train": int((df["split"] == "train").sum()),
                "val": int((df["split"] == "val").sum()),
                "test": int((df["split"] == "test").sum()),
            }

    assert train_ratio + val_ratio + test_ratio > 0, "Split ratios must sum > 0"
    total = train_ratio + val_ratio + test_ratio
    train_ratio = train_ratio / total
    val_ratio = val_ratio / total
    test_ratio = test_ratio / total

    patients = df[patient_col].dropna().unique().tolist()
    if len(patients) == 0:
        raise ValueError("No patients available for split.")

    patient_labels = (
        df.groupby(patient_col)[label_col]
        .apply(lambda x: int(np.round(np.nanmean(np.asarray(x, dtype=float)))) if len(x) else 0)
        .astype(int)
    )
    patient_labels = patient_labels.reindex(patients).fillna(0).astype(int)

    rs = np.random.RandomState(seed)
    buckets: Dict[int, list] = {k: [] for k in range(num_buckets)}
    for p in patients:
        lbl = int(patient_labels.loc[p])
        k = lbl if lbl <= 1 else 1
        buckets[k].append(p)

    split_map: Dict[str, str] = {}
    for bucket_patients in buckets.values():
        rs.shuffle(bucket_patients)

    buckets = [bucket_patients for bucket_patients in buckets.values() if bucket_patients]
    ordered_patients = [p for bucket in buckets for p in bucket]

    if not ordered_patients:
        ordered_patients = patients.copy()
        rs.shuffle(ordered_patients)

    n_patients = len(ordered_patients)
    split_sizes = {
        "train": int(n_patients * train_ratio),
        "val": int(n_patients * val_ratio),
    }
    split_sizes["test"] = max(n_patients - split_sizes["train"] - split_sizes["val"], 0)

    idx = 0
    for split_name, n in split_sizes.items():
        for p in ordered_patients[idx : idx + n]:
            split_map[p] = split_name
        idx += n

    for p in ordered_patients[idx:]:
        split_map[p] = "test"

    df["split"] = df[patient_col].map(split_map)
    assert no_patient_leakage(df, patient_col=patient_col), "Patient-level split failed."

    return {
        "train": int((df["split"] == "train").sum()),
        "val": int((df["split"] == "val").sum()),
        "test": int((df["split"] == "test").sum()),
    }


def no_patient_leakage(
    df: pd.DataFrame, *, split_col: str = "split", patient_col: str = "patient_id"
) -> bool:
    if split_col not in df.columns:
        return False
    df = df.copy()
    split_values = [s for s in df[split_col].dropna().unique().tolist() if s]
    for i, s1 in enumerate(split_values):
        p1 = set(df[df[split_col] == s1][patient_col].dropna().tolist())
        for s2 in split_values[i + 1 :]:
            p2 = set(df[df[split_col] == s2][patient_col].dropna().tolist())
            if p1.intersection(p2):
                return False
    return True


def build_manifest_splits(df: pd.DataFrame, dataset_cfg: Dict) -> pd.DataFrame:
    split_cfg = dataset_cfg.get("split_strategy", {}) or {}
    split_type = str(split_cfg.get("type", "patient")).lower()
    if split_type == "existing":
        if "split" not in df.columns:
            raise ValueError("Split column required but missing in dataset manifest.")
        if not no_patient_leakage(df, patient_col=dataset_cfg.get("patient_id_column", "patient_id")):
            raise ValueError("Patient-level leakage detected in existing split column.")
        return df

    train_ratio = float(split_cfg.get("train_ratio", 0.7))
    val_ratio = float(split_cfg.get("val_ratio", 0.1))
    test_ratio = float(split_cfg.get("test_ratio", 0.2))
    seed = int(split_cfg.get("seed", 42))

    required_label = "target"
    tmp = df[[dataset_cfg.get("patient_id_column", "patient_id"), required_label]].copy()
    tmp = tmp.dropna(subset=[required_label, dataset_cfg.get("patient_id_column", "patient_id")])
    if tmp.empty:
        raise ValueError("No rows with valid labels for patient split.")
    build_patient_splits(
        df,
        patient_col=dataset_cfg.get("patient_id_column", "patient_id"),
        label_col=required_label,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    return df


class LungNoduleDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        data_root: str,
        input_size: Tuple[int, int, int] = (64, 64, 64),
        normalize: bool = True,
        augment: bool = False,
        random_flip: bool = True,
        intensity_shift: bool = True,
        intensity_scale: bool = True,
        clip_min: Optional[float] = None,
        clip_max: Optional[float] = None,
        task: str = "classification",
        path_column: str = "image_path",
        sample_id_column: str = "sample_id",
        patient_id_column: str = "patient_id",
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.data_root = data_root or ""
        self.input_size = tuple(input_size)
        self.normalize = normalize
        self.augment = augment
        self.random_flip = random_flip
        self.intensity_shift = intensity_shift
        self.intensity_scale = intensity_scale
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.task = task
        self.path_column = path_column
        self.sample_id_column = sample_id_column
        self.patient_id_column = patient_id_column

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int):
        row = self.manifest.iloc[idx]
        path = row[self.path_column]
        if not isinstance(path, str):
            raise RuntimeError(f"Invalid path type for sample index {idx}: {path}")
        if not os.path.isabs(path) and self.data_root:
            path = os.path.join(self.data_root, path)
        try:
            arr = load_array(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load volume at {path}: {exc}") from exc

        arr = ensure_4d(arr).astype(np.float32)
        arr = self._resize(arr)
        arr = self._normalize(arr)
        if self.augment:
            arr = self._augment(arr)

        image_tensor = torch.from_numpy(arr).float()
        label = float(row["target"])
        label_tensor = torch.tensor(label, dtype=torch.float32)

        weight = float(row.get("sample_weight", 1.0))
        weight_tensor = torch.tensor(weight, dtype=torch.float32)

        sample = {
            "image": image_tensor,
            "target": label_tensor,
            "weight": weight_tensor,
            "sample_id": str(row.get(self.sample_id_column, idx)),
            "patient_id": str(row.get(self.patient_id_column, "unknown")),
            "split": str(row.get("split", "unknown")),
            "source_file": os.path.basename(path),
        }

        if self.task == "multitask" and "target_soft" in row.index:
            sample["target_soft"] = torch.tensor(float(row["target_soft"]), dtype=torch.float32)

        return sample

    def _resize(self, arr: np.ndarray) -> np.ndarray:
        c, d, h, w = arr.shape
        td, th, tw = self.input_size
        if (d, h, w) == (td, th, tw):
            return arr
        tensor = torch.from_numpy(arr).unsqueeze(0)
        out = torch.nn.functional.interpolate(
            tensor,
            size=(td, th, tw),
            mode="trilinear",
            align_corners=False,
        )
        return out.squeeze(0).numpy()

    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        if self.clip_min is not None and self.clip_max is not None:
            arr = np.clip(arr, self.clip_min, self.clip_max)
            scale = float(self.clip_max - self.clip_min)
            if abs(scale) < 1e-12:
                return np.zeros_like(arr, dtype=np.float32)
            return ((arr - self.clip_min) / scale).astype(np.float32)
        if not self.normalize:
            return arr.astype(np.float32)
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        if abs(vmax - vmin) < 1e-12:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - vmin) / (vmax - vmin)).astype(np.float32)

    def _augment(self, arr: np.ndarray) -> np.ndarray:
        if self.random_flip:
            for axis in [1, 2, 3]:
                if np.random.random() > 0.5:
                    arr = np.flip(arr, axis=axis).copy()
        if self.intensity_shift:
            arr = arr + np.random.uniform(-0.1, 0.1)
        if self.intensity_scale:
            arr = arr * np.random.uniform(0.9, 1.1)
        return np.clip(arr, 0.0, 1.0).astype(np.float32)



def _resolve_candidate_path(raw_path: str, data_root: str) -> str:
    if raw_path is None or (isinstance(raw_path, float) and str(raw_path) == "nan"):
        return ""
    raw_path = str(raw_path)
    if os.path.isabs(raw_path):
        return raw_path
    if data_root:
        return os.path.join(data_root, raw_path)
    return raw_path


def _repair_manifest_paths(
    df: pd.DataFrame,
    manifest_cfg: Dict,
    path_col: str,
    id_col: str,
    data_root: str,
) -> pd.DataFrame:
    if path_col not in df.columns or not len(df):
        return df

    resolved = df[path_col].fillna("").astype(str).map(lambda p: _resolve_candidate_path(p, data_root))
    existing_mask = resolved.map(lambda p: bool(p) and os.path.isfile(p))

    lookup_manifest = manifest_cfg.get("path_lookup_manifest", "")
    if not all(existing_mask) and lookup_manifest:
        lookup_path = lookup_manifest
        if not os.path.isabs(lookup_path):
            lookup_path = str(Path(manifest_cfg.get("path_lookup_root", Path(__file__).resolve().parents[1])) / lookup_path)
        if os.path.isfile(lookup_path):
            lookup_df = pd.read_csv(lookup_path)
            key_col = str(manifest_cfg.get("path_lookup_key", id_col))
            val_col = str(manifest_cfg.get("path_lookup_value", path_col))
            if key_col in lookup_df.columns and val_col in lookup_df.columns:
                key = lookup_df[key_col].astype(str)
                val = lookup_df[val_col].astype(str)
                lookup_map = dict(zip(key, val))
                candidate = df[id_col].astype(str).map(lookup_map).fillna("")
                candidate = candidate.map(lambda p: _resolve_candidate_path(p, data_root))
                fallback_mask = ~existing_mask
                resolved.loc[fallback_mask] = candidate.loc[fallback_mask]
                existing_mask = resolved.map(lambda p: bool(p) and os.path.isfile(p))

    df = df.copy()
    df[path_col] = resolved

    if not all(existing_mask):
        drop_missing = bool(manifest_cfg.get("drop_missing_paths", True))
        if drop_missing:
            df = df[existing_mask].copy()
    return df


def build_dataloaders(
    manifest_path: str,
    dataset_cfg: Dict,
    seed: int = 42,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, pd.DataFrame]:
    import torch
    from torch.utils.data import DataLoader

    manifest_cfg = dict(dataset_cfg)
    df = pd.read_csv(manifest_path)

    status_col = manifest_cfg.get("status_column", "")
    if status_col and status_col in df.columns:
        status_val = manifest_cfg.get("status_value", "success")
        df = df[df[status_col] == status_val].copy()

    query = str(manifest_cfg.get("filter_query", "")).strip()
    if query:
        try:
            df = df.query(query).copy()
        except Exception as exc:
            raise ValueError(f"Failed to apply filter_query '{query}': {exc}") from exc

    label_mode = str(manifest_cfg.get("label_mode", "column"))
    label_column = str(manifest_cfg.get("label_column", "label"))
    label_threshold = float(manifest_cfg.get("label_threshold", 3.0))
    task = str(manifest_cfg.get("task", "classification"))
    patient_col = manifest_cfg.get("patient_id_column", "patient_id")
    sample_id_col = manifest_cfg.get("sample_id_column", "sample_id")
    path_col = manifest_cfg.get("path_column", "image_path")
    data_root = manifest_cfg.get("data_root", "")
    input_size = tuple(manifest_cfg.get("input_size", (64, 64, 64)))

    if path_col not in df.columns:
        raise ValueError(f"Path column missing from manifest: {path_col}")
    df = _repair_manifest_paths(df, manifest_cfg, path_col, manifest_cfg.get("id_lookup_column", sample_id_col), data_root)

    task_targets = []
    for idx, row in df.iterrows():
        label_value = _resolve_numeric_label(
            row=row,
            label_mode=label_mode,
            label_column=label_column,
            threshold=label_threshold,
        )
        if label_value is None or pd.isna(label_value):
            continue

        if task == "regression" and not np.isfinite(label_value):
            continue
        if task == "multitask":
            soft_col = manifest_cfg.get("target_soft_column", "soft_label")
            soft_value = _safe_float(row.get(soft_col, np.nan))
            if soft_value is None or not np.isfinite(soft_value):
                continue
            df.loc[idx, "target_soft"] = soft_value

        task_targets.append(label_value)
        df.loc[idx, "target"] = label_value

    if not task_targets:
        raise ValueError("No valid samples found after target resolution.")

    target_non_empty = df["target"].notna()
    df = df[target_non_empty].copy()

    if task == "multitask":
        if "target_soft" not in df.columns:
            raise ValueError("multitask requires target_soft in manifest/dataset config")
        df = df[df["target_soft"].notna()].copy()

    weight_col = manifest_cfg.get("weight_column", "")
    if weight_col and weight_col in df.columns:
        df["sample_weight"] = pd.to_numeric(df[weight_col], errors="coerce").fillna(1.0)
    else:
        df["sample_weight"] = 1.0

    clean_filter = manifest_cfg.get("require_clean", None)
    if clean_filter is True and "is_clean_for_main" in df.columns:
        df = df[df["is_clean_for_main"].astype(bool)].copy()

    split_df = build_manifest_splits(df, manifest_cfg)
    if "split" not in split_df.columns:
        raise ValueError("Split column missing after split assignment.")

    if len(split_df["split"].dropna().unique()) < 3:
        raise ValueError("Split columns must contain train/val/test.")

    if not no_patient_leakage(split_df, patient_col=patient_col):
        raise ValueError("Patient-level leakage detected across splits.")

    split_df["source_file_hash"] = split_df[path_col].apply(
        lambda p: hashlib.md5(str(p).encode("utf-8")).hexdigest()
    )

    train_df = split_df[split_df["split"] == "train"].copy()
    val_df = split_df[split_df["split"] == "val"].copy()
    test_df = split_df[split_df["split"] == "test"].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more splits are empty; check split assignment.")

    aug_cfg = manifest_cfg.get("augmentation", {}) or {}
    if isinstance(aug_cfg, dict):
        train_aug = bool(aug_cfg.get("enabled", False))
        random_flip = bool(aug_cfg.get("random_flip", True))
        intensity_shift = bool(aug_cfg.get("intensity_shift", True))
        intensity_scale = bool(aug_cfg.get("intensity_scale", True))
    else:
        train_aug = bool(aug_cfg)
        random_flip = True
        intensity_shift = True
        intensity_scale = True

    if sample_id_col not in split_df.columns:
        split_df[sample_id_col] = split_df.index.astype(str)

    dataset_kwargs = dict(
        input_size=input_size,
        data_root=data_root,
        normalize=True,
        random_flip=random_flip,
        intensity_shift=intensity_shift,
        intensity_scale=intensity_scale,
        clip_min=manifest_cfg.get("clip_min", None),
        clip_max=manifest_cfg.get("clip_max", None),
        task=task,
        path_column=path_col,
        sample_id_column=sample_id_col,
        patient_id_column=patient_col,
    )

    train_ds = LungNoduleDataset(
        train_df,
        augment=train_aug,
        **dataset_kwargs,
    )
    val_ds = LungNoduleDataset(val_df, augment=False, **dataset_kwargs)
    test_ds = LungNoduleDataset(test_df, augment=False, **dataset_kwargs)

    batch_size = int(manifest_cfg.get("batch_size", 8))
    num_workers = int(manifest_cfg.get("num_workers", 4))
    pin_memory = bool(manifest_cfg.get("pin_memory", True))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, split_df.reset_index(drop=True)
