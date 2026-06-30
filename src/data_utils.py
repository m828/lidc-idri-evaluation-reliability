"""Data utility functions for loading arrays and manifests."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def load_array(path: str) -> np.ndarray:
    """Load a .npy, .npz, .pt, or .pkl file and return as numpy array.

    Args:
        path: Path to the array file.

    Returns:
        Numpy array with the loaded data.

    Raises:
        ValueError: If file extension is not supported.
        FileNotFoundError: If file does not exist.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Array file not found: {path}")

    ext = Path(path).suffix.lower()

    if ext == ".npy":
        return np.load(path)
    elif ext == ".npz":
        data = np.load(path)
        # If multiple arrays in npz, return the first one
        keys = list(data.keys())
        if len(keys) == 0:
            raise ValueError(f"Empty .npz file: {path}")
        return data[keys[0]]
    elif ext == ".pt":
        import torch

        tensor = torch.load(path, map_location="cpu")
        if isinstance(tensor, torch.Tensor):
            return tensor.numpy()
        elif isinstance(tensor, np.ndarray):
            return tensor
        else:
            raise ValueError(f"Unsupported .pt content type: {type(tensor)}")
    elif ext == ".pkl":
        import pickle

        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, np.ndarray):
            return data
        elif isinstance(data, torch.Tensor):
            return data.numpy()
        else:
            raise ValueError(f"Unsupported .pkl content type: {type(data)}")
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def ensure_4d(arr: np.ndarray) -> np.ndarray:
    """Ensure array has shape [C, D, H, W].

    If input is [D, H, W], adds a channel dimension.
    If input is [D, H, W, C], transposes to [C, D, H, W].

    Args:
        arr: Input array.

    Returns:
        Array with shape [C, D, H, W].
    """
    if arr.ndim == 3:
        # [D, H, W] -> [1, D, H, W]
        return arr[np.newaxis, ...]
    elif arr.ndim == 4:
        # Assume [D, H, W, C] -> [C, D, H, W] if last dim is small
        if arr.shape[-1] <= 4 and arr.shape[0] > 4:
            return np.transpose(arr, (3, 0, 1, 2))
        # Already [C, D, H, W]
        return arr
    elif arr.ndim == 2:
        # [H, W] -> [1, 1, H, W]
        return arr[np.newaxis, np.newaxis, ...]
    else:
        raise ValueError(f"Unsupported array dimensionality: {arr.ndim}D, shape={arr.shape}")


def load_manifest(path: str) -> pd.DataFrame:
    """Load a CSV manifest file.

    Args:
        path: Path to CSV file.

    Returns:
        DataFrame with manifest data.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Manifest file not found: {path}")
    return pd.read_csv(path)


def find_patient_id_from_filename(filename: str) -> Optional[str]:
    """Extract patient ID from LIDC-IDRI style filenames.

    Examples:
        benign_LIDC-IDRI-0275_ct0.npy -> LIDC-IDRI-0275
        LIDC-IDRI-0004__3000534...cluster_0000.npy -> LIDC-IDRI-0004

    Args:
        filename: Name of the file (not full path).

    Returns:
        Patient ID string or None if not found.
    """
    import re

    match = re.search(r"(LIDC-IDRI-\d+)", filename)
    if match:
        return match.group(1)

    # For LUNA16 style: vol_XXX.npy - no patient ID available
    return None


def scan_directory_for_arrays(
    directory: str, extensions: Tuple[str, ...] = (".npy", ".npz", ".pt", ".pkl")
) -> List[str]:
    """Recursively find all array files in a directory.

    Args:
        directory: Root directory to scan.
        extensions: Tuple of file extensions to look for.

    Returns:
        Sorted list of file paths.
    """
    if not os.path.isdir(directory):
        return []

    files = []
    for root, _, filenames in os.walk(directory):
        for fname in filenames:
            if Path(fname).suffix.lower() in extensions:
                files.append(os.path.join(root, fname))
    return sorted(files)


def get_array_stats(path: str) -> Dict[str, Any]:
    """Load an array file and return basic statistics.

    Args:
        path: Path to array file.

    Returns:
        Dictionary with shape, dtype, min, max, mean, has_nan.
    """
    try:
        arr = load_array(path)
        return {
            "path": path,
            "shape": arr.shape,
            "dtype": str(arr.dtype),
            "min": float(np.nanmin(arr)),
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
            "has_nan": bool(np.isnan(arr).any()),
            "ndim": arr.ndim,
        }
    except Exception as e:
        return {"path": path, "error": str(e)}
