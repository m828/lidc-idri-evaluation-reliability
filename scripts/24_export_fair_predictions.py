#!/usr/bin/env python3
"""Export predictions and metrics from an existing fair experiment checkpoint without training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.dataset import build_dataloaders
from src.models import build_model
from src.train.engine import _epoch_eval

from src.eval.metrics import classification_metrics, find_youden_threshold
from train import (
    _build_calibration_rows,
    _build_pr_rows,
    _build_roc_rows,
    _confusion_rows,
    _json_dump,
    _save_csv,
    _sigmoid_if_needed,
    _task_targets,
    _to_binary,
)


def _resolve_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_manifest_path(root: Path, raw_path: str) -> str:
    if not raw_path:
        return ""
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    return str((root / p).resolve())


def _resolve_state_dict(state_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(state_obj, dict):
        for key in ("model_state_dict", "state_dict"):
            value = state_obj.get(key)
            if isinstance(value, dict) and value:
                return value
        if all(isinstance(v, torch.Tensor) for v in state_obj.values()):
            return state_obj
    raise ValueError("Unsupported model.pt format: expected state_dict or dict containing model_state_dict/state_dict.")


def _build_metrics_json(
    *,
    mode: str,
    task: str,
    seed: int,
    best_threshold: float,
    split_metrics: Dict[str, Dict[str, Any]],
    split_data: Dict[str, Dict[str, Any]],
    thresholds: Dict[str, float],
    train_result: Dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    test_loader: Any,
    full_df: pd.DataFrame,
) -> Dict[str, Any]:
    class_counts = {
        "train": _task_targets(train_loader.dataset.manifest if hasattr(train_loader, "dataset") else train_loader.dataset.dataframe, task),
        "val": _task_targets(val_loader.dataset.manifest if hasattr(val_loader, "dataset") else val_loader.dataset.dataframe, task),
        "test": _task_targets(test_loader.dataset.manifest if hasattr(test_loader, "dataset") else test_loader.dataset.dataframe, task),
    }

    return {
        "mode": mode,
        "task": task,
        "seed": seed,
        "best_threshold": float(best_threshold),
        "youden_threshold": thresholds.get("youden_threshold", float("nan")),
        "youden_j": thresholds.get("youden_j", float("nan")),
        "max_f1_threshold": thresholds.get("max_f1_threshold", float("nan")),
        "best_epoch": int(train_result.get("best_epoch", 0)),
        "best_metric": float(train_result.get("best_metric", float("nan"))),
        "split_counts": {
            "train": int(len(train_loader.dataset)),
            "val": int(len(val_loader.dataset)),
            "test": int(len(test_loader.dataset)),
            "total": int(len(full_df)),
            "class_counts": class_counts,
        },
        "train_history": train_result.get("history", []),
        "train_metrics": split_metrics.get("train", {}),
        "val_metrics": split_metrics.get("val", {}),
        "test_metrics": split_metrics.get("test", {}),
        "exported_from_checkpoint": bool(split_data.get("exported_from_checkpoint", False)),
    }


def _collect_threshold_stats(
    task: str,
    val_data: Dict[str, Any],
    default_threshold: float,
    thresholds: Dict[str, float],
) -> None:
    if task not in {"classification", "uncertainty", "multitask"}:
        return
    if not val_data:
        thresholds.setdefault("youden_threshold", float("nan"))
        thresholds.setdefault("youden_j", float("nan"))
        thresholds.setdefault("max_f1_threshold", float("nan"))
        return

    val_y = np.asarray(val_data["y_true"], dtype=float)
    val_p = np.asarray(val_data["y_prob"], dtype=float)
    try:
        youden_th, youden_j = find_youden_threshold(_to_binary(val_y), _sigmoid_if_needed(val_p))
        thresholds["youden_threshold"] = float(youden_th)
        thresholds["youden_j"] = float(youden_j)
    except Exception:
        thresholds["youden_threshold"] = float("nan")
        thresholds["youden_j"] = float("nan")

    try:
        val_df = pd.DataFrame({"y_true": val_y, "y_prob": val_p}).sort_values("y_prob", ascending=False)
        best_f1 = 0.0
        best_th = default_threshold
        for th in np.unique(val_df["y_prob"].to_numpy()):
            y_pred = (_sigmoid_if_needed(val_df["y_prob"].to_numpy()) >= th).astype(int)
            cm = classification_metrics(_to_binary(val_df["y_true"].to_numpy()), y_pred, threshold=float(th))
            f1 = float(cm.get("f1", 0.0))
            if f1 > best_f1:
                best_f1 = f1
                best_th = float(th)
        thresholds["max_f1_threshold"] = float(best_th)
    except Exception:
        thresholds["max_f1_threshold"] = float("nan")

def _assert_exclusive_artifacts(output_dir: Path, overwrite: bool) -> None:
    if overwrite:
        return
    expected = {
        "predictions.csv",
        "metrics.json",
        "roc_curve.csv",
        "pr_curve.csv",
        "calibration_curve.csv",
        "confusion_matrix.csv",
    }
    existing = {p.name for p in output_dir.glob("*") if p.name in expected}
    if existing == expected:
        raise FileExistsError(
            f"Outputs already exist in {output_dir}: {', '.join(sorted(existing))}."
            " Re-run with --overwrite to force regeneration."
        )


def _export_experiment(base_dir: Path, exp_name: str, overwrite: bool) -> None:
    exp_dir = base_dir / exp_name
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment folder not found: {exp_dir}")

    config_path = exp_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json: {config_path}")

    model_path = exp_dir / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model.pt: {model_path}")

    _assert_exclusive_artifacts(exp_dir, overwrite)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    repo_root = _resolve_root()

    train_cfg = dict(config.get("train_config", {}))
    dataset_cfg = dict(config.get("dataset_config", {}))
    model_cfg = dict(config.get("model_config", {}))
    loss_cfg = dict(config.get("loss_config", {}))
    mode = str(config.get("mode", ""))
    task = str(dataset_cfg.get("task", "classification"))
    seed = int(train_cfg.get("seed", 42))

    manifest_path = _resolve_manifest_path(repo_root, str(dataset_cfg.get("manifest_path", "")))
    if not manifest_path:
        raise ValueError("dataset_config.manifest_path is empty")

    dataset_cfg["manifest_path"] = manifest_path
    dataset_cfg["batch_size"] = int(train_cfg.get("batch_size", dataset_cfg.get("batch_size", 8)))
    dataset_cfg["num_workers"] = int(train_cfg.get("num_workers", dataset_cfg.get("num_workers", 4)))
    dataset_cfg.setdefault("pin_memory", True)

    train_loader, val_loader, test_loader, full_df = build_dataloaders(manifest_path, dataset_cfg, seed=seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        model_cfg.get("name", "resnet3d18"),
        in_channels=int(model_cfg.get("in_channels", 1)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        task=task,
    ).to(device)

    ckpt = torch.load(str(model_path), map_location=device)
    model.load_state_dict(_resolve_state_dict(ckpt))
    model.eval()

    best_threshold = float(train_cfg.get("best_threshold", 0.5))
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if ckpt_path.exists():
        best_ckpt = torch.load(str(ckpt_path), map_location=device)
        if isinstance(best_ckpt, dict):
            value = best_ckpt.get("best_threshold")
            if value is not None:
                best_threshold = float(value)

    split_preds: List[pd.DataFrame] = []
    split_metrics: Dict[str, Dict[str, Any]] = {}
    split_data: Dict[str, Any] = {
        "exported_from_checkpoint": True,
    }
    curve_rows = {
        "roc": [],
        "pr": [],
        "calibration": [],
        "confusion": [],
    }

    thresholds: Dict[str, float] = {}

    for split_name, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
        split_loss, split_metric, y_true, y_prob, sample_ids, patient_ids, y_true_bin, y_true_soft, y_prob_soft = _epoch_eval(
            model=model,
            loader=loader,
            task=task,
            loss_cfg=loss_cfg,
            device=device,
            threshold=best_threshold,
        )
        y_true = np.asarray(y_true, dtype=float).reshape(-1)
        y_prob = np.clip(_sigmoid_if_needed(np.asarray(y_prob, dtype=float).reshape(-1)), 0.0, 1.0)

        split_df = pd.DataFrame(
            {
                "split": split_name,
                "sample_id": sample_ids,
                "patient_id": patient_ids,
                "y_true": y_true,
                "y_prob": y_prob,
                "y_pred": (_sigmoid_if_needed(y_prob) >= best_threshold).astype(int),
                "threshold": float(best_threshold),
                "y_true_binary": _to_binary(y_true),
            }
        )
        if task == "multitask" and y_true_soft is not None and y_prob_soft is not None:
            split_df["soft_y_true"] = np.asarray(y_true_soft, dtype=float).reshape(-1)
            split_df["soft_y_prob"] = np.asarray(y_prob_soft, dtype=float).reshape(-1)

        split_preds.append(split_df)
        split_metrics[split_name] = dict(split_metric)
        split_metrics[split_name]["loss"] = float(split_loss)
        split_data[split_name] = {
            "y_true": y_true,
            "y_prob": y_prob,
            "sample_ids": sample_ids,
            "patient_ids": patient_ids,
        }

        curve_rows["roc"].extend(_build_roc_rows(y_true, y_prob, split_name))
        curve_rows["pr"].extend(_build_pr_rows(y_true, y_prob, split_name))
        curve_rows["calibration"].extend(_build_calibration_rows(y_true, y_prob, split_name, n_bins=10))
        curve_rows["confusion"].append(_confusion_rows(mode, task, split_name, y_true, y_prob, best_threshold))

    _collect_threshold_stats(task, split_data.get("val", {}), best_threshold, thresholds)

    metrics_json = _build_metrics_json(
        mode=mode,
        task=task,
        seed=seed,
        best_threshold=best_threshold,
        split_metrics=split_metrics,
        split_data=split_data,
        thresholds=thresholds,
        train_result={"best_metric": float("nan"), "history": []},
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        full_df=full_df,
    )

    predictions_df = pd.concat(split_preds, ignore_index=True)
    predictions_df.to_csv(exp_dir / "predictions.csv", index=False)
    _json_dump(exp_dir / "metrics.json", metrics_json)
    _save_csv(exp_dir / "roc_curve.csv", curve_rows["roc"])
    _save_csv(exp_dir / "pr_curve.csv", curve_rows["pr"])
    _save_csv(exp_dir / "calibration_curve.csv", curve_rows["calibration"])
    _save_csv(exp_dir / "confusion_matrix.csv", curve_rows["confusion"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export predictions/metrics from an existing fair experiment checkpoint")
    parser.add_argument("--experiment", required=True, help="Experiment folder name under experiments_fair_v1")
    parser.add_argument(
        "--fair-root",
        default="outputs/experiments_fair_v1",
        help="Base directory containing fair experiments",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite predictions/metrics files if already exist")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = _resolve_root()
    fair_root = Path(args.fair_root)
    if not fair_root.is_absolute():
        fair_root = repo_root / args.fair_root
    _export_experiment(fair_root, args.experiment, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
