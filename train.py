#!/usr/bin/env python3
"""Unified experiment entrypoint for Experiment Framework v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional runtime dependency
    SummaryWriter = None

from src.dataset import build_dataloaders
from src.eval.metrics import calibration_curve, classification_metrics, find_youden_threshold
from src.models import build_model
from src.train import train as run_training
from src.train.engine import _epoch_eval
from src.utils.config import load_yaml, merge_configs, to_jsonable
from src.utils.logging import setup_logger
from src.seed import fix_seed


def _json_dump(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


def _resolve_file(root: Path, rel: str) -> str:
    if rel.startswith("/"):
        return rel
    return str((root / rel).resolve())


def _build_output_dir(base: Path, mode: str, experiment_name: str = "") -> Path:
    base.mkdir(parents=True, exist_ok=True)
    if experiment_name:
        return base / experiment_name

    existing = sorted([p for p in base.iterdir() if p.is_dir() and p.name.startswith("run_")])
    indices = [
        int(p.name.split("_")[-1])
        for p in existing
        if p.name.count("_") == 1 and p.name.split("_")[-1].isdigit()
    ]
    next_idx = max(indices) + 1 if indices else 1
    return base / f"run_{next_idx:04d}"


def _make_run_signature(dataset_cfg: Dict[str, Any], model_cfg: Dict[str, Any], train_cfg: Dict[str, Any], loss_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "dataset": {
            "task": dataset_cfg.get("task"),
            "manifest_path": dataset_cfg.get("manifest_path"),
            "label_mode": dataset_cfg.get("label_mode"),
            "label_column": dataset_cfg.get("label_column"),
            "filter_query": dataset_cfg.get("filter_query"),
            "batch_size": dataset_cfg.get("batch_size"),
            "num_workers": dataset_cfg.get("num_workers"),
            "split_strategy": dataset_cfg.get("split_strategy"),
        },
        "model": {
            "name": model_cfg.get("name"),
            "in_channels": model_cfg.get("in_channels", 1),
            "dropout": model_cfg.get("dropout", 0.3),
        },
        "training": {
            "seed": train_cfg.get("seed", 42),
            "epochs": train_cfg.get("epochs", 80),
            "optimizer": train_cfg.get("optimizer"),
            "scheduler": train_cfg.get("scheduler"),
            "batch_size": train_cfg.get("batch_size", 8),
            "use_amp": bool(train_cfg.get("use_amp", True)),
            "early_stopping_patience": train_cfg.get("early_stopping_patience", 15),
            "checkpoint_metric": train_cfg.get("checkpoint_metric", "auroc"),
        },
        "loss": loss_cfg,
    }


def _to_binary(y: np.ndarray) -> np.ndarray:
    return (np.asarray(y, dtype=float) >= 0.5).astype(int)


def _sigmoid_if_needed(y_prob: np.ndarray) -> np.ndarray:
    arr = np.asarray(y_prob, dtype=float)
    if arr.size == 0:
        return arr
    if np.isnan(arr).all():
        return arr
    if np.nanmin(arr) < 0.0 or np.nanmax(arr) > 1.0:
        arr = 1.0 / (1.0 + np.exp(-arr))
    return np.clip(arr, 0.0, 1.0)


def _auroc_safe(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(y_true) == 0:
        return float("nan")
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    # Precision-recall curve/AUC is equivalent to average precision in sklearn's definition.
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, y_prob))


def _build_roc_rows(y_true: np.ndarray, y_prob: np.ndarray, split_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    y_true = _to_binary(y_true)
    y_prob = _sigmoid_if_needed(y_prob)
    if len(y_true) == 0:
        return rows
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    # Keep split-scoped rows with one row per point.
    for f_i, t_i, th in zip(fpr, tpr, thresholds):
        rows.append({"split": split_name, "fpr": float(f_i), "tpr": float(t_i), "threshold": float(th)})
    return rows


def _build_pr_rows(y_true: np.ndarray, y_prob: np.ndarray, split_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    y_true = _to_binary(y_true)
    y_prob = _sigmoid_if_needed(y_prob)
    if len(y_true) == 0:
        return rows
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    for i in range(len(precision)):
        th = thresholds[i] if i < len(thresholds) else 0.0
        rows.append({"split": split_name, "precision": float(precision[i]), "recall": float(recall[i]), "threshold": float(th)})
    return rows


def _build_calibration_rows(
    y_true: np.ndarray, y_prob: np.ndarray, split_name: str, n_bins: int = 10
) -> List[Dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if len(y_true) != len(y_prob):
        min_len = min(len(y_true), len(y_prob))
        y_true = y_true[:min_len]
        y_prob = y_prob[:min_len]

    y_true = _to_binary(y_true)
    y_prob = np.clip(_sigmoid_if_needed(y_prob), 0.0, 1.0)
    n_bins = int(n_bins)
    if n_bins <= 0:
        n_bins = 10

    rows: List[Dict[str, Any]] = []
    bins = np.linspace(0.0, 1.0, n_bins + 1, dtype=float)
    for i in range(len(bins) - 1):
        low = float(bins[i])
        high = float(bins[i + 1])
        if i == len(bins) - 2:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)

        idx = np.where(mask)[0]
        n = int(idx.size)
        if n == 0:
            rows.append(
                {
                    "split": split_name,
                    "bin_index": int(i),
                    "bin_low": low,
                    "bin_high": high,
                    "n": 0,
                    "mean_pred": float("nan"),
                    "frac_pos": float("nan"),
                }
            )
            continue

        probs_in_bin = y_prob[idx]
        truth_in_bin = y_true[idx]
        rows.append(
            {
                "split": split_name,
                "bin_index": int(i),
                "bin_low": low,
                "bin_high": high,
                "n": int(n),
                "mean_pred": float(probs_in_bin.mean()),
                "frac_pos": float(truth_in_bin.mean()),
            }
        )
    return rows
def _confusion_rows(mode: str, task: str, split_name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    cm = classification_metrics(_to_binary(y_true), _sigmoid_if_needed(y_prob), threshold=threshold)
    return {
        "mode": mode,
        "task": task,
        "split": split_name,
        "tn": int(cm.get("tn", 0)),
        "fp": int(cm.get("fp", 0)),
        "fn": int(cm.get("fn", 0)),
        "tp": int(cm.get("tp", 0)),
    }


def _save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    pd.DataFrame(rows).to_csv(path, index=False)


def _task_targets(split_df: pd.DataFrame, task: str) -> Dict[str, int]:
    """Return counts of positive/negative labels for binary classification tasks."""
    if len(split_df) == 0:
        return {"n_positive": 0, "n_negative": 0}

    if task in {"classification", "uncertainty", "multitask"}:
        y = split_df["target"].astype(float).to_numpy()
        y_bin = (y >= 0.5).astype(int)
        return {"n_positive": int(y_bin.sum()), "n_negative": int((y_bin == 0).sum())}

    if task == "regression":
        y = split_df["target"].astype(float).to_numpy()
        y_bin = (y >= 0.5).astype(int)
        return {"n_positive": int(y_bin.sum()), "n_negative": int((y_bin == 0).sum())}

    return {"n_positive": 0, "n_negative": 0}


def parse_args():
    parser = argparse.ArgumentParser(description="Run one experiment mode.")
    parser.add_argument("--mode", required=True, help="Experiment mode name")
    parser.add_argument("--output-root", default="", help="Override experiments root.")
    parser.add_argument("--experiment-name", default="", help="Optional fixed run folder name")
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable tensorboard logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    mode_cfg = load_yaml(str(repo_root / "configs" / "experiment_modes.yaml"))
    if args.mode not in mode_cfg:
        raise KeyError(f"Unsupported mode: {args.mode}")
    mode_data = mode_cfg[args.mode]

    train_cfg = load_yaml(_resolve_file(repo_root, mode_data["training"]))
    dataset_cfg = load_yaml(_resolve_file(repo_root, mode_data["dataset"]))
    model_cfg = load_yaml(_resolve_file(repo_root, mode_data["model"]))
    loss_cfg = load_yaml(_resolve_file(repo_root, mode_data["loss"]))

    merged_train = merge_configs(
        train_cfg,
        {
            "seed": int(train_cfg.get("seed", 42)),
            "batch_size": int(dataset_cfg.get("batch_size", train_cfg.get("batch_size", 8))),
            "num_workers": int(dataset_cfg.get("num_workers", train_cfg.get("num_workers", 4))),
            "loss": loss_cfg,
            "model_name": model_cfg.get("name", "resnet3d18"),
        },
    )

    output_base = Path(args.output_root) if args.output_root else Path(_resolve_file(repo_root, mode_data["output_root"]))
    output_dir = _build_output_dir(output_base, args.mode, args.experiment_name or mode_data.get("experiment_name", ""))
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(str(output_dir / "log.txt"))
    logger.info("Mode: %s", args.mode)
    logger.info("Output dir: %s", output_dir)

    seed = int(merged_train.get("seed", 42))
    fix_seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    manifest_path = _resolve_file(repo_root, dataset_cfg.get("manifest_path", ""))
    dataset_cfg_resolved = dict(dataset_cfg)
    dataset_cfg_resolved["manifest_path"] = manifest_path
    dataset_cfg_resolved["batch_size"] = int(merged_train["batch_size"])
    dataset_cfg_resolved["num_workers"] = int(merged_train["num_workers"])
    dataset_cfg_resolved.setdefault("pin_memory", True)

    logger.info("Loading dataset manifest: %s", manifest_path)
    train_loader, val_loader, test_loader, full_df = build_dataloaders(manifest_path, dataset_cfg_resolved, seed=seed)
    logger.info(
        "Samples: total=%d train=%d val=%d test=%d",
        len(full_df),
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
    )

    task = str(dataset_cfg.get("task", "classification"))
    model = build_model(
        model_cfg.get("name", "resnet3d18"),
        in_channels=int(model_cfg.get("in_channels", 1)),
        dropout=float(model_cfg.get("dropout", 0.3)),
        task=task,
    ).to(device)

    tb_writer = None
    if not args.no_tensorboard and SummaryWriter is not None:
        tb_path = output_dir / "tb"
        tb_cfg = merged_train.get("tensorboard", {}) or {}
        tb_enabled = bool(tb_cfg.get("enabled", True))
        if tb_enabled:
            tb_writer = SummaryWriter(log_dir=str(tb_path))
            logger.info("TensorBoard log: %s", tb_path)
    elif not args.no_tensorboard and SummaryWriter is None:
        logger.info("TensorBoard unavailable; running without tensorboard logging.")

    merged_train["output_dir"] = str(output_dir)
    _json_dump(
        output_dir / "config.json",
        {
            "mode": args.mode,
            "mode_signature": _make_run_signature(dataset_cfg, model_cfg, merged_train, loss_cfg),
            "train_config": merged_train,
            "dataset_config": dataset_cfg_resolved,
            "model_config": model_cfg,
            "loss_config": loss_cfg,
        },
    )

    train_result = run_training(
        model=model,
        task=task,
        loaders={"train": train_loader, "val": val_loader, "test": test_loader},
        cfg=merged_train,
        device=device,
        out_dir=output_dir,
        tb_writer=tb_writer,
    )

    ckpt_path = output_dir / "checkpoints" / "best.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Loaded best checkpoint from epoch=%s metric=%s", ckpt.get("epoch"), ckpt.get("metric_value"))
        best_threshold = float(ckpt.get("best_threshold", train_result.get("best_threshold", 0.5)))
    else:
        best_threshold = float(train_result.get("best_threshold", 0.5))
        logger.warning("Best checkpoint missing, using final model state.")

    thresholds: Dict[str, float] = {}
    split_preds: List[Dict[str, Any]] = []
    split_metrics: Dict[str, Dict[str, Any]] = {}
    curve_rows = {
        "roc": [],
        "pr": [],
        "calibration": [],
        "confusion": [],
    }

    all_split_data = {}

    for split_name, loader in (("train", train_loader), ("val", val_loader), ("test", test_loader)):
        split_loss, split_metric, y_true, y_prob, sample_ids, patient_ids, y_true_bin, y_true_soft, y_prob_soft = _epoch_eval(
            model,
            loader,
            task=task,
            loss_cfg=loss_cfg,
            device=device,
            threshold=best_threshold,
        )
        y_true = np.asarray(y_true, dtype=float).reshape(-1)
        y_prob = np.asarray(y_prob, dtype=float).reshape(-1)

        y_pred = (_sigmoid_if_needed(y_prob) >= best_threshold).astype(float)
        split_df = pd.DataFrame(
            {
                "split": split_name,
                "sample_id": sample_ids,
                "patient_id": patient_ids,
                "y_true": y_true,
                "y_prob": _sigmoid_if_needed(y_prob),
                "y_pred": y_pred,
                "threshold": float(best_threshold),
            }
        )
        if task == "multitask" and y_true_soft is not None and y_prob_soft is not None:
            split_df["soft_y_true"] = np.asarray(y_true_soft, dtype=float).reshape(-1)
            split_df["soft_y_prob"] = np.asarray(y_prob_soft, dtype=float).reshape(-1)
        split_df["y_true_binary"] = _to_binary(y_true)

        split_preds.append(split_df)
        split_metrics[split_name] = dict(split_metric)
        split_metrics[split_name]["loss"] = float(split_loss)
        all_split_data[split_name] = {
            "y_true": y_true,
            "y_prob": _sigmoid_if_needed(y_prob),
            "sample_ids": sample_ids,
            "patient_ids": patient_ids,
        }

        curve_rows["roc"].extend(_build_roc_rows(y_true, _sigmoid_if_needed(y_prob), split_name))
        curve_rows["pr"].extend(_build_pr_rows(y_true, _sigmoid_if_needed(y_prob), split_name))
        curve_rows["calibration"].extend(_build_calibration_rows(y_true, _sigmoid_if_needed(y_prob), split_name))
        curve_rows["confusion"].append(_confusion_rows(args.mode, task, split_name, y_true, _sigmoid_if_needed(y_prob), best_threshold))

    if task in {"classification", "uncertainty", "multitask"}:
        try:
            val_df = all_split_data["val"]
            youden_th, youden_j = find_youden_threshold(_to_binary(val_df["y_true"]), _sigmoid_if_needed(val_df["y_prob"]))
            thresholds["youden_threshold"] = float(youden_th)
            thresholds["youden_j"] = float(youden_j)
        except Exception:
            thresholds["youden_threshold"] = float("nan")
            thresholds["youden_j"] = float("nan")
    thresholds["best_threshold"] = float(best_threshold)

    # Additional classification summaries for validation-selected operating points.
    if task in {"classification", "uncertainty", "multitask"}:
        try:
            val_y = all_split_data["val"]["y_true"]
            val_p = all_split_data["val"]["y_prob"]
            val_df = pd.DataFrame({"y_true": val_y, "y_prob": val_p})
            val_df = val_df.sort_values("y_prob", ascending=False)
            tpr = []
            f1_best = 0.0
            f1_th = 0.5
            for th in np.unique(val_df["y_prob"].to_numpy()):
                y_pred = (val_df["y_prob"] >= th).astype(int)
                cm = classification_metrics(_to_binary(val_y), y_pred, threshold=float(th))
                if cm["f1"] > f1_best:
                    f1_best = cm["f1"]
                    f1_th = float(th)
            thresholds["max_f1_threshold"] = float(f1_th)
        except Exception:
            thresholds["max_f1_threshold"] = float("nan")

    predictions_df = pd.concat(split_preds, ignore_index=True)
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)

    task_targets = {
        "train": _task_targets(train_loader.dataset.manifest if hasattr(train_loader, "dataset") else train_loader.dataset.dataframe, task),
        "val": _task_targets(val_loader.dataset.manifest if hasattr(val_loader, "dataset") else val_loader.dataset.dataframe, task),
        "test": _task_targets(test_loader.dataset.manifest if hasattr(test_loader, "dataset") else test_loader.dataset.dataframe, task),
    }

    metrics_json = {
        "mode": args.mode,
        "task": task,
        "seed": seed,
        "best_threshold": float(best_threshold),
        "youden_threshold": thresholds.get("youden_threshold", float("nan")),
        "youden_j": thresholds.get("youden_j", float("nan")),
        "max_f1_threshold": thresholds.get("max_f1_threshold", float("nan")),
        "best_epoch": int(train_result.get("best_epoch", 0)),
        "best_metric": float(train_result.get("best_value", float("nan"))),
        "train_history": train_result.get("history", []),
        "split_counts": {
            "train": int(len(train_loader.dataset)),
            "val": int(len(val_loader.dataset)),
            "test": int(len(test_loader.dataset)),
            "total": int(len(full_df)),
            "class_counts": task_targets,
        },
        "val_metrics": split_metrics.get("val", {}),
        "test_metrics": split_metrics.get("test", {}),
        "train_metrics": split_metrics.get("train", {}),
    }
    _json_dump(output_dir / "metrics.json", metrics_json)

    # Persist expected experiment artifacts.
    _save_csv(output_dir / "roc_curve.csv", curve_rows["roc"])
    _save_csv(output_dir / "pr_curve.csv", curve_rows["pr"])
    _save_csv(output_dir / "calibration_curve.csv", curve_rows["calibration"])
    _save_csv(output_dir / "confusion_matrix.csv", curve_rows["confusion"])

    torch.save(model.state_dict(), output_dir / "model.pt")

    if tb_writer is not None:
        for k, v in metrics_json.items():
            if isinstance(v, dict) and "auroc" in v:
                tb_writer.add_text(k, json.dumps(to_jsonable(v), indent=2))
        tb_writer.close()

    logger.info("Run completed. saved files under: %s", output_dir)
    logger.info("  - config.json")
    logger.info("  - metrics.json")
    logger.info("  - predictions.csv")
    logger.info("  - model.pt")
    logger.info("  - log.txt")
    logger.info("  - roc_curve.csv")
    logger.info("  - pr_curve.csv")
    logger.info("  - calibration_curve.csv")
    logger.info("  - confusion_matrix.csv")


if __name__ == "__main__":
    main()
