"""Core training and evaluation engine for experiment framework."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from src.eval import calibration_curve, classification_metrics, find_youden_threshold, regression_metrics


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.0, higher_is_better: bool = True):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.higher_is_better = higher_is_better
        self.best_value: Optional[float] = None
        self.counter = 0

    def step(self, value: float) -> bool:
        if self.best_value is None or np.isnan(self.best_value):
            self.best_value = value
            self.counter = 0
            return False

        if self.higher_is_better:
            improved = (value - self.best_value) > self.min_delta
        else:
            improved = (self.best_value - value) > self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


def _build_optimizer(parameters, optimizer_cfg: Dict[str, Any]):
    if not isinstance(optimizer_cfg, dict):
        optimizer_cfg = {}

    name = str(optimizer_cfg.get("name", "adamw")).lower()
    lr = float(optimizer_cfg.get("lr", 1e-4))
    weight_decay = float(optimizer_cfg.get("weight_decay", 1e-5))

    if name == "adam":
        return optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=0.9)
    return optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def _build_scheduler(optimizer, scheduler_cfg):
    if not isinstance(scheduler_cfg, dict):
        if scheduler_cfg in (None, "", "none"):
            return None
        scheduler_cfg = {"name": str(scheduler_cfg)}

    name = str(scheduler_cfg.get("name", "")).lower()
    if name in ("", "none", "null"):
        return None

    if name == "cosine":
        t_max = int(scheduler_cfg.get("T_max", scheduler_cfg.get("epochs", 100)))
        eta_min = float(scheduler_cfg.get("eta_min", 1e-7))
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)

    if name == "step":
        step_size = int(scheduler_cfg.get("step_size", 30))
        gamma = float(scheduler_cfg.get("gamma", 0.1))
        return optim.lr_scheduler.StepLR(optimizer, step_size=max(1, step_size), gamma=gamma)

    if name == "plateau":
        mode = str(scheduler_cfg.get("mode", "max")).lower()
        patience = int(scheduler_cfg.get("patience", 5))
        factor = float(scheduler_cfg.get("factor", 0.5))
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            patience=patience,
            factor=factor,
            min_lr=float(scheduler_cfg.get("min_lr", 1e-8)),
        )

    return None


def _select_outputs(outputs, task: str):
    if isinstance(outputs, dict):
        if task in {"classification", "uncertainty", "multitask"}:
            if "cls" not in outputs:
                raise ValueError("Classification output missing 'cls'.")
            return outputs["cls"]
        if task == "regression":
            if "reg" not in outputs:
                raise ValueError("Regression output missing 'reg'.")
            return outputs["reg"]
    return outputs


def _build_classification_loss(logits, y_true, weights, loss_cfg: Dict[str, Any]):
    base = nn.functional.binary_cross_entropy_with_logits(logits, y_true, reduction="none")
    pos_weight = loss_cfg.get("positive_class_weight")
    if pos_weight is not None:
        pos_weight = float(pos_weight)
        base = base * torch.where(y_true > 0.5, pos_weight, 1.0)
    return (base * weights).mean()


def _build_regression_loss(pred, y_true, weights, loss_cfg: Dict[str, Any]):
    reg_type = str(loss_cfg.get("name", "mse")).lower()
    if reg_type == "huber":
        loss = nn.functional.smooth_l1_loss(pred, y_true, reduction="none")
    elif reg_type == "mae":
        loss = nn.functional.l1_loss(pred, y_true, reduction="none")
    else:
        loss = nn.functional.mse_loss(pred, y_true, reduction="none")

    loss = loss * weights
    reduction = str(loss_cfg.get("reduction", "mean")).lower()
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def _build_multitask_loss(cls_pred, reg_pred, y_cls, y_reg, weights, loss_cfg: Dict[str, Any]):
    cls_loss = _build_classification_loss(cls_pred, y_cls, weights, loss_cfg)
    reg_loss = _build_regression_loss(reg_pred, y_reg, weights, loss_cfg)
    reg_weight = float(loss_cfg.get("regression_weight", 1.0))
    return cls_loss + reg_weight * reg_loss, {
        "classification_loss": float(cls_loss.detach().item()),
        "regression_loss": float(reg_loss.detach().item()),
        "regression_weight": reg_weight,
    }


def _epoch_train(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    loss_cfg: Dict[str, Any],
    optimizer: optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    grad_clip: float = 0.0,
) -> float:
    model.train()
    scaler = GradScaler("cuda", enabled=use_amp)
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True).float()
        w = batch["weight"].to(device, non_blocking=True).float()

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=use_amp):
            raw = model(x)
            if task == "multitask":
                y_soft = batch["target_soft"].to(device, non_blocking=True).float()
                cls_pred = _select_outputs(raw, task)
                reg_pred = raw["reg"]
                loss, _ = _build_multitask_loss(cls_pred, reg_pred, y, y_soft, w, loss_cfg)
            else:
                pred = _select_outputs(raw, task)
                if task == "regression":
                    loss = _build_regression_loss(pred, y, w, loss_cfg)
                else:
                    loss = _build_classification_loss(pred, y, w, loss_cfg)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _epoch_eval(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    loss_cfg: Dict[str, Any],
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, List[str], List[str], np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    all_prob: List[np.ndarray] = []
    all_target: List[np.ndarray] = []
    all_target_soft: List[float] = []
    all_prob_soft: List[float] = []
    all_sample_ids: List[str] = []
    all_patient_ids: List[str] = []
    losses: List[float] = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["target"].to(device, non_blocking=True).float()
        w = batch["weight"].to(device, non_blocking=True).float()

        raw = model(x)
        if task == "multitask":
            y_soft = batch["target_soft"].to(device, non_blocking=True).float()
            cls_pred = _select_outputs(raw, task)
            reg_pred = raw["reg"]
            probs = torch.sigmoid(cls_pred).detach().cpu().numpy()
            probs_soft = torch.clamp(reg_pred, 0.0, 1.0).detach().cpu().numpy()
            all_target_soft.extend(y_soft.detach().cpu().numpy().astype(float).tolist())
            all_prob_soft.extend(probs_soft.astype(float).tolist())
            loss, _ = _build_multitask_loss(cls_pred, reg_pred, y, y_soft, w, loss_cfg)
        else:
            pred = _select_outputs(raw, task)
            if task == "regression":
                probs = torch.clamp(pred, 0.0, 1.0).detach().cpu().numpy()
                loss = _build_regression_loss(pred, y, w, loss_cfg)
            else:
                probs = torch.sigmoid(pred).detach().cpu().numpy()
                loss = _build_classification_loss(pred, y, w, loss_cfg)
            all_target_soft.append(np.array([]))

        all_prob.append(probs.astype(np.float32))
        all_target.append(y.detach().cpu().numpy().astype(float))
        all_sample_ids.extend([str(x) for x in batch["sample_id"]])
        all_patient_ids.extend([str(x) for x in batch["patient_id"]])
        losses.append(float(loss.item()))

    y_true = np.concatenate(all_target).astype(float).reshape(-1)
    y_prob = np.concatenate(all_prob).astype(float).reshape(-1)
    y_true_for_metrics = (y_true >= 0.5).astype(float)
    loss = float(np.mean(losses)) if losses else float("nan")

    if task == "regression":
        metrics = regression_metrics(y_true, y_prob)
        binary_metrics = classification_metrics(y_true_for_metrics, y_prob, threshold=threshold)
        metrics.update(
            {
                "threshold": float(threshold),
                "n_samples": int(len(y_true)),
                "binary": {
                    "auroc": binary_metrics["auroc"],
                    "accuracy": binary_metrics["accuracy"],
                    "sensitivity": binary_metrics["sensitivity"],
                    "specificity": binary_metrics["specificity"],
                    "f1": binary_metrics["f1"],
                    "confusion_matrix": binary_metrics["confusion_matrix"],
                },
                "calibration_curve": calibration_curve(
                    y_true_for_metrics.astype(int), y_prob, num_bins=10
                ),
            }
        )
        return loss, metrics, y_true, y_prob, all_sample_ids, all_patient_ids, y_true_for_metrics.astype(int), None, None

    if task == "multitask":
        y_soft = np.asarray(all_target_soft, dtype=float).reshape(-1)
        y_soft_prob = np.asarray(all_prob_soft, dtype=float).reshape(-1)
        cls_binary = classification_metrics(y_true_for_metrics, y_prob, threshold=threshold)
        reg_metrics = regression_metrics(y_soft, y_soft_prob)
        metrics = {
            "threshold": float(threshold),
            "n_samples": int(len(y_true)),
            "n_positive": int(y_true_for_metrics.sum()),
            "n_negative": int((y_true_for_metrics == 0).sum()),
            "calibration_curve": calibration_curve(y_true_for_metrics.astype(int), y_prob, num_bins=10),
        }
        metrics.update(cls_binary)
        metrics.update(reg_metrics)
        return loss, metrics, y_true, y_prob, all_sample_ids, all_patient_ids, y_true_for_metrics.astype(int), y_soft, y_soft_prob

    metrics = classification_metrics(y_true_for_metrics, y_prob, threshold=threshold)
    metrics["calibration_curve"] = calibration_curve(y_true_for_metrics.astype(int), y_prob, num_bins=10)
    return loss, metrics, y_true, y_prob, all_sample_ids, all_patient_ids, y_true_for_metrics.astype(int), None, None


def _metric_for_monitor(metrics: Dict[str, Any], metric_name: str) -> float:
    value = metrics.get(metric_name, np.nan)
    if metric_name == "loss":
        return float(value)
    return float(value)


def _is_higher_better(metric_name: str) -> bool:
    return metric_name not in {"loss", "rmse", "mse", "mae"}


def train(
    model: nn.Module,
    task: str,
    loaders: Dict[str, DataLoader],
    cfg: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
    tb_writer=None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]

    torch.manual_seed(int(cfg.get("seed", 42)))
    epochs = int(cfg.get("epochs", 80))
    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    grad_clip = float(cfg.get("gradient_clip_norm", 0.0))

    loss_cfg = cfg.get("loss", {})
    if not isinstance(loss_cfg, dict):
        loss_cfg = {}

    threshold_cfg = cfg.get("threshold", {}) or {}
    threshold = float(threshold_cfg.get("initial", 0.5))
    threshold_strategy = str(threshold_cfg.get("strategy", "fixed")).lower()

    optimizer = _build_optimizer(model.parameters(), cfg.get("optimizer", {}))
    scheduler = _build_scheduler(optimizer, cfg.get("scheduler", ""))

    monitor = str(cfg.get("checkpoint_metric", "auroc")).lower()
    stop_patience = int(cfg.get("early_stopping_patience", 15))
    stopper = EarlyStopping(patience=stop_patience, min_delta=float(cfg.get("early_stopping_min_delta", 0.0)), higher_is_better=_is_higher_better(monitor))

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best = {
        "epoch": 0,
        "value": -np.inf if _is_higher_better(monitor) else np.inf,
        "threshold": threshold,
        "val_metrics": {},
    }
    history: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_loss = _epoch_train(model, train_loader, task, loss_cfg, optimizer, device, use_amp=use_amp, grad_clip=grad_clip)

        val_loss, val_metrics, val_true_int, val_prob, val_sample_ids, val_patient_ids, _, _, _ = _epoch_eval(
            model, val_loader, task, loss_cfg, device, threshold=threshold
        )

        if task in {"classification", "uncertainty", "multitask"} and threshold_strategy in {"val_youden", "youden", "youden_val"}:
            try:
                y_true = val_loader.dataset.manifest["target"].to_numpy().astype(float)
                thr, _ = find_youden_threshold(y_true, val_prob)
                if np.isfinite(thr):
                    threshold = float(thr)
            except Exception:
                pass
            val_loss, val_metrics, val_true_int, val_prob, val_sample_ids, val_patient_ids, _, _, _ = _epoch_eval(
                model, val_loader, task, loss_cfg, device, threshold=threshold
            )

        test_loss, test_metrics, test_true_int, test_prob, test_sample_ids, test_patient_ids, _, _, _ = _epoch_eval(
            model, test_loader, task, loss_cfg, device, threshold=threshold
        )

        val_metric_value = _metric_for_monitor(val_metrics, monitor)
        if np.isnan(val_metric_value):
            val_metric_value = -np.inf if _is_higher_better(monitor) else np.inf

        entry = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "test_loss": float(test_loss),
            "threshold": float(threshold),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "val_metric_name": monitor,
            "val_metric_value": float(val_metric_value),
        }

        if task in {"classification", "uncertainty", "multitask"}:
            entry.update(
                {
                    "val_auroc": float(val_metrics.get("auroc", np.nan)),
                    "val_accuracy": float(val_metrics.get("accuracy", np.nan)),
                    "val_sensitivity": float(val_metrics.get("sensitivity", np.nan)),
                    "val_specificity": float(val_metrics.get("specificity", np.nan)),
                    "val_f1": float(val_metrics.get("f1", np.nan)),
                    "val_brier": float(
                        np.mean((val_true_int.astype(float) - val_prob.astype(float)) ** 2)
                        if len(val_true_int) > 0 else np.nan
                    ),
                }
            )
        else:
            entry.update(
                {
                    "val_rmse": float(val_metrics.get("rmse", np.nan)),
                    "val_mse": float(val_metrics.get("mse", np.nan)),
                    "val_mae": float(val_metrics.get("mae", np.nan)),
                    "val_r2": float(val_metrics.get("r2", np.nan)),
                }
            )

        if monitor == "auroc":
            better = val_metric_value > best["value"]
        elif monitor in {"rmse", "mse", "mae", "loss"}:
            if not np.isfinite(best["value"]):
                better = True
            else:
                better = val_metric_value < best["value"]
        else:
            better = val_metric_value > best["value"]

        if better:
            best.update(
                {
                    "value": val_metric_value,
                    "epoch": epoch,
                    "threshold": float(threshold),
                    "val_metrics": dict(val_metrics),
                }
            )
            ckpt = {
                "epoch": epoch,
                "task": task,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "best_threshold": float(threshold),
                "monitor": monitor,
                "metric_value": float(val_metric_value),
            }
            torch.save(ckpt, ckpt_dir / "best.pt")

        if tb_writer is not None:
            tb_writer.add_scalar("train/loss", train_loss, epoch)
            tb_writer.add_scalar("val/loss", val_loss, epoch)
            tb_writer.add_scalar("test/loss", test_loss, epoch)
            tb_writer.add_scalar("train/lr", float(optimizer.param_groups[0]["lr"]), epoch)
            if task in {"classification", "uncertainty", "multitask"}:
                tb_writer.add_scalar("val/auroc", entry["val_auroc"], epoch)
                tb_writer.add_scalar("val/f1", entry["val_f1"], epoch)
            else:
                tb_writer.add_scalar("val/rmse", entry["val_rmse"], epoch)

        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metric_value)
            else:
                scheduler.step()

        history.append(entry)

        if stopper.step(val_metric_value):
            break

    last_state = {
        "epoch": int(history[-1]["epoch"]) if history else 0,
        "task": task,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "threshold": float(threshold),
        "monitor": monitor,
        "metric_value": float(_metric_for_monitor(test_metrics, monitor)),
    }
    torch.save(last_state, ckpt_dir / "last.pt")

    if not (out_dir / "model.pt").exists():
        torch.save(model.state_dict(), out_dir / "model.pt")

    final_val_loss, final_val_metrics, _, _, _, _, _, _, _ = _epoch_eval(
        model, val_loader, task, loss_cfg, device, threshold=float(best["threshold"])
    )
    final_test_loss, final_test_metrics, _, _, _, _, _, _, _ = _epoch_eval(
        model, test_loader, task, loss_cfg, device, threshold=float(best["threshold"])
    )

    return {
        "history": history,
        "best_epoch": int(best["epoch"]),
        "best_value": float(best["value"]),
        "best_threshold": float(best["threshold"]),
        "best_val_metrics": best["val_metrics"],
        "final_val_metrics": final_val_metrics,
        "final_test_metrics": final_test_metrics,
        "final_val_loss": float(final_val_loss),
        "final_test_loss": float(final_test_loss),
    }
