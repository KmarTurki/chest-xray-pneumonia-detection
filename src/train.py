"""Shared training loop, inference helper, and experiment-logging runner."""

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluate import compute_metrics, count_parameters
from src.utils import log_experiment


def _build_criterion(
    logits_sample_dim: int,
    class_weights: torch.Tensor | None,
    device: torch.device,
) -> nn.Module:
    """Create weighted CrossEntropyLoss (2 logits) or BCEWithLogitsLoss (1 logit)."""
    if logits_sample_dim == 1:
        pos_weight = None
        if class_weights is not None and len(class_weights) == 2:
            pos_weight = torch.tensor(
                [class_weights[1] / class_weights[0]],
                dtype=torch.float32,
                device=device,
            )
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    weight = class_weights.to(device) if class_weights is not None else None
    return nn.CrossEntropyLoss(weight=weight)


def _build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    """Instantiate optimizer from config for trainable model parameters."""
    opt_name = str(config.get("optimizer", "adam")).lower()
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 0.0))
    params = [p for p in model.parameters() if p.requires_grad]

    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if opt_name == "sgd":
        momentum = float(config.get("momentum", 0.0))
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    raise ValueError(f"Unsupported optimizer '{opt_name}'. Expected 'adam', 'adamw', or 'sgd'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    epochs: int,
) -> tuple[Any, str | None]:
    """Instantiate optional LR scheduler from config."""
    sched_name = config.get("scheduler")
    if not sched_name or str(sched_name).lower() == "none":
        return None, None

    name = str(sched_name).lower()
    if name in {"plateau", "reduce_on_plateau", "reducelronplateau"}:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(config.get("scheduler_factor", 0.5)),
            patience=int(config.get("scheduler_patience", 2)),
        )
        return sched, "plateau"
    if name == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        return sched, "epoch"
    if name == "step":
        sched = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(config.get("step_size", 5)),
            gamma=float(config.get("gamma", 0.5)),
        )
        return sched, "epoch"

    raise ValueError(f"Unsupported scheduler '{sched_name}'.")


def _logits_to_probs_and_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute loss and positive-class probabilities from model logits."""
    if logits.ndim == 1 or logits.shape[1] == 1:
        logits_flat = logits.view(-1)
        loss = criterion(logits_flat, targets.float())
        probs = torch.sigmoid(logits_flat)
    else:
        loss = criterion(logits, targets.long())
        probs = torch.softmax(logits, dim=1)[:, 1]
    return loss, probs


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return ground-truth labels and positive probabilities.

    Args:
        model: PyTorch model.
        loader: DataLoader yielding ``(images, labels)`` batches.
        device: Compute device.

    Returns:
        Tuple of 1D NumPy arrays ``(y_true, y_prob)``.
    """
    model.eval()
    model.to(device)
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        if logits.ndim == 1 or logits.shape[1] == 1:
            probs = torch.sigmoid(logits.view(-1))
        else:
            probs = torch.softmax(logits, dim=1)[:, 1]

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_targets), np.concatenate(all_probs)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    class_weights: torch.Tensor | None,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch model with early stopping and best-weights restoration.

    Args:
        model: PyTorch model to train.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        config: Dictionary with training hyperparameters (``epochs``, ``lr``,
            ``optimizer``, ``patience``, optional ``scheduler``).
        class_weights: Optional 1D tensor of class weights.
        device: Compute device.

    Returns:
        Tuple of ``(best_model, history)`` where ``history`` contains per-epoch
        ``train_loss``, ``val_loss``, ``val_acc``, ``val_recall``, ``val_f1``,
        ``val_auc``, plus ``best_epoch``, ``best_val_loss``, and ``train_time_s``.
    """
    model.to(device)
    epochs = int(config.get("epochs", 15))
    early_stopping = bool(config.get("early_stopping", True))
    patience = config.get("patience", 5)
    patience = int(patience) if (early_stopping and patience is not None) else None

    optimizer = _build_optimizer(model, config)
    scheduler, sched_mode = _build_scheduler(optimizer, config, epochs)

    criterion: nn.Module | None = None
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_recall": [],
        "val_f1": [],
        "val_auc": [],
        "best_epoch": 0,
        "best_val_loss": best_val_loss,
        "train_time_s": 0.0,
    }

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_train_loss = 0.0
        n_train = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            if criterion is None:
                out_dim = 1 if (logits.ndim == 1 or logits.shape[1] == 1) else logits.shape[1]
                criterion = _build_criterion(out_dim, class_weights, device)

            loss, _ = _logits_to_probs_and_loss(logits, targets, criterion)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_train_loss += loss.item() * batch_size
            n_train += batch_size

        train_loss = running_train_loss / max(1, n_train)

        # Validation pass
        model.eval()
        running_val_loss = 0.0
        n_val = 0
        val_targets: list[np.ndarray] = []
        val_probs: list[np.ndarray] = []

        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = targets.to(device)
                logits = model(images)
                if criterion is None:
                    out_dim = 1 if (logits.ndim == 1 or logits.shape[1] == 1) else logits.shape[1]
                    criterion = _build_criterion(out_dim, class_weights, device)

                loss, probs = _logits_to_probs_and_loss(logits, targets, criterion)
                batch_size = images.size(0)
                running_val_loss += loss.item() * batch_size
                n_val += batch_size
                val_targets.append(targets.cpu().numpy())
                val_probs.append(probs.cpu().numpy())

        val_loss = running_val_loss / max(1, n_val)
        y_true = np.concatenate(val_targets)
        y_prob = np.concatenate(val_probs)
        val_metrics = compute_metrics(y_true, y_prob)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["roc_auc"])

        if scheduler is not None:
            if sched_mode == "plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if patience is not None and epochs_no_improve >= patience:
                break

    history["train_time_s"] = round(time.perf_counter() - start_time, 2)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = float(best_val_loss)

    if early_stopping:
        model.load_state_dict(best_state)
    return model, history


def run_and_log(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    class_weights: torch.Tensor | None,
    device: torch.device,
    experiment_meta: dict[str, Any] | None = None,
    csv_path: str | Path = "results/experiments.csv",
) -> tuple[nn.Module, dict[str, Any], dict[str, float], str]:
    """Train a model, evaluate on the validation set, and log the run to CSV.

    Args:
        model: PyTorch model to train.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        config: Training and data configuration dictionary.
        class_weights: Optional class weights tensor.
        device: Compute device.
        experiment_meta: Optional metadata fields matching ``results/experiments.csv``
            (e.g. ``approach``, ``model``, ``description``, ``changed_param``, ``notes``).
        csv_path: Path to the experiments CSV file.

    Returns:
        Tuple of ``(model, history, val_metrics, run_id)``.
    """
    model, history = train_model(model, train_loader, val_loader, config, class_weights, device)
    y_true, y_prob = predict(model, val_loader, device)
    val_metrics = compute_metrics(y_true, y_prob)
    params_total, params_trainable = count_parameters(model)

    meta = dict(experiment_meta or {})
    row = {
        **meta,
        "optimizer": meta.get("optimizer", config.get("optimizer", "adam")),
        "lr": meta.get("lr", config.get("lr", 1e-3)),
        "momentum": meta.get("momentum", config.get("momentum", 0.0)),
        "batch_size": meta.get("batch_size", config.get("batch_size", 32)),
        "epochs": len(history["train_loss"]),
        "early_stopping": meta.get("early_stopping", config.get("early_stopping", True)),
        "params_total": params_total,
        "params_trainable": params_trainable,
        "train_time_s": history["train_time_s"],
        "val_loss": round(history["best_val_loss"], 4),
        "val_acc": round(val_metrics["accuracy"], 4),
        "val_recall": round(val_metrics["recall"], 4),
        "val_f1": round(val_metrics["f1"], 4),
        "val_auc": round(val_metrics["roc_auc"], 4),
    }
    run_id = log_experiment(row, path=csv_path)
    return model, history, val_metrics, run_id
