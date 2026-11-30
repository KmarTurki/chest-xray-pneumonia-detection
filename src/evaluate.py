"""Evaluation metrics, diagnostic plots, parameter counting, and Grad-CAM placeholder."""

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification metrics from ground-truth labels and positive probabilities.

    Args:
        y_true: Ground-truth binary labels (0 or 1).
        y_prob: Predicted probabilities for the positive class (1).
        threshold: Decision threshold applied to ``y_prob``.

    Returns:
        Dictionary with keys: ``accuracy``, ``precision``, ``recall``,
        ``specificity``, ``f1``, and ``roc_auc``.
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else float("nan")
    )

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": roc_auc,
    }


def _resolve_save_path(
    filename: str,
    save_dir: str | Path = "results/figures",
    save_path: str | Path | None = None,
) -> Path:
    """Resolve and create parent directory for a figure output path."""
    target = Path(save_path) if save_path is not None else Path(save_dir) / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def plot_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] = ("NORMAL", "PNEUMONIA"),
    title: str = "Confusion Matrix",
    filename: str = "confusion_matrix.png",
    save_dir: str | Path = "results/figures",
    save_path: str | Path | None = None,
) -> Path:
    """Plot a confusion matrix heatmap and save it to disk.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        class_names: Display names for each class index.
        title: Plot title.
        filename: Output filename inside ``save_dir`` when ``save_path`` is omitted.
        save_dir: Directory where figures are saved.
        save_path: Optional explicit file path overriding ``save_dir/filename``.

    Returns:
        Path to the saved figure.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    out_path = _resolve_save_path(filename, save_dir=save_dir, save_path=save_path)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curve(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    title: str = "ROC Curve",
    filename: str = "roc_curve.png",
    save_dir: str | Path = "results/figures",
    save_path: str | Path | None = None,
) -> Path:
    """Plot the Receiver Operating Characteristic curve and save it to disk.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted probabilities for the positive class.
        title: Plot title.
        filename: Output filename inside ``save_dir`` when ``save_path`` is omitted.
        save_dir: Directory where figures are saved.
        save_path: Optional explicit file path overriding ``save_dir/filename``.

    Returns:
        Path to the saved figure.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    out_path = _resolve_save_path(filename, save_dir=save_dir, save_path=save_path)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_training_curves(
    history: dict[str, Sequence[float]],
    title: str = "Training Curves",
    filename: str = "training_curves.png",
    save_dir: str | Path = "results/figures",
    save_path: str | Path | None = None,
) -> Path:
    """Plot training and validation loss/accuracy curves and save to disk.

    Args:
        history: Dictionary containing lists such as ``train_loss``, ``val_loss``,
            and optionally ``train_acc`` and ``val_acc``.
        title: Overall figure title.
        filename: Output filename inside ``save_dir`` when ``save_path`` is omitted.
        save_dir: Directory where figures are saved.
        save_path: Optional explicit file path overriding ``save_dir/filename``.

    Returns:
        Path to the saved figure.
    """
    out_path = _resolve_save_path(filename, save_dir=save_dir, save_path=save_path)
    has_acc = "train_acc" in history or "val_acc" in history
    ncols = 2 if has_acc else 1

    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.5))
    axes_list = [axes] if ncols == 1 else list(axes)

    # Loss subplot
    loss_ax = axes_list[0]
    if "train_loss" in history:
        epochs = range(1, len(history["train_loss"]) + 1)
        loss_ax.plot(epochs, history["train_loss"], label="Train Loss")
    if "val_loss" in history:
        epochs = range(1, len(history["val_loss"]) + 1)
        loss_ax.plot(epochs, history["val_loss"], label="Val Loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")
    loss_ax.set_title("Loss")
    loss_ax.legend()

    # Accuracy subplot
    if has_acc:
        acc_ax = axes_list[1]
        if "train_acc" in history:
            epochs = range(1, len(history["train_acc"]) + 1)
            acc_ax.plot(epochs, history["train_acc"], label="Train Acc")
        if "val_acc" in history:
            epochs = range(1, len(history["val_acc"]) + 1)
            acc_ax.plot(epochs, history["val_acc"], label="Val Acc")
        acc_ax.set_xlabel("Epoch")
        acc_ax.set_ylabel("Accuracy")
        acc_ax.set_title("Accuracy")
        acc_ax.legend()

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count total and trainable parameters in a PyTorch model.

    Args:
        model: PyTorch ``nn.Module`` instance.

    Returns:
        Tuple of ``(total_params, trainable_params)``.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    image_tensor: Any,
    target_class: int | None = None,
) -> Any:
    """Generate a Grad-CAM activation heatmap for visual interpretability.

    Args:
        model: Trained PyTorch model.
        target_layer: Convolutional layer to extract gradients from.
        image_tensor: Preprocessed input tensor of shape ``(1, C, H, W)``.
        target_class: Target class index to explain (defaults to predicted class).

    Returns:
        Grad-CAM heatmap overlay array.
    """
    # TODO: Implement Grad-CAM using pytorch-grad-cam once models are trained
    pass
