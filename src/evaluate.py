"""Evaluation metrics, diagnostic plots, parameter counting, and Grad-CAM placeholder."""

from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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


def bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for ``metric_fn``.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted positive-class probabilities.
        metric_fn: Callable accepting ``(y_true, y_prob)`` and returning a float.
        n: Number of bootstrap resamples.
        seed: Random seed for reproducibility.

    Returns:
        Tuple ``(low, high)`` representing the 2.5th and 97.5th percentiles.
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    n_samples = len(y_true_arr)
    if n_samples == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    scores: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, size=n_samples)
        val = float(metric_fn(y_true_arr[idx], y_prob_arr[idx]))
        if not np.isnan(val):
            scores.append(val)

    if not scores:
        return float("nan"), float("nan")
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def select_threshold(
    y_val_true: Sequence[int] | np.ndarray,
    y_val_prob: Sequence[float] | np.ndarray,
    method: str = "f1",
) -> float:
    """Select the optimal probability threshold using validation data only.

    Args:
        y_val_true: Validation ground-truth binary labels.
        y_val_prob: Validation predicted positive-class probabilities.
        method: Selection criterion, either ``"f1"`` (maximizes F1 score) or
            ``"youden"`` (maximizes Youden's J = sensitivity + specificity - 1).

    Returns:
        Optimal classification threshold in ``(0, 1)``.
    """
    y_true_arr = np.asarray(y_val_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_val_prob, dtype=float).ravel()
    mode = method.lower()

    if mode == "f1":
        candidates = np.linspace(0.05, 0.95, 181)
        best_thr = 0.5
        best_score = -1.0
        for thr in candidates:
            score = float(f1_score(y_true_arr, (y_prob_arr >= thr).astype(int), zero_division=0))
            if score > best_score:
                best_score = score
                best_thr = float(thr)
        return best_thr

    if mode == "youden":
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        best_thr = float(thresholds[best_idx])
        return float(np.clip(best_thr, 0.0, 1.0))

    raise ValueError(f"Unsupported threshold selection method '{method}'. Expected 'f1' or 'youden'.")


def _metrics_with_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compute point estimates and 95% bootstrap CIs for all standard metrics."""
    point = compute_metrics(y_true, y_prob, threshold=threshold)
    metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        key: (lambda yt, yp, k=key: compute_metrics(yt, yp, threshold=threshold)[k])
        for key in point
    }
    return {
        "n": int(len(y_true)),
        "metrics": {
            key: {
                "value": point[key],
                "ci_95": bootstrap_ci(y_true, y_prob, fn, n=n_bootstrap, seed=seed),
            }
            for key, fn in metric_fns.items()
        },
    }


@torch.no_grad()
def evaluate_test(
    model: nn.Module,
    test_data: DataLoader | pd.DataFrame,
    device: torch.device,
    threshold: float = 0.5,
    test_df: pd.DataFrame | None = None,
    transform: Any = None,
    batch_size: int = 32,
    num_workers: int = 0,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a trained model on the test set with 95% bootstrap CIs.

    Reports metrics for both (a) the full test set and (b) the non-overlapping
    subset where ``patient_in_trainval == False``.

    Args:
        model: Trained PyTorch model.
        test_data: Either a test ``DataLoader`` or a test ``DataFrame``.
        device: Compute device.
        threshold: Decision threshold selected on validation data.
        test_df: Optional test DataFrame (used to read ``patient_in_trainval`` if
            ``test_data`` is a DataLoader whose dataset does not expose ``.df``).
        transform: Transform applied when ``test_data`` is a DataFrame.
        batch_size: Batch size used when ``test_data`` is a DataFrame.
        num_workers: DataLoader workers when ``test_data`` is a DataFrame.
        n_bootstrap: Number of bootstrap resamples for 95% CIs.
        seed: Random seed for bootstrap resampling.

    Returns:
        Dictionary with keys ``"threshold"``, ``"full"``, and ``"no_overlap"``.
    """
    if isinstance(test_data, pd.DataFrame):
        from src.data import ChestXrayDataset, get_transforms

        df = test_data.reset_index(drop=True)
        tf = transform if transform is not None else get_transforms(train=False)
        ds = ChestXrayDataset(df, transform=tf)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    else:
        loader = test_data
        df = test_df if test_df is not None else getattr(loader.dataset, "df", None)

    model.eval()
    model.to(device)
    targets_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        if logits.ndim == 1 or logits.shape[1] == 1:
            probs = torch.sigmoid(logits.view(-1))
        else:
            probs = torch.softmax(logits, dim=1)[:, 1]
        targets_list.append(targets.cpu().numpy())
        probs_list.append(probs.cpu().numpy())

    y_true = np.concatenate(targets_list)
    y_prob = np.concatenate(probs_list)

    results: dict[str, Any] = {
        "threshold": float(threshold),
        "full": _metrics_with_ci(y_true, y_prob, threshold, n_bootstrap, seed),
    }

    if df is not None and "patient_in_trainval" in df.columns:
        no_overlap_mask = ~df["patient_in_trainval"].to_numpy(dtype=bool)
        if no_overlap_mask.any():
            results["no_overlap"] = _metrics_with_ci(
                y_true[no_overlap_mask],
                y_prob[no_overlap_mask],
                threshold,
                n_bootstrap,
                seed,
            )
        else:
            results["no_overlap"] = {"n": 0, "metrics": {}}
    else:
        results["no_overlap"] = None

    return results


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
