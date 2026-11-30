"""Data loading, patient-aware stratified splitting, transforms, and DataLoader construction."""

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _extract_patient_id(filename: str) -> str:
    """Parse patient identifier from chest X-ray filename when possible."""
    person_match = re.match(r"^(person\d+)_", filename, re.IGNORECASE)
    if person_match:
        return person_match.group(1)

    im_match = re.match(r"^(?:NORMAL2-)?(IM-\d+)", filename, re.IGNORECASE)
    if im_match:
        return im_match.group(1)

    return filename


def build_dataframe(
    data_dir: str | Path,
    class_names: list[str] | tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
) -> pd.DataFrame:
    """Scan train/, val/, and test/ folders and build a metadata DataFrame.

    Args:
        data_dir: Root directory containing train/, val/, and test/ subdirectories.
        class_names: Ordered list of class folder names.

    Returns:
        DataFrame with columns [path, label, original_split, patient_id].
    """
    root = Path(data_dir)
    records: list[dict[str, str]] = []

    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            continue

        for label_name in class_names:
            class_dir = split_dir / label_name
            if not class_dir.exists():
                continue

            for file_path in sorted(class_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    records.append(
                        {
                            "path": str(file_path),
                            "label": label_name,
                            "original_split": split,
                            "patient_id": _extract_patient_id(file_path.name),
                        }
                    )

    return pd.DataFrame(records, columns=["path", "label", "original_split", "patient_id"])


def make_splits(
    df: pd.DataFrame,
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merge original train+val and create a patient-grouped stratified split.

    The original test split is kept untouched as the final test set.

    Args:
        df: Metadata DataFrame returned by :func:`build_dataframe`.
        val_split: Target fraction of train+val samples for validation.
        seed: Random seed for reproducible splitting.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    test_df = df[df["original_split"] == "test"].reset_index(drop=True)
    pool_df = df[df["original_split"].isin(["train", "val"])].reset_index(drop=True)

    if pool_df.empty:
        return pool_df.copy(), pool_df.copy(), test_df

    y = pool_df["label"].values
    groups = pool_df["patient_id"].values
    n_splits = max(2, round(1.0 / val_split))
    n_unique_groups = pool_df["patient_id"].nunique()

    use_stratified = n_unique_groups >= n_splits
    if use_stratified:
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            train_idx, val_idx = next(sgkf.split(pool_df, y, groups))
            if len(np.unique(y[val_idx])) < len(np.unique(y)):
                use_stratified = False
        except ValueError:
            use_stratified = False

    if not use_stratified:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_split, random_state=seed)
        train_idx, val_idx = next(gss.split(pool_df, y, groups))

    train_df = pool_df.iloc[train_idx].reset_index(drop=True)
    val_df = pool_df.iloc[val_idx].reset_index(drop=True)
    return train_df, val_df, test_df


class ChestXrayDataset(Dataset):
    """PyTorch Dataset that loads chest X-ray images as 3-channel grayscale."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
        class_names: list[str] | tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        row = self.df.iloc[idx]
        gray = Image.open(row["path"]).convert("L")
        image = gray.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        raw_label = row["label"]
        label = self.class_to_idx[raw_label] if isinstance(raw_label, str) else int(raw_label)
        return image, label


def get_transforms(
    train: bool = False,
    image_size: int = 224,
    normalization: str = "imagenet",
    augmentation: str | None = None,
) -> transforms.Compose:
    """Build torchvision transform pipeline for training or evaluation.

    Args:
        train: Used when ``augmentation`` is None (``True`` -> ``"light"``, ``False`` -> ``"none"``).
        image_size: Target square image dimension.
        normalization: One of ``"imagenet"``, ``"xrv"``, or ``"none"``.
        augmentation: Augmentation preset: ``"none"``, ``"light"``, or ``"strong"``.

    Returns:
        Composed torchvision transform pipeline.
    """
    aug_mode = ("light" if train else "none") if augmentation is None else str(augmentation).lower()
    ops: list[Any] = [transforms.Resize((image_size, image_size))]

    if aug_mode == "none":
        pass
    elif aug_mode == "light":
        ops.extend(
            [
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    elif aug_mode == "strong":
        ops.extend(
            [
                transforms.RandomRotation(degrees=15),
                transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ]
        )
    else:
        raise ValueError(
            f"Unsupported augmentation '{aug_mode}'. Expected 'none', 'light', or 'strong'."
        )

    ops.append(transforms.ToTensor())

    if normalization == "imagenet":
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalization == "xrv":
        # Maps [0, 1] -> [-1024, 1024] as expected by TorchXRayVision models
        ops.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5 / 1024.0] * 3))
    elif normalization == "none":
        pass
    else:
        raise ValueError(
            f"Unsupported normalization '{normalization}'. Expected 'imagenet', 'xrv', or 'none'."
        )

    return transforms.Compose(ops)


def get_class_weights(
    train_df: pd.DataFrame,
    class_names: list[str] | tuple[str, ...] = ("NORMAL", "PNEUMONIA"),
) -> torch.Tensor:
    """Compute balanced class weights from the training DataFrame.

    Args:
        train_df: Training DataFrame containing a ``label`` column.
        class_names: Ordered class names corresponding to output indices.

    Returns:
        Float tensor of class weights aligned with ``class_names``.
    """
    y = train_df["label"].values
    classes = np.array(class_names) if isinstance(y[0], str) else np.arange(len(class_names))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    config: dict[str, Any],
    normalization: str | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Build train, validation, and test DataLoaders along with class weights.

    Args:
        config: Configuration dictionary (typically loaded from ``configs/base.yaml``).
        normalization: Optional override for normalization mode (``"imagenet"``, ``"xrv"``, ``"none"``).

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader, class_weights)``.
    """
    class_names = config.get("class_names", ["NORMAL", "PNEUMONIA"])
    image_size = int(config.get("image_size", 224))
    val_split = float(config.get("val_split", 0.2))
    batch_size = int(config.get("batch_size", 32))
    num_workers = int(config.get("num_workers", 2))
    seed = int(config.get("seed", 42))
    norm = normalization or config.get("normalization", "imagenet")

    df = build_dataframe(config["data_dir"], class_names=class_names)
    train_df, val_df, test_df = make_splits(df, val_split=val_split, seed=seed)

    train_tf = get_transforms(train=True, image_size=image_size, normalization=norm)
    eval_tf = get_transforms(train=False, image_size=image_size, normalization=norm)

    train_ds = ChestXrayDataset(train_df, transform=train_tf, class_names=class_names)
    val_ds = ChestXrayDataset(val_df, transform=eval_tf, class_names=class_names)
    test_ds = ChestXrayDataset(test_df, transform=eval_tf, class_names=class_names)

    class_weights = get_class_weights(train_df, class_names=class_names)

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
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

    return train_loader, val_loader, test_loader, class_weights


def _md5_file(path: str | Path, chunk_size: int = 8192) -> str:
    """Compute the MD5 hex digest of a file."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Identify groups of byte-identical files using MD5 hashes.

    Args:
        df: Metadata DataFrame containing ``path``, ``label``, and ``original_split``.

    Returns:
        DataFrame of duplicate groups with columns
        ``[md5, count, paths, splits, labels, crosses_splits, crosses_train_test]``.
    """
    hashes = [_md5_file(p) for p in df["path"]]
    hashed_df = df.copy()
    hashed_df["md5"] = hashes

    split_col = "original_split" if "original_split" in hashed_df.columns else "split"
    groups: list[dict[str, Any]] = []

    for md5_hash, grp in hashed_df.groupby("md5"):
        if len(grp) < 2:
            continue
        unique_splits = sorted(grp[split_col].unique().tolist())
        unique_labels = sorted(grp["label"].unique().tolist())
        crosses_splits = len(unique_splits) > 1
        crosses_train_test = ("test" in unique_splits) and bool(
            {"train", "val"} & set(unique_splits)
        )
        groups.append(
            {
                "md5": md5_hash,
                "count": len(grp),
                "paths": grp["path"].tolist(),
                "splits": unique_splits,
                "labels": unique_labels,
                "crosses_splits": crosses_splits,
                "crosses_train_test": crosses_train_test,
            }
        )

    columns = ["md5", "count", "paths", "splits", "labels", "crosses_splits", "crosses_train_test"]
    if not groups:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(groups, columns=columns).sort_values("count", ascending=False).reset_index(drop=True)


def flag_test_overlap(train_val_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Flag test images whose ``patient_id`` also appears in ``train_val_df``.

    Args:
        train_val_df: Combined train and validation DataFrame.
        test_df: Test DataFrame.

    Returns:
        Copy of ``test_df`` with a boolean ``patient_in_trainval`` column added.
    """
    trainval_patients = set(train_val_df["patient_id"])
    flagged = test_df.copy()
    flagged["patient_in_trainval"] = flagged["patient_id"].isin(trainval_patients)
    return flagged
