"""Utility functions: random seed management, device selection, config loading, and experiment logging."""

import csv
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducible execution.

    Args:
        seed: Random seed integer value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the available PyTorch compute device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Load experiment configuration from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config or {}


def log_experiment(row: dict[str, Any], path: str | Path = "results/experiments.csv") -> str:
    """Append an experiment run record to the CSV file, matching its existing header.

    Auto-generates `run_id` (e.g. ``run_001``) if not provided or empty in ``row``.

    Args:
        row: Dictionary mapping column headers to experiment values.
        path: File path to the experiments CSV file.

    Returns:
        The ``run_id`` assigned to the logged row.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Experiments CSV not found at {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    if not reader:
        raise ValueError(f"Experiments CSV at {csv_path} is missing a header row")

    header = reader[0]
    existing_rows = [r for r in reader[1:] if any(cell.strip() for cell in r)]

    run_id = row.get("run_id")
    if not run_id:
        run_id = f"run_{len(existing_rows) + 1:03d}"

    row_data = {**row, "run_id": run_id}
    ordered_values = [row_data.get(col, "") for col in header]

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ordered_values)

    return str(run_id)
