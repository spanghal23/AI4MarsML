from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms.v2 as transforms

from src.scripts.data_preprocess import get_parquet_files, mean, std


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    resolved = Path(path).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def save_json(payload: dict[str, Any], target_file: str | Path) -> None:
    """Write a JSON payload with stable formatting."""
    target_path = Path(target_file).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def seed_everything(seed: int) -> None:
    """Seed the common RNGs used in this project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str = "auto") -> str:
    """Pick the best available torch device unless one is requested."""
    requested = requested.lower()
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        if requested == "mps":
            has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            if not has_mps:
                raise ValueError("MPS was requested but is not available.")
        if requested not in {"cpu", "cuda", "mps"}:
            raise ValueError(f"Unsupported device '{requested}'.")
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_parquet_paths(
    data_root: str | Path, parquet_files: list[str] | None = None
) -> list[str]:
    """Collect parquet paths under a dataset root."""
    root = Path(data_root).expanduser().resolve()
    parquet_paths = get_parquet_files(str(root), parquet_files)
    if not parquet_paths:
        raise FileNotFoundError(
            f"No parquet files were found under '{root}'. "
            "Point --data-root at the downloaded BASEPROD directory."
        )
    return parquet_paths


def build_extract_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic transform used for feature extraction."""
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
