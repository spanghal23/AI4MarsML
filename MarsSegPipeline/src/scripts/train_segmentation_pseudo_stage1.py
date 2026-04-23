from __future__ import annotations

"""
First-pass DeepLabV3 pseudo-label training experiment.

This script combines:
- the pseudo-label/parquet image pipeline from `train_segmentation.py`
- the frozen-backbone warmup idea from `SemSeg.py`

It is meant for a cautious first experiment with pseudo labels:
- warm up the segmentation heads while the backbone is frozen
- then fine-tune the full model for the remaining epochs
- optionally ignore low-confidence pseudo-label regions
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
import torchvision.transforms.v2 as transforms
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset
from torchvision.models.segmentation import deeplabv3_resnet50

try:
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
except ImportError:
    DeepLabV3_ResNet50_Weights = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import get_parquet_files, load_image


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEFAULT_IGNORE_INDEX = 255
DEFAULT_AUX_LOSS_WEIGHT = 0.4
IMAGE_CACHE_VERSION = 1
MAP_CACHE_VERSION = 1
RESUME_CHECKPOINT_VERSION = 1
HISTORY_KEYS = ("train_loss", "val_loss", "train_miou", "val_miou")
MANIFEST_FIELDNAMES = [
    "sample_index",
    "parquet_rel_path",
    "parquet_path",
    "row_group_idx",
    "row_idx_in_row_group",
    "row_idx_in_file",
]


def safe_torch_save(state_dict: dict, dest_path: Path) -> None:
    """Write checkpoints via a local temp file first."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as tmp:
        torch.save(state_dict, tmp.name)
        shutil.copy2(tmp.name, str(dest_path))
        Path(tmp.name).unlink()


def write_image_manifest(manifest_rows: list[dict[str, object]], manifest_path: Path) -> None:
    """Save the exact image traversal order used for pseudo-label alignment."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(manifest_rows)


def fingerprint_manifest_rows(manifest_rows: list[dict[str, object]] | None) -> str | None:
    """Hash the image/sample ordering used to build a reusable image cache."""
    if manifest_rows is None:
        return None

    hasher = hashlib.sha256()
    for row in manifest_rows:
        for key in MANIFEST_FIELDNAMES:
            hasher.update(str(row[key]).encode("utf-8"))
            hasher.update(b"\0")
    return hasher.hexdigest()


def build_image_cache_metadata(
    parquet_dir: str | Path,
    image_size: int,
    n_images: int,
    image_col: str,
    manifest_rows: list[dict[str, object]] | None,
) -> dict[str, object]:
    """Describe the resized image cache so it can be safely reused."""
    return {
        "version": IMAGE_CACHE_VERSION,
        "parquet_dir": str(Path(parquet_dir).expanduser().resolve()),
        "image_size": int(image_size),
        "n_images": int(n_images),
        "image_col": image_col,
        "dtype": "uint8",
        "shape": [int(n_images), int(image_size), int(image_size), 3],
        "manifest_fingerprint": fingerprint_manifest_rows(manifest_rows),
    }


def get_image_cache_metadata_path(image_cache_path: str | Path) -> Path:
    return Path(f"{Path(image_cache_path).expanduser().resolve()}.json")


def try_load_image_cache(
    image_cache_path: str | Path,
    expected_metadata: dict[str, object],
) -> np.ndarray | None:
    """Open an existing disk cache if it matches the current run."""
    image_cache_path = Path(image_cache_path).expanduser().resolve()
    metadata_path = get_image_cache_metadata_path(image_cache_path)
    if not image_cache_path.exists() or not metadata_path.exists():
        return None

    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            cached_metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read image cache metadata from {metadata_path}: {exc}", flush=True)
        return None

    mismatch_keys = [key for key, value in expected_metadata.items() if cached_metadata.get(key) != value]
    if mismatch_keys:
        print(
            f"Existing image cache at {image_cache_path} does not match this run "
            f"({', '.join(mismatch_keys)}); rebuilding.",
            flush=True,
        )
        return None

    try:
        cache = np.load(image_cache_path, mmap_mode="r")
    except (OSError, ValueError) as exc:
        print(f"Could not open image cache {image_cache_path}: {exc}", flush=True)
        return None

    if list(cache.shape) != expected_metadata["shape"] or str(cache.dtype) != expected_metadata["dtype"]:
        print(f"Image cache contents at {image_cache_path} are invalid; rebuilding.", flush=True)
        return None

    print(f"Reusing disk image cache from {image_cache_path}", flush=True)
    return cache


def write_image_cache_metadata(image_cache_path: str | Path, metadata: dict[str, object]) -> None:
    metadata_path = get_image_cache_metadata_path(image_cache_path)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def build_map_cache_metadata(
    source_path: str | Path,
    cache_kind: str,
    image_size: int,
    n_items: int,
    source_shape: tuple[int, ...],
    dtype: np.dtype | str,
) -> dict[str, object]:
    """Describe a resized label/confidence cache so it can be safely reused."""
    source_path = Path(source_path).expanduser().resolve()
    source_stat = source_path.stat()
    dtype_name = np.dtype(dtype).name
    return {
        "version": MAP_CACHE_VERSION,
        "cache_kind": cache_kind,
        "source_path": str(source_path),
        "source_size_bytes": int(source_stat.st_size),
        "source_mtime_ns": int(source_stat.st_mtime_ns),
        "image_size": int(image_size),
        "n_items": int(n_items),
        "source_shape": [int(v) for v in source_shape],
        "dtype": dtype_name,
        "shape": [int(n_items), int(image_size), int(image_size)],
    }


def get_map_cache_metadata_path(cache_path: str | Path) -> Path:
    return Path(f"{Path(cache_path).expanduser().resolve()}.json")


def try_load_map_cache(cache_path: str | Path, expected_metadata: dict[str, object]) -> np.ndarray | None:
    cache_path = Path(cache_path).expanduser().resolve()
    metadata_path = get_map_cache_metadata_path(cache_path)
    if not cache_path.exists() or not metadata_path.exists():
        return None

    try:
        with metadata_path.open("r", encoding="utf-8") as handle:
            cached_metadata = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read map cache metadata from {metadata_path}: {exc}", flush=True)
        return None

    mismatch_keys = [key for key, value in expected_metadata.items() if cached_metadata.get(key) != value]
    if mismatch_keys:
        print(
            f"Existing {expected_metadata['cache_kind']} cache at {cache_path} does not match this run "
            f"({', '.join(mismatch_keys)}); rebuilding.",
            flush=True,
        )
        return None

    try:
        cache = np.load(cache_path, mmap_mode="r")
    except (OSError, ValueError) as exc:
        print(f"Could not open map cache {cache_path}: {exc}", flush=True)
        return None

    if list(cache.shape) != expected_metadata["shape"] or str(cache.dtype) != expected_metadata["dtype"]:
        print(f"Map cache contents at {cache_path} are invalid; rebuilding.", flush=True)
        return None

    print(f"Reusing resized {expected_metadata['cache_kind']} cache from {cache_path}", flush=True)
    return cache


def write_map_cache_metadata(cache_path: str | Path, metadata: dict[str, object]) -> None:
    metadata_path = get_map_cache_metadata_path(cache_path)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)


def _parse_manifest_int(row: dict[str, str], key: str, line_number: int) -> int:
    value = row.get(key)
    if value is None or value == "":
        raise ValueError(f"Manifest row {line_number} is missing '{key}'.")
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Manifest row {line_number} has invalid '{key}': {value!r}") from exc


def load_and_validate_manifest(
    manifest_path: str | Path,
    parquet_dir: str | Path,
    n_images: int,
) -> list[dict[str, object]]:
    """Load a saved manifest and validate its basic structure."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    parquet_root = Path(parquet_dir).expanduser().resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    rows: list[dict[str, object]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest file {manifest_path} is missing a header row.")

        missing_fields = [name for name in MANIFEST_FIELDNAMES if name not in reader.fieldnames]
        if missing_fields:
            raise ValueError(
                f"Manifest file {manifest_path} is missing required columns: {missing_fields}"
            )

        for line_number, row in enumerate(reader, start=2):
            sample_index = _parse_manifest_int(row, "sample_index", line_number)
            if sample_index != len(rows):
                raise ValueError(
                    f"Manifest row {line_number} expected sample_index {len(rows)}, got {sample_index}."
                )

            rel_path = (row.get("parquet_rel_path") or "").strip()
            abs_path = (row.get("parquet_path") or "").strip()
            candidates: list[Path] = []
            if rel_path:
                candidates.append((parquet_root / rel_path).resolve())
            if abs_path:
                candidates.append(Path(abs_path).expanduser().resolve())
            if not candidates:
                raise ValueError(
                    f"Manifest row {line_number} must include either parquet_rel_path or parquet_path."
                )

            resolved_path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
            if not resolved_path.exists():
                raise FileNotFoundError(
                    f"Manifest row {line_number} points to a missing parquet file: {resolved_path}"
                )

            rows.append(
                {
                    "sample_index": sample_index,
                    "parquet_rel_path": rel_path or str(resolved_path.relative_to(parquet_root)),
                    "parquet_path": str(resolved_path),
                    "row_group_idx": _parse_manifest_int(row, "row_group_idx", line_number),
                    "row_idx_in_row_group": _parse_manifest_int(row, "row_idx_in_row_group", line_number),
                    "row_idx_in_file": _parse_manifest_int(row, "row_idx_in_file", line_number),
                }
            )

    if len(rows) != n_images:
        raise ValueError(
            f"Manifest row count {len(rows)} does not match expected image count {n_images}."
        )

    print(f"Validated manifest {manifest_path} with {len(rows)} rows.", flush=True)
    return rows


def cache_images(
    parquet_dir: str,
    image_size: int,
    n_images: int,
    image_col: str = "color",
    manifest_rows: list[dict[str, object]] | None = None,
    manifest_path: str | Path | None = None,
    image_cache_path: str | Path | None = None,
    rebuild_image_cache: bool = False,
) -> np.ndarray:
    """Read the first N images from parquet into RAM or a reusable disk cache."""
    gb = n_images * image_size * image_size * 3 / 1e9
    parquet_root = Path(parquet_dir).expanduser().resolve()
    image_cache_path_resolved = None
    expected_cache_metadata = build_image_cache_metadata(
        parquet_root,
        image_size,
        n_images,
        image_col,
        manifest_rows,
    )
    if image_cache_path is not None:
        image_cache_path_resolved = Path(image_cache_path).expanduser().resolve()
        image_cache_path_resolved.parent.mkdir(parents=True, exist_ok=True)
        if not rebuild_image_cache:
            cache = try_load_image_cache(image_cache_path_resolved, expected_cache_metadata)
            if cache is not None:
                if manifest_rows is not None and manifest_path is not None:
                    write_image_manifest(manifest_rows, Path(manifest_path))
                    print(f"  Saved image manifest to {manifest_path}", flush=True)
                return cache

        print(
            f"Loading {n_images} images at {image_size}x{image_size} into disk cache "
            f"{image_cache_path_resolved} (~{gb:.1f} GB)",
            flush=True,
        )
        tmp_image_cache_path = Path(f"{image_cache_path_resolved}.tmp")
        if tmp_image_cache_path.exists():
            tmp_image_cache_path.unlink()
        cache = np.lib.format.open_memmap(
            tmp_image_cache_path,
            mode="w+",
            dtype=np.uint8,
            shape=(n_images, image_size, image_size, 3),
        )
    else:
        print(f"Loading {n_images} images at {image_size}x{image_size} into RAM (~{gb:.1f} GB)")
        cache = np.empty((n_images, image_size, image_size, 3), dtype=np.uint8)

    t0 = time.time()
    manifest_rows_to_save = manifest_rows
    if manifest_rows is not None:
        if len(manifest_rows) != n_images:
            raise ValueError(
                f"Manifest row count {len(manifest_rows)} does not match expected image count {n_images}."
            )

        parquet_files: dict[str, pq.ParquetFile] = {}
        current_group_key: tuple[str, int] | None = None
        current_group_values = None
        print("Loading images using manifest-aligned parquet references.", flush=True)
        for ptr, manifest_row in enumerate(manifest_rows):
            sample_index = int(manifest_row["sample_index"])
            if sample_index != ptr:
                raise ValueError(
                    f"Manifest sample order mismatch at position {ptr}: got sample_index {sample_index}."
                )

            shard_resolved = Path(str(manifest_row["parquet_path"])).expanduser().resolve()
            if not shard_resolved.exists():
                raise FileNotFoundError(f"Missing parquet file referenced by manifest: {shard_resolved}")

            pf = parquet_files.get(str(shard_resolved))
            if pf is None:
                pf = pq.ParquetFile(str(shard_resolved))
                parquet_files[str(shard_resolved)] = pf

            row_group_idx = int(manifest_row["row_group_idx"])
            if not 0 <= row_group_idx < pf.metadata.num_row_groups:
                raise ValueError(
                    f"Manifest row {ptr} has invalid row_group_idx {row_group_idx} "
                    f"for file {shard_resolved.name}."
                )

            row_idx_in_group = int(manifest_row["row_idx_in_row_group"])
            num_rows_in_group = pf.metadata.row_group(row_group_idx).num_rows
            if not 0 <= row_idx_in_group < num_rows_in_group:
                raise ValueError(
                    f"Manifest row {ptr} has invalid row_idx_in_row_group {row_idx_in_group} "
                    f"for row group {row_group_idx} in {shard_resolved.name}."
                )

            row_idx_in_file = int(manifest_row["row_idx_in_file"])
            if not 0 <= row_idx_in_file < pf.metadata.num_rows:
                raise ValueError(
                    f"Manifest row {ptr} has invalid row_idx_in_file {row_idx_in_file} "
                    f"for file {shard_resolved.name}."
                )

            group_key = (str(shard_resolved), row_group_idx)
            if group_key != current_group_key:
                table = pf.read_row_group(row_group_idx, columns=[image_col])
                current_group_values = table[image_col]
                current_group_key = group_key

            img = load_image(current_group_values[row_idx_in_group].as_py())
            img = img.resize((image_size, image_size))
            cache[ptr] = np.array(img)
            if (ptr + 1) % 5000 == 0:
                print(f"  {ptr + 1}/{n_images} images loaded ({time.time() - t0:.0f}s)", flush=True)
    else:
        parquet_files = get_parquet_files(str(parquet_root))
        manifest_rows_to_save = [] if manifest_path is not None else None
        ptr = 0
        for shard_path in parquet_files:
            if ptr >= n_images:
                break
            shard_resolved = Path(shard_path).expanduser().resolve()
            try:
                shard_rel_path = str(shard_resolved.relative_to(parquet_root))
            except ValueError:
                shard_rel_path = str(shard_resolved)

            pf = pq.ParquetFile(str(shard_resolved))
            row_idx_in_file = 0
            for rg_idx in range(pf.metadata.num_row_groups):
                if ptr >= n_images:
                    break
                table = pf.read_row_group(rg_idx, columns=[image_col])
                for row_idx_in_group, row in enumerate(table[image_col]):
                    if ptr >= n_images:
                        break
                    img = load_image(row.as_py())
                    img = img.resize((image_size, image_size))
                    cache[ptr] = np.array(img)
                    if manifest_rows_to_save is not None:
                        manifest_rows_to_save.append(
                            {
                                "sample_index": ptr,
                                "parquet_rel_path": shard_rel_path,
                                "parquet_path": str(shard_resolved),
                                "row_group_idx": rg_idx,
                                "row_idx_in_row_group": row_idx_in_group,
                                "row_idx_in_file": row_idx_in_file,
                            }
                        )
                    ptr += 1
                    row_idx_in_file += 1
                    if ptr % 5000 == 0:
                        print(f"  {ptr}/{n_images} images loaded ({time.time() - t0:.0f}s)", flush=True)

        if ptr != n_images:
            raise ValueError(
                f"Expected {n_images} images to match the pseudo labels, but only loaded {ptr} images."
            )

    if manifest_rows_to_save is not None and manifest_path is not None:
        write_image_manifest(manifest_rows_to_save, Path(manifest_path))
        print(f"  Saved image manifest to {manifest_path}", flush=True)

    if image_cache_path_resolved is not None:
        assert isinstance(cache, np.memmap)
        cache.flush()
        Path(f"{image_cache_path_resolved}.tmp").replace(image_cache_path_resolved)
        write_image_cache_metadata(image_cache_path_resolved, expected_cache_metadata)
        cache = np.load(image_cache_path_resolved, mmap_mode="r")
        print(f"  Saved disk image cache to {image_cache_path_resolved}", flush=True)

    print(f"  Loaded {n_images} images in {time.time() - t0:.0f}s", flush=True)
    return cache


def resize_nearest(arr: np.ndarray, image_size: int) -> np.ndarray:
    """Resize a label-like array without blending class IDs."""
    h, w = arr.shape[:2]
    if h == image_size and w == image_size:
        return np.array(arr, copy=True)
    if h > 0 and w > 0 and image_size % h == 0 and image_size % w == 0:
        repeat_h = image_size // h
        repeat_w = image_size // w
        return np.repeat(np.repeat(arr, repeat_h, axis=0), repeat_w, axis=1)
    pil = PILImage.fromarray(arr)
    return np.array(pil.resize((image_size, image_size), PILImage.NEAREST))


def resize_nearest_float(arr: np.ndarray, image_size: int) -> np.ndarray:
    """Resize a float confidence map while preserving hard patch boundaries."""
    h, w = arr.shape[:2]
    if h == image_size and w == image_size:
        return np.array(arr, copy=True)
    if h > 0 and w > 0 and image_size % h == 0 and image_size % w == 0:
        repeat_h = image_size // h
        repeat_w = image_size // w
        return np.repeat(np.repeat(arr, repeat_h, axis=0), repeat_w, axis=1)
    pil = PILImage.fromarray(arr.astype(np.float32), mode="F")
    return np.array(pil.resize((image_size, image_size), PILImage.NEAREST))


def cache_resized_maps(
    maps: np.ndarray,
    source_path: str | Path,
    cache_path: str | Path | None,
    image_size: int,
    cache_kind: str,
    resize_fn,
    output_dtype: np.dtype | str,
    rebuild_cache: bool = False,
) -> np.ndarray:
    """Resize label-like maps once and optionally persist them as a reusable cache."""
    n_items = int(maps.shape[0])
    output_dtype = np.dtype(output_dtype)
    if maps.shape[1] == image_size and maps.shape[2] == image_size and np.dtype(maps.dtype) == output_dtype:
        print(f"{cache_kind.capitalize()} maps already match {image_size}x{image_size}; using loaded array.", flush=True)
        return maps

    expected_metadata = build_map_cache_metadata(
        source_path=source_path,
        cache_kind=cache_kind,
        image_size=image_size,
        n_items=n_items,
        source_shape=tuple(int(v) for v in maps.shape),
        dtype=output_dtype,
    )

    if cache_path is not None:
        cache_path = Path(cache_path).expanduser().resolve()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if not rebuild_cache:
            cache = try_load_map_cache(cache_path, expected_metadata)
            if cache is not None:
                return cache

    item_bytes = int(np.dtype(output_dtype).itemsize)
    gb = n_items * image_size * image_size * item_bytes / 1e9
    t0 = time.time()
    if cache_path is not None:
        print(
            f"Building resized {cache_kind} cache at {cache_path} (~{gb:.1f} GB)",
            flush=True,
        )
        tmp_cache_path = Path(f"{cache_path}.tmp")
        if tmp_cache_path.exists():
            tmp_cache_path.unlink()
        cache = np.lib.format.open_memmap(
            tmp_cache_path,
            mode="w+",
            dtype=output_dtype,
            shape=(n_items, image_size, image_size),
        )
    else:
        print(
            f"Building resized {cache_kind} maps in RAM at {image_size}x{image_size} (~{gb:.1f} GB)",
            flush=True,
        )
        cache = np.empty((n_items, image_size, image_size), dtype=output_dtype)

    for idx in range(n_items):
        cache[idx] = resize_fn(np.asarray(maps[idx]), image_size).astype(output_dtype, copy=False)
        if (idx + 1) % 5000 == 0:
            print(f"  {idx + 1}/{n_items} {cache_kind} maps resized ({time.time() - t0:.0f}s)", flush=True)

    if cache_path is not None:
        assert isinstance(cache, np.memmap)
        cache.flush()
        Path(f"{cache_path}.tmp").replace(cache_path)
        write_map_cache_metadata(cache_path, expected_metadata)
        cache = np.load(cache_path, mmap_mode="r")
        print(f"  Saved resized {cache_kind} cache to {cache_path}", flush=True)

    print(f"  Prepared {n_items} resized {cache_kind} maps in {time.time() - t0:.0f}s", flush=True)
    return cache


def remap_labels_to_zero_based(labels: np.ndarray, num_classes: int, ignore_index: int) -> np.ndarray:
    """Auto-detect 1-based pseudo labels and remap them to 0-based labels."""
    labels_int = labels.astype(np.int16, copy=True)
    valid_values = np.unique(labels_int[labels_int != ignore_index])
    if valid_values.size == 0:
        return labels_int

    valid_set = {int(v) for v in valid_values.tolist()}
    zero_based = set(range(num_classes))
    one_based = set(range(1, num_classes + 1))

    if valid_set.issubset(zero_based):
        print("Detected zero-based pseudo labels; leaving labels unchanged.", flush=True)
        return labels_int

    if valid_set.issubset(one_based):
        labels_int[labels_int != ignore_index] -= 1
        print("Detected one-based pseudo labels; remapped labels to 0-based.", flush=True)
        return labels_int

    raise ValueError(
        "Pseudo labels do not match expected class IDs. "
        f"Found labels {sorted(valid_set)}, expected 0..{num_classes - 1} or 1..{num_classes}."
    )


class PseudoLabelSegmentationDataset(Dataset):
    """Dataset backed by cached parquet images and pseudo-label arrays."""

    def __init__(
        self,
        image_cache: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        image_size: int,
        augment: bool = False,
        confidence: np.ndarray | None = None,
        confidence_threshold: float | None = None,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
    ) -> None:
        self.image_cache = image_cache
        self.labels = labels
        self.indices = indices
        self.image_size = image_size
        self.augment = augment
        self.confidence = confidence
        self.confidence_threshold = confidence_threshold
        self.ignore_index = ignore_index
        self.normalize = transforms.Normalize(mean=MEAN, std=STD)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        global_idx = int(self.indices[idx])

        image = self.image_cache[global_idx]
        image_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0

        mask = self.labels[global_idx]
        if mask.shape[0] != self.image_size or mask.shape[1] != self.image_size:
            raise ValueError(
                f"Expected pre-resized label map of shape ({self.image_size}, {self.image_size}), "
                f"got {tuple(mask.shape)}."
            )
        mask_tensor = torch.from_numpy(mask.copy()).long()

        valid_tensor = None
        if self.confidence is not None and self.confidence_threshold is not None:
            conf = self.confidence[global_idx]
            if conf.shape[0] != self.image_size or conf.shape[1] != self.image_size:
                raise ValueError(
                    f"Expected pre-resized confidence map of shape ({self.image_size}, {self.image_size}), "
                    f"got {tuple(conf.shape)}."
                )
            valid_tensor = torch.from_numpy((conf >= self.confidence_threshold).astype(np.uint8))

        if self.augment:
            if torch.rand(1).item() > 0.5:
                image_tensor = TF.hflip(image_tensor)
                mask_tensor = TF.hflip(mask_tensor)
                if valid_tensor is not None:
                    valid_tensor = TF.hflip(valid_tensor)
            if torch.rand(1).item() > 0.5:
                image_tensor = TF.vflip(image_tensor)
                mask_tensor = TF.vflip(mask_tensor)
                if valid_tensor is not None:
                    valid_tensor = TF.vflip(valid_tensor)

        if valid_tensor is not None:
            mask_tensor = mask_tensor.masked_fill(~valid_tensor.bool(), self.ignore_index)

        image_tensor = self.normalize(image_tensor)
        return image_tensor, mask_tensor


def build_model(num_classes: int) -> nn.Module:
    """Build an ImageNet-pretrained DeepLabV3 model with a new segmentation head."""
    if DeepLabV3_ResNet50_Weights is not None:
        model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT, aux_loss=True)
    else:
        model = deeplabv3_resnet50(pretrained=True, aux_loss=True)

    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def keep_frozen_backbone_batchnorm_in_eval(model: nn.Module) -> None:
    for module in model.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    backbone_lr_mult: float,
) -> torch.optim.Optimizer:
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_mult})

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def forward_and_loss(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    criterion: nn.Module,
    aux_loss_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = model(images)
    logits = outputs["out"]
    loss = criterion(logits, masks)
    aux_logits = outputs.get("aux")
    if aux_logits is not None and aux_loss_weight > 0:
        loss = loss + aux_loss_weight * criterion(aux_logits, masks)
    return logits, loss


def update_confusion_matrix(
    confusion: torch.Tensor,
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> None:
    """Accumulate an on-device confusion matrix without copying predictions to CPU each batch."""
    valid = labels != ignore_index
    if not torch.any(valid):
        return

    preds_valid = preds[valid].to(torch.int64)
    labels_valid = labels[valid].to(torch.int64)
    bins = labels_valid * num_classes + preds_valid
    confusion += torch.bincount(bins, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def compute_miou_from_confusion_matrix(confusion: torch.Tensor) -> float:
    """Compute mIoU once from the accumulated confusion matrix."""
    confusion = confusion.to(torch.float32)
    intersection = confusion.diag()
    union = confusion.sum(dim=1) + confusion.sum(dim=0) - intersection
    valid = union > 0
    if not torch.any(valid):
        return 0.0
    return float((intersection[valid] / union[valid]).mean().item())


def make_empty_history() -> dict[str, list[float]]:
    return {key: [] for key in HISTORY_KEYS}


def normalize_history(history: object) -> dict[str, list[float]]:
    normalized = make_empty_history()
    if not isinstance(history, dict):
        return normalized

    for key in HISTORY_KEYS:
        values = history.get(key, [])
        if isinstance(values, list):
            normalized[key] = [float(v) for v in values]
    return normalized


def build_resume_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    global_epoch: int,
    phase_name: str,
    phase_epoch: int,
    phase_epochs: int,
    train_backbone: bool,
    best_miou: float,
    history: dict[str, list[float]],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Package enough state to continue training from the next epoch."""
    return {
        "checkpoint_version": RESUME_CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "global_epoch": int(global_epoch),
        "phase_name": phase_name,
        "phase_epoch": int(phase_epoch),
        "phase_epochs": int(phase_epochs),
        "train_backbone": bool(train_backbone),
        "best_miou": float(best_miou),
        "history": history,
        "args": {
            "epochs": int(args.epochs),
            "freeze_backbone_epochs": int(args.freeze_backbone_epochs),
            "num_classes": int(args.num_classes),
            "image_size": int(args.image_size),
            "lr": float(args.lr),
            "backbone_lr_mult": float(args.backbone_lr_mult),
            "weight_decay": float(args.weight_decay),
            "aux_loss_weight": float(args.aux_loss_weight),
        },
    }


def load_resume_checkpoint(checkpoint_path: str | Path) -> dict[str, object]:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required_keys = {
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "global_epoch",
    }
    missing_keys = sorted(key for key in required_keys if key not in checkpoint)
    if missing_keys:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is not a resumable training checkpoint. "
            f"Missing keys: {missing_keys}"
        )

    checkpoint["checkpoint_path"] = str(checkpoint_path)
    return checkpoint


def describe_resume_mismatches(checkpoint: dict[str, object], args: argparse.Namespace) -> list[str]:
    saved_args = checkpoint.get("args", {})
    if not isinstance(saved_args, dict):
        return []

    mismatches = []
    fields = ("epochs", "freeze_backbone_epochs", "num_classes", "image_size")
    for field in fields:
        saved_value = saved_args.get(field)
        current_value = getattr(args, field)
        if saved_value is not None and saved_value != current_value:
            mismatches.append(f"{field}: checkpoint={saved_value} current={current_value}")
    return mismatches


def resolve_phase_resume_position(
    phases: list[tuple[str, int, bool]],
    completed_global_epoch: int,
) -> tuple[int, int]:
    """Return the phase index and completed epoch count within that phase."""
    epochs_before_phase = 0
    for phase_idx, (_phase_name, phase_epochs, _train_backbone) in enumerate(phases):
        phase_end_epoch = epochs_before_phase + phase_epochs
        if completed_global_epoch < phase_end_epoch:
            completed_in_phase = completed_global_epoch - epochs_before_phase
            return phase_idx, completed_in_phase
        epochs_before_phase = phase_end_epoch
    return len(phases), 0


def should_log_batch_progress(batch_idx: int, num_batches: int, log_every_batches: int) -> bool:
    if log_every_batches <= 0:
        return False
    return batch_idx == 1 or batch_idx == num_batches or batch_idx % log_every_batches == 0


def maybe_log_batch_progress(
    split_name: str,
    phase_name: str,
    epoch_num: int,
    total_epochs: int,
    batch_idx: int,
    num_batches: int,
    avg_loss: float,
    running_miou: float,
    start_time: float,
) -> None:
    """Print coarse batch progress so long epochs do not look stuck."""
    elapsed = time.time() - start_time
    print(
        f"  [{phase_name}] epoch {epoch_num:>2}/{total_epochs} {split_name} "
        f"batch {batch_idx:>4}/{num_batches}  avg_loss={avg_loss:.4f}  "
        f"avg_mIoU={running_miou:.4f}  ({elapsed:.0f}s)",
        flush=True,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    aux_loss_weight: float,
    freeze_backbone: bool,
    phase_name: str,
    epoch_num: int,
    total_epochs: int,
    log_every_batches: int,
) -> tuple[float, float]:
    model.train()
    if freeze_backbone:
        keep_frozen_backbone_batchnorm_in_eval(model)

    total_loss = 0.0
    total_batches = 0
    confusion = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    num_batches = len(loader)
    epoch_start = time.time()

    for batch_idx, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits, loss = forward_and_loss(model, images, masks, criterion, aux_loss_weight)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_loss += loss.item()
        update_confusion_matrix(confusion, preds.detach(), masks, num_classes, ignore_index)
        total_batches += 1
        if should_log_batch_progress(batch_idx, num_batches, log_every_batches):
            maybe_log_batch_progress(
                split_name="train",
                phase_name=phase_name,
                epoch_num=epoch_num,
                total_epochs=total_epochs,
                batch_idx=batch_idx,
                num_batches=num_batches,
                avg_loss=total_loss / max(batch_idx, 1),
                running_miou=compute_miou_from_confusion_matrix(confusion),
                start_time=epoch_start,
            )

    return total_loss / max(total_batches, 1), compute_miou_from_confusion_matrix(confusion)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    aux_loss_weight: float,
    phase_name: str,
    epoch_num: int,
    total_epochs: int,
    log_every_batches: int,
) -> tuple[float, float]:
    model.eval()

    total_loss = 0.0
    total_batches = 0
    confusion = torch.zeros((num_classes, num_classes), device=device, dtype=torch.int64)
    num_batches = len(loader)
    eval_start = time.time()

    for batch_idx, (images, masks) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits, loss = forward_and_loss(model, images, masks, criterion, aux_loss_weight)
        preds = logits.argmax(dim=1)

        total_loss += loss.item()
        update_confusion_matrix(confusion, preds, masks, num_classes, ignore_index)
        total_batches += 1
        if should_log_batch_progress(batch_idx, num_batches, log_every_batches):
            maybe_log_batch_progress(
                split_name="val",
                phase_name=phase_name,
                epoch_num=epoch_num,
                total_epochs=total_epochs,
                batch_idx=batch_idx,
                num_batches=num_batches,
                avg_loss=total_loss / max(batch_idx, 1),
                running_miou=compute_miou_from_confusion_matrix(confusion),
                start_time=eval_start,
            )

    return total_loss / max(total_batches, 1), compute_miou_from_confusion_matrix(confusion)


def save_training_curves(history: dict[str, list[float]], best_miou: float, output_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], "o-", label="Train")
    ax1.plot(epochs, history["val_loss"], "o-", label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_miou"], "o-", label="Train")
    ax2.plot(epochs, history["val_miou"], "o-", label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mIoU")
    ax2.set_title("Mean IoU")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"DeepLabV3 Pseudo-Label Training (best val mIoU={best_miou:.4f})", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_predictions(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    output_dir: Path,
    num_classes: int,
    ignore_index: int,
    n_show: int = 5,
    suffix: str = "",
) -> None:
    model.eval()
    indices = np.linspace(0, len(dataset) - 1, min(n_show, len(dataset)), dtype=int)
    if len(indices) == 0:
        return

    fig, axes = plt.subplots(3, len(indices), figsize=(3 * len(indices), 9))
    if len(indices) == 1:
        axes = axes[:, np.newaxis]

    unnorm = transforms.Normalize(
        mean=[-m / s for m, s in zip(MEAN, STD)],
        std=[1.0 / s for s in STD],
    )

    for col, idx in enumerate(indices):
        image_tensor, mask = dataset[int(idx)]
        image_display = unnorm(image_tensor).clamp(0, 1).permute(1, 2, 0).numpy()

        with torch.no_grad():
            outputs = model(image_tensor.unsqueeze(0).to(device))
            pred = outputs["out"].argmax(dim=1).squeeze().cpu().numpy()

        mask_display = mask.numpy().copy()
        mask_display[mask_display == ignore_index] = num_classes

        axes[0, col].imshow(image_display)
        axes[0, col].set_title("Image")
        axes[0, col].axis("off")

        axes[1, col].imshow(mask_display, cmap="tab10", vmin=0, vmax=num_classes, interpolation="nearest")
        axes[1, col].set_title("Pseudo-label")
        axes[1, col].axis("off")

        axes[2, col].imshow(pred, cmap="tab10", vmin=0, vmax=num_classes - 1, interpolation="nearest")
        axes[2, col].set_title("Prediction")
        axes[2, col].axis("off")

    plt.suptitle(f"DeepLabV3 Predictions vs Pseudo-labels{suffix}", fontsize=14)
    plt.tight_layout()
    fname = f"predictions{suffix}.png"
    plt.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="First pseudo-label DeepLabV3 experiment.")
    parser.add_argument("--parquet_dir", required=True, help="Directory containing parquet image shards.")
    parser.add_argument("--labels_path", required=True, help="Path to pseudo-labels npy (N, H, W).")
    parser.add_argument("--output_dir", required=True, help="Directory to save checkpoints and plots.")
    parser.add_argument(
        "--manifest_path",
        help="Optional CSV mapping pseudo-label index to parquet file and row. "
        "Defaults to image_manifest.csv next to --labels_path if present.",
    )
    parser.add_argument("--confidence_path", help="Optional path to confidence npy matching labels.")
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        help="Ignore pseudo labels below this confidence threshold.",
    )
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_every",
        type=int,
        default=5,
        help="Save a numbered resumable checkpoint every N epochs in addition to resume_latest.pth.",
    )
    parser.add_argument(
        "--log_every_batches",
        type=int,
        default=1,
        help="Print training/validation progress every N batches. Use 0 to disable batch logs.",
    )
    parser.add_argument("--max_images", type=int, help="Optionally train on a subset for a quick experiment.")
    parser.add_argument("--ignore_index", type=int, default=DEFAULT_IGNORE_INDEX)
    parser.add_argument("--aux_loss_weight", type=float, default=DEFAULT_AUX_LOSS_WEIGHT)
    parser.add_argument(
        "--image_cache_path",
        help="Optional .npy file for a reusable resized image cache. "
        "Defaults to a cache next to --labels_path.",
    )
    parser.add_argument(
        "--rebuild_image_cache",
        action="store_true",
        help="Force rebuilding the reusable disk image cache even if a matching cache exists.",
    )
    parser.add_argument(
        "--disable_disk_cache",
        action="store_true",
        help="Keep the resized image cache only in RAM for this run.",
    )
    parser.add_argument(
        "--resume_checkpoint",
        help="Optional resumable checkpoint file created by this script, such as resume_latest.pth.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading pseudo labels from {args.labels_path} ...")
    labels = np.load(args.labels_path)
    if args.max_images is not None:
        labels = labels[: args.max_images]
    labels = remap_labels_to_zero_based(labels, args.num_classes, args.ignore_index)
    print(f"Labels shape: {labels.shape}")

    confidence = None
    if args.confidence_path:
        print(f"Loading pseudo-label confidence from {args.confidence_path} ...")
        confidence = np.load(args.confidence_path)
        if args.max_images is not None:
            confidence = confidence[: args.max_images]
        if confidence.shape != labels.shape:
            raise ValueError(
                f"Confidence shape {confidence.shape} does not match labels shape {labels.shape}."
            )
        if args.confidence_threshold is not None:
            keep_ratio = float((confidence >= args.confidence_threshold).mean())
            print(
                f"Keeping {keep_ratio * 100:.2f}% of pseudo-label patches "
                f"at confidence >= {args.confidence_threshold:.3f}.",
                flush=True,
            )

    n_total = labels.shape[0]
    if n_total < 2:
        raise ValueError("Need at least two labeled samples to train and validate.")

    input_manifest_path = None
    if args.manifest_path:
        input_manifest_path = Path(args.manifest_path).expanduser().resolve()
    else:
        candidate_manifest = Path(args.labels_path).expanduser().resolve().with_name("image_manifest.csv")
        if candidate_manifest.exists():
            input_manifest_path = candidate_manifest

    manifest_rows = None
    if input_manifest_path is not None:
        print(f"Loading manifest from {input_manifest_path} ...")
        manifest_rows = load_and_validate_manifest(input_manifest_path, args.parquet_dir, n_total)
    else:
        print(
            "No manifest provided; falling back to traversal-order image loading. "
            "This assumes pseudo labels were generated in the same parquet order.",
            flush=True,
        )

    labels_source_path = Path(args.labels_path).expanduser().resolve()
    label_cache_dtype = np.uint8
    if labels.min() < 0 or labels.max() > np.iinfo(np.uint8).max or not 0 <= args.ignore_index <= np.iinfo(np.uint8).max:
        label_cache_dtype = np.int16
    labels_cache_path = labels_source_path.with_name(
        f"{labels_source_path.stem}_resized_{args.image_size}_n{n_total}.npy"
    )
    labels = cache_resized_maps(
        maps=labels,
        source_path=labels_source_path,
        cache_path=labels_cache_path,
        image_size=args.image_size,
        cache_kind="label",
        resize_fn=resize_nearest,
        output_dtype=label_cache_dtype,
    )
    print(f"Resized labels: {labels.shape} ({labels.dtype})", flush=True)

    if confidence is not None and args.confidence_threshold is not None:
        confidence_source_path = Path(args.confidence_path).expanduser().resolve()
        confidence_cache_path = confidence_source_path.with_name(
            f"{confidence_source_path.stem}_resized_{args.image_size}_n{n_total}.npy"
        )
        confidence = cache_resized_maps(
            maps=confidence,
            source_path=confidence_source_path,
            cache_path=confidence_cache_path,
            image_size=args.image_size,
            cache_kind="confidence",
            resize_fn=resize_nearest_float,
            output_dtype=np.float16,
        )
        print(f"Resized confidence: {confidence.shape} ({confidence.dtype})", flush=True)

    if args.disable_disk_cache:
        image_cache_path = None
    elif args.image_cache_path:
        image_cache_path = Path(args.image_cache_path).expanduser().resolve()
    else:
        labels_path = Path(args.labels_path).expanduser().resolve()
        image_cache_path = labels_path.with_name(f"{labels_path.stem}_image_cache_{args.image_size}.npy")

    output_manifest_path = output_dir / "image_manifest.csv"
    image_cache = cache_images(
        args.parquet_dir,
        args.image_size,
        n_total,
        manifest_rows=manifest_rows,
        manifest_path=output_manifest_path,
        image_cache_path=image_cache_path,
        rebuild_image_cache=args.rebuild_image_cache,
    )
    print(f"Image cache: {image_cache.shape} ({image_cache.nbytes / 1e9:.1f} GB)")

    all_indices = np.arange(n_total)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(all_indices)
    n_val = int(round(n_total * args.val_split))
    n_val = min(max(n_val, 1), n_total - 1)
    val_idx = np.sort(all_indices[:n_val])
    train_idx = np.sort(all_indices[n_val:])
    print(f"Train: {len(train_idx)}  Val: {len(val_idx)}")

    train_dataset = PseudoLabelSegmentationDataset(
        image_cache=image_cache,
        labels=labels,
        indices=train_idx,
        image_size=args.image_size,
        augment=True,
        confidence=confidence,
        confidence_threshold=args.confidence_threshold,
        ignore_index=args.ignore_index,
    )
    val_dataset = PseudoLabelSegmentationDataset(
        image_cache=image_cache,
        labels=labels,
        indices=val_idx,
        image_size=args.image_size,
        augment=False,
        confidence=confidence,
        confidence_threshold=args.confidence_threshold,
        ignore_index=args.ignore_index,
    )

    drop_last = len(train_dataset) >= args.batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    print(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}", flush=True)

    model = build_model(args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=args.ignore_index)
    resume_checkpoint = None
    best_miou = float("-inf")
    history = make_empty_history()
    global_epoch = 0

    if args.resume_checkpoint:
        resume_checkpoint = load_resume_checkpoint(args.resume_checkpoint)
        mismatches = describe_resume_mismatches(resume_checkpoint, args)
        if mismatches:
            print(
                "Warning: resume checkpoint settings differ from the current CLI args: "
                + "; ".join(mismatches),
                flush=True,
            )

        model.load_state_dict(resume_checkpoint["model_state_dict"])
        best_miou = float(resume_checkpoint.get("best_miou", float("-inf")))
        history = normalize_history(resume_checkpoint.get("history"))
        global_epoch = int(resume_checkpoint.get("global_epoch", 0))
        print(
            f"Loaded resume checkpoint from {resume_checkpoint['checkpoint_path']} "
            f"after epoch {global_epoch}.",
            flush=True,
        )

    warmup_epochs = min(args.freeze_backbone_epochs, args.epochs)
    finetune_epochs = max(args.epochs - warmup_epochs, 0)
    phases = []
    if warmup_epochs > 0:
        phases.append(("head_warmup", warmup_epochs, False))
    if finetune_epochs > 0:
        phases.append(("full_finetune", finetune_epochs, True))

    if global_epoch >= args.epochs:
        print(
            f"Checkpoint already completed {global_epoch} epoch(s), which matches/exceeds "
            f"--epochs {args.epochs}. Nothing to resume.",
            flush=True,
        )
        return

    resume_phase_idx, resume_completed_phase_epochs = resolve_phase_resume_position(phases, global_epoch)

    for phase_idx, (phase_name, phase_epochs, train_backbone) in enumerate(phases):
        if phase_idx < resume_phase_idx:
            continue

        set_backbone_trainable(model, train_backbone)
        optimizer = build_optimizer(model, args.lr, args.weight_decay, args.backbone_lr_mult)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(phase_epochs, 1))
        phase_epoch_start = 0

        if resume_checkpoint is not None and phase_idx == resume_phase_idx and resume_completed_phase_epochs > 0:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            phase_epoch_start = resume_completed_phase_epochs
            print(
                f"Resuming phase '{phase_name}' at epoch {global_epoch + 1} "
                f"after completing {resume_completed_phase_epochs}/{phase_epochs} epoch(s) "
                f"in this phase.",
                flush=True,
            )
        elif resume_checkpoint is not None and phase_idx == resume_phase_idx and global_epoch > 0:
            print(
                f"Resuming at the start of phase '{phase_name}' after completing epoch {global_epoch}.",
                flush=True,
            )

        trainable_params = count_trainable_parameters(model)
        phase_desc = "unfrozen" if train_backbone else "frozen"
        print(
            f"\nStarting phase '{phase_name}' for {phase_epochs} epoch(s) "
            f"with backbone {phase_desc} ({trainable_params:,} trainable params).",
            flush=True,
        )

        for phase_epoch_idx in range(phase_epoch_start, phase_epochs):
            global_epoch += 1
            t0 = time.time()

            train_loss, train_miou = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                num_classes=args.num_classes,
                ignore_index=args.ignore_index,
                aux_loss_weight=args.aux_loss_weight,
                freeze_backbone=not train_backbone,
                phase_name=phase_name,
                epoch_num=global_epoch,
                total_epochs=args.epochs,
                log_every_batches=args.log_every_batches,
            )
            val_loss, val_miou = validate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=args.num_classes,
                ignore_index=args.ignore_index,
                aux_loss_weight=args.aux_loss_weight,
                phase_name=phase_name,
                epoch_num=global_epoch,
                total_epochs=args.epochs,
                log_every_batches=args.log_every_batches,
            )
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_miou"].append(train_miou)
            history["val_miou"].append(val_miou)

            elapsed = time.time() - t0
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {global_epoch:>3}/{args.epochs}  phase={phase_name}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"train_mIoU={train_miou:.4f}  val_mIoU={val_miou:.4f}  "
                f"lr={lr_now:.2e}  ({elapsed:.0f}s)",
                flush=True,
            )

            if val_miou > best_miou:
                best_miou = val_miou
                safe_torch_save(model.state_dict(), output_dir / "best_model.pth")
                print(f"  -> New best model (mIoU={best_miou:.4f})", flush=True)

            resume_state = build_resume_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                global_epoch=global_epoch,
                phase_name=phase_name,
                phase_epoch=phase_epoch_idx + 1,
                phase_epochs=phase_epochs,
                train_backbone=train_backbone,
                best_miou=best_miou,
                history=history,
                args=args,
            )
            safe_torch_save(resume_state, output_dir / "resume_latest.pth")

            if args.save_every > 0 and global_epoch % args.save_every == 0:
                safe_torch_save(resume_state, output_dir / f"checkpoint_epoch{global_epoch}.pth")

            save_predictions(
                model=model,
                dataset=val_dataset,
                device=device,
                output_dir=output_dir,
                num_classes=args.num_classes,
                ignore_index=args.ignore_index,
                n_show=5,
                suffix=f"_epoch{global_epoch}",
            )
            save_training_curves(history, best_miou, output_dir)

    safe_torch_save(model.state_dict(), output_dir / "final_model.pth")
    print("Saved final_model.pth", flush=True)

    if (output_dir / "best_model.pth").exists():
        model.load_state_dict(torch.load(output_dir / "best_model.pth", map_location=device, weights_only=True))
        print("\nGenerating final validation predictions from best checkpoint ...")
        save_predictions(
            model=model,
            dataset=val_dataset,
            device=device,
            output_dir=output_dir,
            num_classes=args.num_classes,
            ignore_index=args.ignore_index,
            n_show=10,
        )

    save_training_curves(history, best_miou, output_dir)
    print(f"\nDone. Best val mIoU: {best_miou:.4f}")
    print(f"Results -> {output_dir}")


if __name__ == "__main__":
    main()
