from __future__ import annotations

import hashlib
import mmap
import os
import time
from bisect import bisect_right
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.scripts.data_preprocess import (
    _build_global_transform,
    _build_local_transform,
    dino_multicrop_collate,
    load_image,
)


def _raw_image_to_encoded_bytes(raw_data: Any) -> bytes:
    """Normalize a parquet image payload into encoded image bytes."""
    if isinstance(raw_data, (bytes, bytearray)):
        return bytes(raw_data)

    if isinstance(raw_data, dict):
        if raw_data.get("bytes") is not None:
            return bytes(raw_data["bytes"])
        if raw_data.get("path"):
            return Path(raw_data["path"]).read_bytes()
        if raw_data.get("image") is not None:
            return _raw_image_to_encoded_bytes(raw_data["image"])

    if isinstance(raw_data, (str, os.PathLike)):
        return Path(raw_data).read_bytes()

    # Fallback for uncommon payload types by re-encoding losslessly.
    image = load_image(raw_data)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class CachedBaseProdDataset(Dataset):
    """BASEPROD dataset with optional encoded-byte caching and RAM preloading.

    When ``cache_dir`` is set, the dataset can build a worker-safe cache of the
    original encoded image bytes in a contiguous binary file plus a small index.
    This avoids repeated parquet reads while still allowing ``num_workers > 0``.

    When ``preload=True`` every image is decoded into a PIL Image at init time
    and kept in a plain list. This maximizes per-sample access speed but uses a
    large amount of host RAM, so the training loop should keep ``num_workers=0``.
    """

    def __init__(
        self,
        parquet_paths: list[str],
        transform=None,
        image_col: str = "color",
        limit: int | None = None,
        row_group_cache_size: int = 8,
        preload: bool = False,
        cache_dir: str | None = None,
    ):
        self.parquet_paths = list(parquet_paths)
        self.transform = transform
        self.image_col = image_col
        self.limit = limit
        self.row_group_cache_size = row_group_cache_size
        self.preload = preload
        self.cache_dir = cache_dir

        self.file_infos: list[dict[str, Any]] = []
        self.cumulative_sizes: list[int] = []
        self._parquet_files: dict[int, pq.ParquetFile] = {}
        self._row_group_cache: OrderedDict[tuple[int, int], Any] = OrderedDict()
        self._preloaded_images: list | None = None
        self._encoded_cache_index: np.ndarray | None = None
        self._encoded_cache_handle = None
        self._encoded_cache_mmap: mmap.mmap | None = None

        total_rows = 0
        for path in self.parquet_paths:
            parquet_file = pq.ParquetFile(path)
            rows_in_file = parquet_file.metadata.num_rows

            if self.limit is not None:
                remaining = self.limit - total_rows
                if remaining <= 0:
                    break
                rows_to_add = min(rows_in_file, remaining)
            else:
                rows_to_add = rows_in_file

            row_group_ends = []
            current_total = 0
            for rg_idx in range(parquet_file.metadata.num_row_groups):
                current_total += parquet_file.metadata.row_group(rg_idx).num_rows
                row_group_ends.append(current_total)

            total_rows += rows_to_add
            self.file_infos.append(
                {
                    "path": path,
                    "rows_to_add": rows_to_add,
                    "row_group_ends": row_group_ends,
                }
            )
            self.cumulative_sizes.append(total_rows)

        if self.cache_dir:
            self._ensure_encoded_cache()
        if self.preload:
            self._preload_all_images()

    def _cache_prefix(self) -> Path | None:
        """Return a stable cache prefix for the selected parquet subset."""
        if not self.cache_dir:
            return None
        key_parts = sorted(self.parquet_paths) + [str(self.limit)]
        key = hashlib.sha256("\n".join(key_parts).encode()).hexdigest()[:16]
        return Path(self.cache_dir) / f"image_cache_{key}"

    def _cache_paths(self) -> tuple[Path | None, Path | None]:
        prefix = self._cache_prefix()
        if prefix is None:
            return None, None
        return Path(f"{prefix}.bin"), Path(f"{prefix}.index.npy")

    def _cache_available(self) -> bool:
        cache_bin, cache_index = self._cache_paths()
        return (
            cache_bin is not None
            and cache_index is not None
            and cache_bin.exists()
            and cache_index.exists()
        )

    def _iter_raw_image_values(self, desc: str):
        for path_info in tqdm(self.file_infos, desc=desc):
            pf = pq.ParquetFile(path_info["path"])
            rows_remaining = path_info["rows_to_add"]
            for rg_idx in range(pf.metadata.num_row_groups):
                if rows_remaining <= 0:
                    break
                table = pf.read_row_group(rg_idx, columns=[self.image_col])
                col = table[self.image_col]
                for row_idx in range(len(col)):
                    if rows_remaining <= 0:
                        break
                    yield col[row_idx].as_py()
                    rows_remaining -= 1

    def _build_encoded_cache(self, cache_bin: Path, cache_index: Path) -> None:
        num_images = len(self)
        cache_bin.parent.mkdir(parents=True, exist_ok=True)
        tmp_bin = cache_bin.with_name(f"{cache_bin.name}.tmp")
        tmp_index = cache_index.with_name(f"{cache_index.name}.tmp")
        offsets = np.zeros((num_images, 2), dtype=np.int64)

        print(f"Building encoded image cache at {cache_bin}...", flush=True)
        start = time.time()
        global_idx = 0

        try:
            with tmp_bin.open("wb") as handle:
                for raw_data in self._iter_raw_image_values("Caching encoded images"):
                    payload = _raw_image_to_encoded_bytes(raw_data)
                    offset = handle.tell()
                    handle.write(payload)
                    offsets[global_idx] = (offset, len(payload))
                    global_idx += 1

            with tmp_index.open("wb") as handle:
                np.save(handle, offsets, allow_pickle=False)

            os.replace(tmp_bin, cache_bin)
            os.replace(tmp_index, cache_index)
        finally:
            if tmp_bin.exists():
                tmp_bin.unlink()
            if tmp_index.exists():
                tmp_index.unlink()

        elapsed = time.time() - start
        size_gb = cache_bin.stat().st_size / (1024 ** 3)
        print(
            f"Cached {global_idx:,} encoded images in {elapsed:.1f}s "
            f"({size_gb:.1f} GB on disk)",
            flush=True,
        )

    def _ensure_encoded_cache(self) -> None:
        cache_bin, cache_index = self._cache_paths()
        if cache_bin is None or cache_index is None:
            return
        if self._cache_available():
            print(f"Using encoded image cache from {cache_bin}", flush=True)
            return
        self._build_encoded_cache(cache_bin, cache_index)

    def _open_encoded_cache(self) -> bool:
        if not self._cache_available():
            return False

        cache_bin, cache_index = self._cache_paths()
        assert cache_bin is not None
        assert cache_index is not None

        if self._encoded_cache_index is None:
            with cache_index.open("rb") as handle:
                self._encoded_cache_index = np.load(handle, allow_pickle=False)

        if self._encoded_cache_mmap is None:
            self._encoded_cache_handle = cache_bin.open("rb")
            self._encoded_cache_mmap = mmap.mmap(
                self._encoded_cache_handle.fileno(),
                0,
                access=mmap.ACCESS_READ,
            )
        return True

    def _get_cached_image_bytes(self, idx: int) -> bytes:
        if not self._open_encoded_cache():
            raise RuntimeError("Encoded image cache is not available.")
        assert self._encoded_cache_index is not None
        assert self._encoded_cache_mmap is not None
        offset, length = self._encoded_cache_index[idx]
        start = int(offset)
        end = start + int(length)
        return self._encoded_cache_mmap[start:end]

    def _preload_all_images(self) -> None:
        num_images = len(self)
        print(f"Preloading {num_images:,} images into memory...", flush=True)
        start = time.time()
        images: list = [None] * num_images
        if self._cache_available():
            iterator = tqdm(range(num_images), desc="Decoding cached images")
            for idx in iterator:
                images[idx] = load_image(self._get_cached_image_bytes(idx))
            num_loaded = num_images
        else:
            num_loaded = 0
            for raw_data in self._iter_raw_image_values("Reading parquet files"):
                images[num_loaded] = load_image(raw_data)
                num_loaded += 1
        elapsed = time.time() - start
        print(
            f"Preloaded {num_loaded:,} images in {elapsed:.1f}s "
            f"({num_loaded / max(elapsed, 0.1):.0f} img/s)",
            flush=True,
        )
        self._preloaded_images = images

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_parquet_files"] = {}
        state["_row_group_cache"] = OrderedDict()
        state["_encoded_cache_index"] = None
        state["_encoded_cache_handle"] = None
        state["_encoded_cache_mmap"] = None
        return state

    def __del__(self) -> None:
        try:
            if self._encoded_cache_mmap is not None:
                self._encoded_cache_mmap.close()
            if self._encoded_cache_handle is not None:
                self._encoded_cache_handle.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def _get_parquet_file(self, file_idx: int) -> pq.ParquetFile:
        parquet_file = self._parquet_files.get(file_idx)
        if parquet_file is None:
            parquet_file = pq.ParquetFile(self.file_infos[file_idx]["path"])
            self._parquet_files[file_idx] = parquet_file
        return parquet_file

    def _get_row_group_table(self, file_idx: int, row_group_idx: int):
        cache_key = (file_idx, row_group_idx)
        table = self._row_group_cache.get(cache_key)
        if table is not None:
            self._row_group_cache.move_to_end(cache_key)
            return table

        parquet_file = self._get_parquet_file(file_idx)
        table = parquet_file.read_row_group(row_group_idx, columns=[self.image_col])
        self._row_group_cache[cache_key] = table

        while len(self._row_group_cache) > self.row_group_cache_size:
            self._row_group_cache.popitem(last=False)
        return table

    def _locate_index(self, idx: int) -> tuple[int, int]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        file_idx = bisect_right(self.cumulative_sizes, idx)
        prev_cumulative = 0 if file_idx == 0 else self.cumulative_sizes[file_idx - 1]
        local_idx = idx - prev_cumulative
        return file_idx, local_idx

    def get_raw_image(self, idx: int):
        if self._preloaded_images is not None:
            return self._preloaded_images[idx]
        if self._cache_available():
            return load_image(self._get_cached_image_bytes(idx))
        file_idx, local_idx = self._locate_index(idx)
        row_group_ends = self.file_infos[file_idx]["row_group_ends"]
        row_group_idx = bisect_right(row_group_ends, local_idx)
        row_group_start = 0 if row_group_idx == 0 else row_group_ends[row_group_idx - 1]
        idx_in_row_group = local_idx - row_group_start

        table = self._get_row_group_table(file_idx, row_group_idx)
        image_data = table[self.image_col][idx_in_row_group].as_py()
        return load_image(image_data)

    def __getitem__(self, idx: int):
        img = self.get_raw_image(idx)
        if self.transform is not None:
            img = self.transform(img)
        return img, -1


class CachedDINOMultiCropDataset(Dataset):
    """DINO-style multicrop dataset backed by cached parquet readers."""

    def __init__(
        self,
        parquet_paths: list[str],
        num_global_crops: int = 2,
        num_local_crops: int = 6,
        global_size: int = 224,
        local_size: int = 98,
        image_col: str = "color",
        limit: int | None = None,
        row_group_cache_size: int = 8,
        preload: bool = False,
        cache_dir: str | None = None,
    ):
        self.base_dataset = CachedBaseProdDataset(
            parquet_paths=parquet_paths,
            transform=None,
            image_col=image_col,
            limit=limit,
            row_group_cache_size=row_group_cache_size,
            preload=preload,
            cache_dir=cache_dir,
        )
        self.num_global_crops = num_global_crops
        self.num_local_crops = num_local_crops
        self.global_transform = _build_global_transform(size=global_size)
        self.local_transform = _build_local_transform(size=local_size)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> dict[str, list]:
        img = self.base_dataset.get_raw_image(idx)
        global_crops = [self.global_transform(img) for _ in range(self.num_global_crops)]
        local_crops = [self.local_transform(img) for _ in range(self.num_local_crops)]
        return {"global_crops": global_crops, "local_crops": local_crops}


__all__ = [
    "CachedBaseProdDataset",
    "CachedDINOMultiCropDataset",
    "dino_multicrop_collate",
]
