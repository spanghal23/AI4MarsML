"""
Full BASEPROD feature extraction — DINOv2 ViT-S/14 patch tokens

Iterates parquet shards one at a time, loading each shard fully into memory
before running DINOv2 in batches. This avoids the per-row parquet open overhead
of the DataLoader approach.

Output shape: (N, P, 384)  — N images, P=(res//14)^2 patches, 384-dim features

Usage:
    # Test with 100 images at 448x448 (32x32 patches)
    python src/scripts/extract_all.py --limit 100

    # Full dataset at 784x784 (56x56 patches, ~152 GB output)
    python src/scripts/extract_all.py --res 784
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms.v2 as transforms
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.scripts.data_preprocess import get_parquet_files, load_image, mean, std

# Respect TORCH_HOME env var (set by SLURM job scripts); fall back to project root
_torch_hub = os.environ.get("TORCH_HOME", str(PROJECT_ROOT / "data" / ".torch_hub"))
torch.hub.set_dir(_torch_hub)

FEATURE_DIM = 384


def count_rows(parquet_files):
    return sum(pq.ParquetFile(f).metadata.num_rows for f in parquet_files)


def iter_shard(parquet_path, image_col="color", limit=None):
    """Yield PIL images from one parquet shard, up to limit."""
    pf = pq.ParquetFile(parquet_path)
    yielded = 0
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=[image_col])
        for row in table[image_col]:
            yield load_image(row.as_py())
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def run_batch(imgs, backbone, device, transform):
    tensors = torch.stack([transform(img) for img in imgs]).to(device)
    with torch.no_grad():
        return backbone.forward_features(tensors)["x_norm_patchtokens"].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str,
                        default=str(PROJECT_ROOT / "data" / "BASEPROD"))
    parser.add_argument("--output", type=str, default=None,
                        help="Output .npy path. Defaults to artifacts/features/patch_features_<res>.npy")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--res", type=int, default=448,
                        help="Input resolution (must be divisible by 14). Default: 448 (32x32 patches). "
                             "Use 784 for 56x56 patches.")
    parser.add_argument("--image_col", type=str, default="color",
                        help="Parquet column to extract (color, depth, thermal_rgb)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap total images (for testing)")
    args = parser.parse_args()

    if args.res % 14 != 0:
        raise ValueError(f"--res {args.res} must be divisible by 14 (DINOv2 patch size)")

    patch_grid = args.res // 14
    patches_per_image = patch_grid * patch_grid
    print(f"Resolution: {args.res}x{args.res}  →  {patch_grid}x{patch_grid} patch grid  ({patches_per_image} patches/image)")

    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Resize((args.res, args.res), antialias=True),
        transforms.Normalize(mean=mean, std=std),
    ])

    if args.output is None:
        args.output = str(PROJECT_ROOT / "artifacts" / "features" / f"patch_features_{args.image_col}_{args.res}.npy")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    parquet_files = get_parquet_files(args.data_dir)
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {args.data_dir}")
    print(f"Found {len(parquet_files)} parquet shards")

    total = count_rows(parquet_files)
    N = min(total, args.limit) if args.limit else total
    print(f"Total images to extract: {N}")

    # --- model ---
    print("Loading DINOv2 ViT-S/14 ...")
    backbone = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
    ).to(device)
    backbone.eval()

    # --- pre-allocate memmap output ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gb = N * patches_per_image * FEATURE_DIM * 4 / 1e9
    print(f"Pre-allocating {out_path}  ({N} x {patches_per_image} x {FEATURE_DIM}, ~{gb:.1f} GB) ...")
    feat_file = np.lib.format.open_memmap(
        str(out_path), mode="w+", dtype=np.float32,
        shape=(N, patches_per_image, FEATURE_DIM),
    )

    # --- extraction loop: one shard at a time ---
    ptr = 0
    remaining = N
    batch = []
    t0 = time.time()

    with tqdm(total=N, desc="Extracting", unit="img") as pbar:
        for shard in parquet_files:
            if remaining <= 0:
                break
            for img in iter_shard(shard, image_col=args.image_col):
                batch.append(img)
                remaining -= 1
                if len(batch) == args.batch_size or remaining == 0:
                    feats = run_batch(batch, backbone, device, transform)
                    feat_file[ptr : ptr + len(feats)] = feats
                    ptr += len(feats)
                    pbar.update(len(feats))
                    batch = []
                if remaining <= 0:
                    break

    feat_file.flush()
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s  ({elapsed/ptr*1000:.1f} ms/image)")
    print(f"Saved {ptr} images → {out_path}  shape={feat_file.shape}")


if __name__ == "__main__":
    main()
