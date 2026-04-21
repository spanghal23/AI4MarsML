# export_images_no_conflict.py
# Exports a new batch of BASEPROD images for labeling, skipping any that
# already exist in an existing labeling folder.

import argparse
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--existing_dir", required=True,
                        help="Folder of existing labeled images (filenames like baseprod_000254.png)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_images", type=int, default=500)
    args = parser.parse_args()

    # extract existing indices from filenames
    existing_dir = Path(args.existing_dir)
    pattern = re.compile(r"baseprod_(\d+)")
    existing_indices = set()
    for f in existing_dir.iterdir():
        m = pattern.search(f.name)
        if m:
            existing_indices.add(int(m.group(1)))
    print(f"Found {len(existing_indices)} existing image indices to skip")

    # load dataset
    parquet_files = get_parquet_files(args.parquet_dir)
    dataset = BaseProdDataset(parquet_files)
    n_total = len(dataset)
    print(f"Total BASEPROD images: {n_total}")

    # generate evenly-spaced candidates, skip conflicts
    # use 2x candidates so we have headroom after filtering
    candidates = np.linspace(0, n_total - 1, args.n_images * 2, dtype=int)
    new_indices = []
    for idx in candidates:
        if int(idx) in existing_indices:
            continue
        new_indices.append(int(idx))
        if len(new_indices) >= args.n_images:
            break

    if len(new_indices) < args.n_images:
        print(f"WARNING: Only found {len(new_indices)} non-conflicting indices "
              f"(requested {args.n_images}). Increasing candidate pool...")
        # fall back to dense scan
        all_candidates = list(range(n_total))
        new_indices = [i for i in all_candidates if i not in existing_indices]
        # subsample evenly
        if len(new_indices) > args.n_images:
            step = len(new_indices) / args.n_images
            new_indices = [new_indices[int(i * step)] for i in range(args.n_images)]

    print(f"Selected {len(new_indices)} new image indices")

    # save them
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, idx in enumerate(new_indices):
        img = dataset.get_raw_image(int(idx))
        out_path = output_dir / f"baseprod_{idx:06d}.png"
        img.save(out_path)
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(new_indices)}] Saved up to {out_path.name}")

    print(f"\nDone — {len(new_indices)} images saved to {output_dir}")
    print(f"No overlap with {len(existing_indices)} existing images")


if __name__ == "__main__":
    main()
