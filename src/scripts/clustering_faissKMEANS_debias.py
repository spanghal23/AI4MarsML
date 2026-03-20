# clustering_faissKMEANS_debias.py
# faiss GPU KMeans with per-position mean subtraction (spatial debiasing)
# DINOv2 features have strong positional structure due to the fixed rover camera angle
# (sky always appears at the top, ground at the bottom). This script subtracts the
# mean feature vector at each patch position across the training set before clustering,
# so the model focuses on terrain content rather than layout.
# Best results: k=3 (silhouette=0.1086)

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
import torchvision.transforms.v2 as transforms
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files, load_image, mean, std

DISPLAY_TRANSFORM = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Resize((224, 224), antialias=True),
])


def load_display_images(parquet_dir, global_indices):
    parquet_files = get_parquet_files(parquet_dir)
    dataset = BaseProdDataset(parquet_files)
    print(f"Loading {len(global_indices)} display images ...")
    return [DISPLAY_TRANSFORM(dataset.get_raw_image(int(i))) for i in global_indices]


def save_seg_grid(display_tensors, seg_maps, patch_grid, k, title, output_dir, prefix, n_per_fig=5):
    n = len(display_tensors)
    rows = 2 if display_tensors is not None else 1
    for batch_idx, start in enumerate(range(0, n, n_per_fig)):
        end = min(start + n_per_fig, n)
        cols = end - start
        fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
        if cols == 1:
            axes = axes[:, np.newaxis] if rows > 1 else axes[np.newaxis, np.newaxis]
        elif rows == 1:
            axes = axes[np.newaxis, :]
        for i in range(cols):
            if display_tensors is not None:
                img_np = display_tensors[start + i].permute(1, 2, 0).numpy()
                axes[0, i].imshow(img_np)
                axes[0, i].set_title(f"Image {start + i}")
                axes[0, i].axis("off")
            axes[rows - 1, i].imshow(seg_maps[start + i], cmap="tab10",
                                     interpolation="nearest", vmin=0, vmax=k - 1)
            axes[rows - 1, i].set_title(f"{patch_grid}x{patch_grid} seg")
            axes[rows - 1, i].axis("off")
        plt.suptitle(title, fontsize=13)
        plt.tight_layout()
        fname = f"{prefix}_{batch_idx + 1:03d}.png"
        plt.savefig(Path(output_dir) / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved {fname}")


def save_pseudo_masks(seg_maps, patch_grid, k, output_dir, n_show=5):
    n_show = min(n_show, len(seg_maps))
    fig, axes = plt.subplots(2, n_show, figsize=(3.5 * n_show, 7))
    for col in range(n_show):
        seg = seg_maps[col]
        upsized = np.array(PILImage.fromarray(seg.astype(np.uint8)).resize(
            (patch_grid * 14, patch_grid * 14), PILImage.NEAREST))
        axes[0, col].imshow(seg, cmap="tab10", interpolation="nearest", vmin=0, vmax=k - 1)
        axes[0, col].set_title(f"{patch_grid}x{patch_grid}")
        axes[0, col].axis("off")
        axes[1, col].imshow(upsized, cmap="tab10", interpolation="nearest", vmin=0, vmax=k - 1)
        axes[1, col].set_title(f"{patch_grid * 14}x{patch_grid * 14}")
        axes[1, col].axis("off")
    plt.suptitle(f"faiss KMeans Pseudo Masks (k={k}, debiased)", fontsize=13)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "pseudo_masks.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved pseudo_masks.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--train_images", type=int, default=2000)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--assign_chunk", type=int, default=500)
    parser.add_argument("--vis_images", type=int, default=20)
    parser.add_argument("--parquet_dir", type=str, default=None)
    parser.add_argument("--niter", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import faiss

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"Opening feature file: {args.features_path}")
    feat_mmap = np.load(args.features_path, mmap_mode='r')
    total_images, n_patches, dim = feat_mmap.shape
    patch_grid = int(round(n_patches ** 0.5))

    if args.max_images is not None and args.max_images < total_images:
        selected_idx = np.linspace(0, total_images - 1, args.max_images, dtype=int)
        n_images = args.max_images
    else:
        selected_idx = np.arange(total_images)
        n_images = total_images

    print(f"  Shape: {feat_mmap.shape}  using {n_images} images  patch grid: {patch_grid}x{patch_grid}")

    n_train = min(args.train_images, n_images)
    train_idx = selected_idx[np.sort(rng.choice(n_images, size=n_train, replace=False))]
    gb = n_train * n_patches * dim * 4 / 1e9
    print(f"\nLoading {n_train} training images into RAM ({gb:.1f} GB) ...")
    t0 = time.time()
    X_train = feat_mmap[train_idx].astype(np.float32)  # (n_train, n_patches, dim)

    # subtract mean feature at each patch position to remove layout bias
    print("  Computing per-position mean for spatial debiasing ...")
    pos_mean = X_train.mean(axis=0)  # (n_patches, dim)
    X_train = np.ascontiguousarray((X_train - pos_mean).reshape(-1, dim))
    print(f"  Loaded + debiased in {time.time() - t0:.1f}s  shape: {X_train.shape}")

    ngpu = faiss.get_num_gpus()
    print(f"\nfaiss sees {ngpu} GPU(s)")
    print(f"Training faiss KMeans (k={args.k}, niter={args.niter}) on {len(X_train):,} patches ...")
    t0 = time.time()
    kmeans = faiss.Kmeans(dim, args.k, niter=args.niter,
                          gpu=(ngpu > 0), seed=args.seed, verbose=True)
    kmeans.train(X_train)
    print(f"  Done in {time.time() - t0:.1f}s")

    _, labels_col = kmeans.index.search(X_train, 1)
    train_labels = labels_col.flatten()

    sil_n = min(10_000, len(X_train))
    sil_idx = rng.choice(len(X_train), size=sil_n, replace=False)
    sil = silhouette_score(X_train[sil_idx], train_labels[sil_idx], random_state=args.seed)
    print(f"\nSilhouette score ({sil_n:,} patches): {sil:.4f}")
    print(f"{'faiss KMeans (debiased)':<26} k={args.k}  silhouette={sil:.4f}")
    del X_train

    labels_path = Path(args.output_dir) / "all_labels.npy"
    conf_path = Path(args.output_dir) / "all_confidence.npy"
    print(f"\nAssigning labels to all {n_images} images (chunk={args.assign_chunk}) -> {labels_path}")
    all_labels = np.lib.format.open_memmap(
        str(labels_path), mode='w+', dtype=np.uint8,
        shape=(n_images, patch_grid, patch_grid)
    )
    all_conf = np.lib.format.open_memmap(
        str(conf_path), mode='w+', dtype=np.float16,
        shape=(n_images, patch_grid, patch_grid)
    )
    t0 = time.time()
    chunk = args.assign_chunk
    for ci in range(0, n_images, chunk):
        idx_chunk = selected_idx[ci:ci + chunk]
        blk = feat_mmap[idx_chunk].astype(np.float32)
        blk = np.ascontiguousarray((blk - pos_mean).reshape(-1, dim))
        dists, lbl = kmeans.index.search(blk, 2)
        all_labels[ci:ci + chunk] = lbl[:, 0].reshape(-1, patch_grid, patch_grid)
        d1, d2 = dists[:, 0], dists[:, 1]
        conf = 1.0 - np.where(d2 == 0, 0.0, d1 / np.where(d2 == 0, 1, d2))
        all_conf[ci:ci + chunk] = conf.reshape(-1, patch_grid, patch_grid).astype(np.float16)
        if (ci // chunk) % 10 == 0:
            print(f"  {ci}/{n_images} images assigned ...")
    all_labels.flush()
    all_conf.flush()
    del all_labels, all_conf
    all_labels = np.lib.format.open_memmap(str(labels_path), mode='r')
    all_conf = np.lib.format.open_memmap(str(conf_path), mode='r')
    high_conf_pct = (all_conf > 0.5).mean() * 100
    print(f"  Done in {time.time() - t0:.1f}s  saved -> {labels_path}")
    print(f"  High-confidence patches (>0.5): {high_conf_pct:.1f}%")

    print("\nRunning t-SNE ...")
    tsne_local_idx = np.sort(rng.choice(n_images, size=min(500, n_images), replace=False))
    tsne_img_idx = selected_idx[tsne_local_idx]
    X_tsne_imgs = np.ascontiguousarray((feat_mmap[tsne_img_idx].astype(np.float32) - pos_mean).reshape(-1, dim))
    tsne_labels_col = all_labels[tsne_local_idx].reshape(-1)
    tsne_n = min(3000, len(X_tsne_imgs))
    tsne_idx = rng.choice(len(X_tsne_imgs), size=tsne_n, replace=False)
    X_2d = TSNE(n_components=2, random_state=args.seed,
                perplexity=30).fit_transform(X_tsne_imgs[tsne_idx])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X_2d[:, 0], X_2d[:, 1], c=tsne_labels_col[tsne_idx],
               cmap="tab10", s=3, alpha=0.6)
    ax.set_title(f"t-SNE faiss KMeans debiased (k={args.k})")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "tsne_kmeans.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved tsne_kmeans.png")

    vis_size = min(args.vis_images, n_images)
    vis_local = np.linspace(0, n_images - 1, vis_size, dtype=int)
    vis_global = selected_idx[vis_local]
    vis_segs = np.array(all_labels[vis_local])

    display_tensors = None
    if args.parquet_dir:
        display_tensors = load_display_images(args.parquet_dir, vis_global)

    print("\nSaving segmentation grids ...")
    save_seg_grid(display_tensors, vis_segs, patch_grid, args.k,
                  f"DINOv2 {patch_grid}x{patch_grid} + faiss KMeans debiased (k={args.k})",
                  args.output_dir, "k-means")

    print("Saving pseudo masks ...")
    save_pseudo_masks(vis_segs, patch_grid, args.k, args.output_dir)

    print(f"\nDone. Results -> {args.output_dir}")
    print(f"  Silhouette: {sil:.4f}  |  k={args.k}  |  labels assigned to all {n_images} images")


if __name__ == "__main__":
    main()
