"""
Clustering comparison — K-Means vs Spectral Clustering

Loads DINOv2 patch features, runs both methods with k=4, and saves
segmentation maps, t-SNE, and pseudo masks to results/clustering_comparison/.

Usage:
    python src/scripts/clustering_comparison.py
    python src/scripts/clustering_comparison.py --num_images 20 --k 4
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision.transforms.v2 as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import load_image, mean, std

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "data" / ".hf_cache"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
torch.hub.set_dir(str(PROJECT_ROOT / "data" / ".torch_hub"))

PATCH_GRID = 16


EXTRACT_TRANSFORM = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=mean, std=std),
])

DISPLAY_TRANSFORM = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Resize((224, 224), antialias=True),
])


def load_subset(num_images, cache_dir, seed):
    from datasets import load_dataset
    print("Loading dataset ...")
    ds = load_dataset("hassanjbara/BASEPROD", cache_dir=cache_dir, split="train")
    ds = ds.shuffle(seed=seed).select(range(min(num_images, len(ds))))
    images = [load_image(row["color"]) for row in ds]
    print(f"Loaded {len(images)} images")
    return images


def extract_features(images, device):
    backbone = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", pretrained=True
    ).to(device)
    backbone.eval()

    tensors = [EXTRACT_TRANSFORM(img) for img in images]
    display_tensors = [DISPLAY_TRANSFORM(img) for img in images]

    all_patches = []
    for i in tqdm(range(0, len(tensors), 16), desc="Extracting features"):
        batch = torch.stack(tensors[i:i+16]).to(device)
        with torch.no_grad():
            patches = backbone.forward_features(batch)["x_norm_patchtokens"]
        all_patches.append(patches.cpu().numpy())

    return np.concatenate(all_patches, axis=0), display_tensors


def upsample(seg_map, size=(224, 224)):
    img = PILImage.fromarray(seg_map.astype(np.uint8))
    return np.array(img.resize(size, resample=PILImage.NEAREST))


def save_seg_grid(display_tensors, seg_maps, k, method_name, output_dir, n_per_fig=5):
    n = len(display_tensors)
    for batch_idx, start in enumerate(range(0, n, n_per_fig)):
        end = min(start + n_per_fig, n)
        cols = end - start
        fig, axes = plt.subplots(2, cols, figsize=(3.5 * cols, 7))
        if cols == 1:
            axes = axes[:, np.newaxis]
        for i in range(cols):
            img_np = display_tensors[start + i].permute(1, 2, 0).numpy()
            axes[0, i].imshow(img_np)
            axes[0, i].set_title(f"Image {start + i}")
            axes[0, i].axis("off")
            axes[1, i].imshow(seg_maps[start + i], cmap="tab10",
                              interpolation="nearest", vmin=0, vmax=k-1)
            axes[1, i].set_title(f"{method_name} (k={k})")
            axes[1, i].axis("off")
        plt.suptitle(f"DINOv2 + {method_name}  (k={k})", fontsize=13)
        plt.tight_layout()
        fname = f"{method_name.lower().replace(' ', '_')}_{batch_idx+1:03d}.png"
        plt.savefig(Path(output_dir) / fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {fname}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_images", type=int, default=20)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n_neighbors", type=int, default=30)
    parser.add_argument("--cache_dir", type=str, default=str(PROJECT_ROOT / "data" / "BASEPROD"))
    parser.add_argument("--output_dir", type=str, default=str(PROJECT_ROOT / "results" / "clustering_comparison"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # load + extract
    images = load_subset(args.num_images, args.cache_dir, args.seed)
    patch_features, display_tensors = extract_features(images, device)
    print(f"Patch features: {patch_features.shape}")

    n_images = patch_features.shape[0]
    X_flat = patch_features.reshape(-1, patch_features.shape[-1])

    # --- K-Means ---
    print("\nRunning K-Means ...")
    km = KMeans(n_clusters=args.k, random_state=args.seed, n_init=10)
    km_labels = km.fit_predict(X_flat)
    km_sil = silhouette_score(X_flat, km_labels, sample_size=min(10000, len(X_flat)), random_state=args.seed)
    km_seg = km_labels.reshape(n_images, PATCH_GRID, PATCH_GRID)
    print(f"K-Means  inertia={km.inertia_:,.0f}  silhouette={km_sil:.4f}")

    # --- Spectral ---
    print("\nRunning Spectral Clustering ...")
    n_neighbors = min(args.n_neighbors, len(X_flat) - 1)
    sc = SpectralClustering(
        n_clusters=args.k, n_components=args.k,
        affinity="nearest_neighbors", n_neighbors=n_neighbors,
        random_state=args.seed, n_jobs=-1,
    )
    sc_labels = sc.fit_predict(X_flat)
    sc_sil = silhouette_score(X_flat, sc_labels, sample_size=min(10000, len(X_flat)), random_state=args.seed)
    sc_seg = sc_labels.reshape(n_images, PATCH_GRID, PATCH_GRID)
    print(f"Spectral  silhouette={sc_sil:.4f}")

    # --- comparison table ---
    print(f"\n{'Method':<22} {'k':<6} {'Silhouette'}")
    print("-" * 40)
    print(f"{'K-Means':<22} {args.k:<6} {km_sil:.4f}")
    print(f"{'Spectral Clustering':<22} {args.k:<6} {sc_sil:.4f}")

    # --- segmentation grids ---
    print("\nSaving segmentation maps ...")
    save_seg_grid(display_tensors, km_seg, args.k, "K-Means", args.output_dir)
    save_seg_grid(display_tensors, sc_seg, args.k, "Spectral Clustering", args.output_dir)

    # --- t-SNE ---
    print("\nRunning t-SNE ...")
    max_tsne = 3000
    idx = np.random.default_rng(args.seed).choice(len(X_flat), size=min(max_tsne, len(X_flat)), replace=False)
    X_2d = TSNE(n_components=2, random_state=args.seed, perplexity=30).fit_transform(X_flat[idx])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(X_2d[:, 0], X_2d[:, 1], c=km_labels[idx], cmap="tab10", s=3, alpha=0.6)
    ax1.set_title("t-SNE — K-Means")
    ax1.axis("off")
    ax2.scatter(X_2d[:, 0], X_2d[:, 1], c=sc_labels[idx], cmap="tab10", s=3, alpha=0.6)
    ax2.set_title("t-SNE — Spectral Clustering")
    ax2.axis("off")
    plt.suptitle(f"t-SNE of DINOv2 patch features  (k={args.k})", fontsize=13)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "tsne_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved tsne_comparison.png")

    # --- pseudo masks ---
    print("Saving pseudo masks ...")
    n_show = min(5, n_images)
    fig, axes = plt.subplots(2, n_show, figsize=(3.5 * n_show, 7))
    for i in range(n_show):
        axes[0, i].imshow(sc_seg[i], cmap="tab10", interpolation="nearest", vmin=0, vmax=args.k-1)
        axes[0, i].set_title("16x16 patch map")
        axes[0, i].axis("off")
        axes[1, i].imshow(upsample(sc_seg[i]), cmap="tab10", interpolation="nearest", vmin=0, vmax=args.k-1)
        axes[1, i].set_title("224x224 pseudo mask")
        axes[1, i].axis("off")
    plt.suptitle(f"Spectral Clustering — Pseudo Masks (k={args.k})", fontsize=13)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "pseudo_masks.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved pseudo_masks.png")

    print("\nDone. Results in:", args.output_dir)


if __name__ == "__main__":
    main()
