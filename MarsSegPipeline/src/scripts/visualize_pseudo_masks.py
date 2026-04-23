# visualize_pseudo_masks.py
# Visualizes classifier pseudo masks overlaid on original BASEPROD images.
# Takes the 16x16 patch labels, upsamples them, and shows:
#   Row 1: original image
#   Row 2: pseudo mask (colorized)
#   Row 3: overlay (image + mask blended)

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files

CLASS_NAMES = ["background", "bedrock", "big_rock", "sand", "soil"]
CLASS_COLORS = [
    [0.2, 0.2, 0.2],   # background
    [0.8, 0.4, 0.2],   # bedrock — brown
    [0.6, 0.6, 0.6],   # big rock — gray
    [0.9, 0.85, 0.5],  # sand — yellow
    [0.5, 0.3, 0.1],   # soil — dark brown
]


def colorize_mask(mask, num_classes=5):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_path", required=True,
                        help="Path to all_labels.npy (N, 16, 16)")
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--per_page", type=int, default=10)
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Starting image index (for browsing different sections)")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--num_classes", type=int, default=5)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # load labels
    labels = np.load(args.labels_path)  # (N, 16, 16) uint8
    print(f"Labels shape: {labels.shape}")

    # load dataset for original images
    parquet_files = get_parquet_files(args.parquet_dir)
    dataset = BaseProdDataset(parquet_files, image_col="color",
                              limit=args.start_idx + args.n_images)
    print(f"Dataset: {len(dataset)} images")

    # build legend
    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                      for c in range(1, args.num_classes)]  # skip background

    n_pages = (args.n_images + args.per_page - 1) // args.per_page

    for page in range(n_pages):
        start = args.start_idx + page * args.per_page
        end = min(start + args.per_page, args.start_idx + args.n_images, len(dataset))
        n = end - start
        if n <= 0:
            break

        fig, axes = plt.subplots(n, 3, figsize=(14, 3.5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        for i, img_idx in enumerate(range(start, end)):
            # get original image
            item = dataset[img_idx]
            img = item[0] if isinstance(item, (list, tuple)) else item
            if isinstance(img, Image.Image):
                img_np = np.array(img.resize((224, 224))) / 255.0
            else:
                img_np = np.array(img) / 255.0 if np.array(img).max() > 1 else np.array(img)

            # get mask and upsample from 16x16 to 224x224
            mask_small = labels[img_idx]  # (16, 16)
            mask_up = np.array(
                Image.fromarray(mask_small.astype(np.uint8)).resize(
                    (224, 224), Image.NEAREST)
            )
            mask_rgb = colorize_mask(mask_up, args.num_classes)

            # overlay
            overlay = img_np * (1 - args.alpha) + mask_rgb * args.alpha

            axes[i, 0].imshow(img_np)
            axes[i, 0].set_title(f"Image #{img_idx}", fontsize=8)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask_rgb)
            axes[i, 1].set_title("Pseudo Mask")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(np.clip(overlay, 0, 1))
            axes[i, 2].set_title("Overlay")
            axes[i, 2].axis("off")

        if page == 0:
            axes[0, 0].set_title("Image", fontweight="bold")
            axes[0, 1].set_title("Pseudo Mask", fontweight="bold")
            axes[0, 2].set_title("Overlay", fontweight="bold")

        fig.legend(handles=legend_patches, loc="lower center",
                   ncol=args.num_classes - 1, fontsize=9)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.04)

        out_path = Path(args.output_dir) / f"pseudo_masks_{page+1:03d}.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path} (images {start}-{end-1})")

    print(f"\nDone — {n_pages} pages saved to {args.output_dir}")


if __name__ == "__main__":
    main()
