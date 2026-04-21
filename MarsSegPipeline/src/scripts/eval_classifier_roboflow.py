# eval_classifier_roboflow.py
# Evaluates the trained classifier on Roboflow-labeled data and produces:
#   1. Side-by-side visualizations (image | ground truth | prediction)
#   2. Per-class IoU breakdown
#   3. Confusion matrix
#   4. Summary statistics

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as transforms
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.scripts.learnFeatures import Classifier

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["background", "bedrock", "big_rock", "sand", "soil"]
CLASS_COLORS = [
    [0.2, 0.2, 0.2],   # background — dark gray
    [0.8, 0.4, 0.2],   # bedrock — brown
    [0.6, 0.6, 0.6],   # big rock — gray
    [0.9, 0.85, 0.5],  # sand — yellow
    [0.5, 0.3, 0.1],   # soil — dark brown
]

def build_transform(image_size=224):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def colorize_mask(mask, num_classes=5):
    """Convert class-index mask to RGB for visualization."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    return rgb


def compute_per_class_iou(preds, labels, num_classes=5):
    """Compute IoU for each class (skip background=0)."""
    ious = {}
    for c in range(1, num_classes):  # skip background
        pred_c = (preds == c)
        label_c = (labels == c)
        intersection = (pred_c & label_c).sum()
        union = (pred_c | label_c).sum()
        if union > 0:
            ious[CLASS_NAMES[c]] = intersection / union
    return ious


def compute_confusion_matrix(preds, labels, num_classes=5):
    """Row = ground truth, Col = predicted."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for gt in range(num_classes):
        for pr in range(num_classes):
            cm[gt, pr] = ((labels == gt) & (preds == pr)).sum()
    return cm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to best_classifier.pth")
    parser.add_argument("--data_dir", required=True,
                        help="Directory with images/ and masks/ subdirs")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--image_size", type=int, default=224,
                        help="Input image size (must match training)")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # load model
    model = Classifier(indim=384, outdim=args.num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {args.checkpoint}")

    # find all images
    image_dir = Path(args.data_dir) / "images"
    mask_dir = Path(args.data_dir) / "masks"
    samples = sorted([
        f.stem for f in image_dir.glob("*.png")
        if (mask_dir / f.name).exists()
    ])
    print(f"Evaluating on {len(samples)} images")

    all_preds = []
    all_labels = []
    vis_data = []  # store (image, gt_mask, pred_mask) for visualization

    with torch.no_grad():
        for stem in samples:
            # load image
            img = Image.open(image_dir / f"{stem}.png").convert("RGB")
            img_np = np.array(img.resize((args.image_size, args.image_size))) / 255.0
            img_tensor = build_transform(args.image_size)(img).unsqueeze(0).to(device)

            # load ground truth mask
            mask = np.array(Image.open(mask_dir / f"{stem}.png"))
            patch_grid = args.image_size // 14
            mask_small = np.array(
                Image.fromarray(mask).resize((patch_grid, patch_grid), Image.NEAREST)
            )

            # predict
            logits = model(img_tensor)  # (1, 256, num_classes)
            logits_2d = logits.view(1, patch_grid, patch_grid, -1)
            pred = logits_2d.argmax(dim=-1).squeeze(0).cpu().numpy()

            all_preds.append(pred.flatten())
            all_labels.append(mask_small.flatten())
            vis_data.append((img_np, mask_small, pred, stem))

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    # per-class IoU
    ious = compute_per_class_iou(all_preds, all_labels, args.num_classes)
    print("\nPer-class IoU:")
    for name, iou in ious.items():
        print(f"  {name:12s}: {iou:.4f}")
    miou = np.mean(list(ious.values()))
    print(f"  {'mIoU':12s}: {miou:.4f}")

    # pixel accuracy
    acc = (all_preds == all_labels).mean()
    print(f"  {'Pixel Acc':12s}: {acc:.4f}")

    # confusion matrix
    cm = compute_confusion_matrix(all_preds, all_labels, args.num_classes)

    fig, ax = plt.subplots(figsize=(8, 6))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(args.num_classes))
    ax.set_yticks(range(args.num_classes))
    ax.set_xticklabels(CLASS_NAMES[:args.num_classes], rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES[:args.num_classes])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(f"Confusion Matrix (mIoU={miou:.4f}, Acc={acc:.4f})")
    # annotate cells
    for i in range(args.num_classes):
        for j in range(args.num_classes):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i,j]:.2f}\n({cm[i,j]})",
                    ha="center", va="center", color=color, fontsize=8)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "confusion_matrix.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved confusion_matrix.png")

    # side-by-side visualizations (5 per page)
    per_page = 5
    n_pages = (len(vis_data) + per_page - 1) // per_page

    # build legend
    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                      for c in range(args.num_classes)]

    for page in range(n_pages):
        batch = vis_data[page * per_page:(page + 1) * per_page]
        n = len(batch)
        fig, axes = plt.subplots(n, 3, figsize=(12, 3.5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        for i, (img_np, gt, pred, stem) in enumerate(batch):
            axes[i, 0].imshow(img_np)
            axes[i, 0].set_title(stem, fontsize=8)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(colorize_mask(gt, args.num_classes))
            axes[i, 1].set_title("Ground Truth")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(colorize_mask(pred, args.num_classes))
            axes[i, 2].set_title("Prediction")
            axes[i, 2].axis("off")

        # add column headers for first row
        if page == 0:
            axes[0, 0].set_title("Image", fontweight="bold")
            axes[0, 1].set_title("Ground Truth", fontweight="bold")
            axes[0, 2].set_title("Prediction", fontweight="bold")

        fig.legend(handles=legend_patches, loc="lower center",
                   ncol=args.num_classes, fontsize=9)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.06)
        plt.savefig(Path(args.output_dir) / f"predictions_{page+1:03d}.png",
                    dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved {n_pages} prediction pages")

    # save summary
    summary = {
        "num_images": len(vis_data),
        "pixel_accuracy": float(acc),
        "mIoU": float(miou),
        "per_class_iou": {k: float(v) for k, v in ious.items()},
    }
    import json
    with open(Path(args.output_dir) / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved eval_summary.json")


if __name__ == "__main__":
    main()
