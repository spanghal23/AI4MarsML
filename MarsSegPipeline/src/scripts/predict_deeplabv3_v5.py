# predict_deeplabv3_v5.py
# Visualize predictions from the v5 DeepLabV3 (torchvision version).
# Produces evenly-spaced grids of: image | pseudo-label | prediction.

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torchvision.transforms.v2 as transforms
from PIL import Image
from tqdm import tqdm
from torchvision.models.segmentation import deeplabv3_resnet50

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# after remap: 0=bedrock, 1=big_rock, 2=sand, 3=soil (ignore_index=0 in original becomes skipped)
CLASS_NAMES = ["bedrock", "big_rock", "sand", "soil"]
CLASS_COLORS = [
    [0.8, 0.4, 0.2],
    [0.6, 0.6, 0.6],
    [0.9, 0.85, 0.5],
    [0.5, 0.3, 0.1],
]


def colorize_mask(mask, num_classes=4):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--labels_path", required=True,
                        help="Original 1-based pseudo labels (will be shown with same +1 offset for viz)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_images", type=int, default=200)
    parser.add_argument("--per_page", type=int, default=5)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--num_classes", type=int, default=4)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # build model matching v5 architecture
    model = deeplabv3_resnet50(weights=None, aux_loss=True)
    model.classifier[-1] = torch.nn.Conv2d(256, args.num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[-1] = torch.nn.Conv2d(256, args.num_classes, kernel_size=1)
    model = model.to(device)

    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {args.checkpoint}")

    parquet_files = get_parquet_files(args.parquet_dir)
    dataset = BaseProdDataset(parquet_files, image_col="color")
    labels = np.load(args.labels_path)
    print(f"Dataset: {len(dataset)}, labels: {labels.shape}")

    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Resize((args.image_size, args.image_size), antialias=True),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                      for c in range(args.num_classes)]

    sample_indices = np.linspace(args.start_idx, len(dataset) - 1,
                                 args.n_images, dtype=int).tolist()
    n_pages = (args.n_images + args.per_page - 1) // args.per_page

    for page in tqdm(range(n_pages), desc="Generating pages"):
        page_start = page * args.per_page
        page_end = min(page_start + args.per_page, len(sample_indices))
        n = page_end - page_start
        if n <= 0:
            break

        fig, axes = plt.subplots(n, 3, figsize=(14, 3.5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        for i, img_idx in enumerate(sample_indices[page_start:page_end]):
            item = dataset[img_idx]
            img = item[0] if isinstance(item, (list, tuple)) else item
            img_tensor = transform(img).unsqueeze(0).to(device)
            img_display = np.array(img.resize((args.image_size, args.image_size))) / 255.0

            # pseudo label (still 1-based; remap to 0-based for display)
            mask_raw = labels[img_idx]
            mask = mask_raw.copy().astype(np.int16)
            mask[mask > 0] -= 1  # shift 1-4 → 0-3
            mask[mask_raw == 0] = -1  # mark ignored as -1
            if mask.shape[0] != args.image_size:
                mask_vis = np.array(Image.fromarray(
                    np.where(mask == -1, 255, mask).astype(np.uint8)
                ).resize((args.image_size, args.image_size), Image.NEAREST))
            else:
                mask_vis = np.where(mask == -1, 255, mask).astype(np.uint8)

            # prediction
            with torch.no_grad():
                out = model(img_tensor)
                logits = out["out"] if isinstance(out, dict) else out
                pred = logits.argmax(dim=1).squeeze().cpu().numpy()

            mask_rgb = colorize_mask(np.where(mask_vis == 255, 0, mask_vis), args.num_classes)
            mask_rgb[mask_vis == 255] = [0.1, 0.1, 0.1]  # dark gray for background

            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title(f"Image #{img_idx}", fontsize=8)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(mask_rgb)
            axes[i, 1].set_title("Pseudo-label")
            axes[i, 1].axis("off")

            axes[i, 2].imshow(colorize_mask(pred, args.num_classes))
            axes[i, 2].set_title("DeepLabV3 Prediction")
            axes[i, 2].axis("off")

        if page == 0:
            axes[0, 0].set_title("Image", fontweight="bold")
            axes[0, 1].set_title("Pseudo-label", fontweight="bold")
            axes[0, 2].set_title("DeepLabV3 Prediction", fontweight="bold")

        fig.legend(handles=legend_patches, loc="lower center",
                   ncol=args.num_classes, fontsize=9)
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.04)
        out_path = Path(args.output_dir) / f"predictions_{page+1:03d}.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close()

    print(f"Done — {n_pages} pages saved to {args.output_dir}")


if __name__ == "__main__":
    main()
