# predict_deeplabv3.py
# Loads trained DeepLabV3+ checkpoint and produces lots of side-by-side
# visualizations: image | pseudo-label | DeepLabV3 prediction.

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
import segmentation_models_pytorch as smp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["background", "bedrock", "big_rock", "sand", "soil"]
CLASS_COLORS = [
    [0.2, 0.2, 0.2],
    [0.8, 0.4, 0.2],
    [0.6, 0.6, 0.6],
    [0.9, 0.85, 0.5],
    [0.5, 0.3, 0.1],
]


def colorize_mask(mask, num_classes=5):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to best_model.pth from train_segmentation.py")
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--labels_path", required=True,
                        help="Path to pseudo-label numpy file")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--per_page", type=int, default=10)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--num_classes", type=int, default=5)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # build model and load checkpoint
    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=args.num_classes,
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {args.checkpoint}")

    # load data
    parquet_files = get_parquet_files(args.parquet_dir)
    dataset = BaseProdDataset(parquet_files, image_col="color")
    labels = np.load(args.labels_path)
    print(f"Dataset: {len(dataset)} images, labels: {labels.shape}")

    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Resize((args.image_size, args.image_size), antialias=True),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                      for c in range(args.num_classes)]

    # evenly-spaced indices across the full dataset
    sample_indices = np.linspace(args.start_idx, len(dataset) - 1, args.n_images, dtype=int).tolist()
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
            # original image
            item = dataset[img_idx]
            img = item[0] if isinstance(item, (list, tuple)) else item
            img_tensor = transform(img).unsqueeze(0).to(device)
            img_display = np.array(img.resize((args.image_size, args.image_size))) / 255.0

            # pseudo label (upsample if needed)
            mask = labels[img_idx]
            if mask.shape[0] != args.image_size:
                mask = np.array(Image.fromarray(mask.astype(np.uint8)).resize(
                    (args.image_size, args.image_size), Image.NEAREST))

            # DeepLabV3 prediction
            with torch.no_grad():
                logits = model(img_tensor)
                pred = logits.argmax(dim=1).squeeze().cpu().numpy()

            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title(f"Image #{img_idx}", fontsize=8)
            axes[i, 0].axis("off")

            axes[i, 1].imshow(colorize_mask(mask, args.num_classes))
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

    print(f"\nDone — {n_pages} pages saved to {args.output_dir}")


if __name__ == "__main__":
    main()
