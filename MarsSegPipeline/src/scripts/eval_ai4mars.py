# eval_ai4mars.py
# Evaluate trained DeepLabV3 (v5/v6) on AI4Mars test set.
#
# Loads images + ground-truth masks from a Hugging Face parquet shard,
# remaps AI4Mars class IDs to our model's class space, runs inference,
# and reports per-class IoU + mIoU + pixel accuracy via a global
# confusion matrix. Saves visualizations.
#
# Class mapping (AI4Mars → our v5/v6 model):
#   0 (soil)      -> 3
#   1 (bedrock)   -> 0
#   2 (sand)      -> 2
#   3 (big rock)  -> 1
#   255 (NULL)    -> ignored

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2 as transforms
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import pyarrow.parquet as pq
from torchvision.models.segmentation import deeplabv3_resnet50

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Our model's class order (after v5/v6 remap)
CLASS_NAMES = ["bedrock", "big_rock", "sand", "soil"]
CLASS_COLORS = [
    [0.8, 0.4, 0.2],   # bedrock — orange/brown
    [0.6, 0.6, 0.6],   # big rock — gray
    [0.9, 0.85, 0.5],  # sand — yellow
    [0.5, 0.3, 0.1],   # soil — dark brown
]
MASK_OVERLAY_COLORS = {
    "rover_mask": [1.0, 0.0, 0.0],   # red
    "range_mask": [1.0, 0.41, 0.71],  # pink
}
IGNORE_INDEX = 255
IGNORE_LABEL_NAME = "unlabeled_ignored"
IGNORE_COLOR = [0.05, 0.05, 0.05]

# AI4Mars label value -> our model class id
AI4MARS_TO_OURS = {
    0: 3,   # soil
    1: 0,   # bedrock
    2: 2,   # sand
    3: 1,   # big rock
}


def remap_ai4mars_mask(mask_arr):
    """Remap AI4Mars label IDs to our model's class IDs. Keeps 255 as-is."""
    out = np.full_like(mask_arr, IGNORE_INDEX, dtype=np.uint8)
    for ai_val, our_val in AI4MARS_TO_OURS.items():
        out[mask_arr == ai_val] = our_val
    return out


def colorize_mask(mask, num_classes=4):
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(num_classes):
        rgb[mask == c] = CLASS_COLORS[c]
    rgb[mask == IGNORE_INDEX] = IGNORE_COLOR
    return rgb


def apply_gt_mask_overlays(gt_rgb, rover_mask=None, range_mask=None):
    """Overlay special ignored regions on top of GT visualization."""
    out = gt_rgb.copy()
    if range_mask is not None:
        out[range_mask] = MASK_OVERLAY_COLORS["range_mask"]
    if rover_mask is not None:
        out[rover_mask] = MASK_OVERLAY_COLORS["rover_mask"]
    return out


def grayscale_to_rgb(pil_img):
    """Convert a single-channel PIL image into a 3-channel RGB by stacking."""
    if pil_img.mode != "RGB":
        return pil_img.convert("RGB")
    return pil_img


def decode_binary_mask(mask_struct, image_size):
    """Decode parquet image struct to boolean mask resized to eval size."""
    if mask_struct is None:
        return None
    if isinstance(mask_struct, dict):
        mask_bytes = mask_struct.get("bytes")
    else:
        mask_bytes = mask_struct.as_py().get("bytes")
    if not mask_bytes:
        return None
    mask_pil = Image.open(io.BytesIO(mask_bytes)).convert("L")
    mask_resized = mask_pil.resize((image_size, image_size), Image.NEAREST)
    return np.array(mask_resized) > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to v5/v6 best_model.pth")
    parser.add_argument("--parquet_path", required=True, help="AI4Mars test parquet shard")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--num_visualize", type=int, default=20,
                        help="How many image-prediction grids to save")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap number of evaluation images for testing")
    parser.add_argument("--ignore_rover_mask", action=argparse.BooleanOptionalAction,
                        default=True, help="Ignore rover mask pixels during evaluation")
    parser.add_argument("--ignore_range_mask", action=argparse.BooleanOptionalAction,
                        default=False, help="Ignore range mask pixels during evaluation")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    # build model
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
    print(f"Loaded checkpoint: {args.checkpoint}")

    transform = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Resize((args.image_size, args.image_size), antialias=True),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    # global confusion matrix (rows = ground truth, cols = pred)
    confusion = np.zeros((args.num_classes, args.num_classes), dtype=np.int64)
    total_pixels_evaluated = 0
    total_pixels_ignored = 0
    rover_pixels_ignored = 0
    range_pixels_ignored = 0

    pf = pq.ParquetFile(args.parquet_path)
    available_cols = set(pf.schema_arrow.names)
    columns = ["image", "label_mask"]
    if "rover_mask" in available_cols:
        columns.append("rover_mask")
    if "range_mask" in available_cols:
        columns.append("range_mask")
    n_total = pf.metadata.num_rows
    n_eval = min(n_total, args.limit) if args.limit else n_total
    print(f"Evaluating {n_eval} of {n_total} test images")

    visualization_indices = set(np.linspace(0, n_eval - 1, args.num_visualize,
                                             dtype=int).tolist())
    saved_visuals = []
    use_rover_overlay = args.ignore_rover_mask and "rover_mask" in available_cols
    use_range_overlay = args.ignore_range_mask and "range_mask" in available_cols

    rows_seen = 0
    with torch.no_grad():
        for rg in range(pf.metadata.num_row_groups):
            if rows_seen >= n_eval:
                break
            table = pf.read_row_group(rg, columns=columns)
            for i in range(len(table)):
                if rows_seen >= n_eval:
                    break

                img_bytes = table["image"][i].as_py()["bytes"]
                mask_bytes = table["label_mask"][i].as_py()["bytes"]

                img_pil = Image.open(io.BytesIO(img_bytes))
                img_pil = grayscale_to_rgb(img_pil)
                mask_pil = Image.open(io.BytesIO(mask_bytes))

                # ground truth mask: resize to model output size, remap classes
                mask_resized = mask_pil.resize(
                    (args.image_size, args.image_size), Image.NEAREST)
                gt = remap_ai4mars_mask(np.array(mask_resized))
                rover_ignore = None
                range_ignore = None

                # Exclude rover/range regions from evaluation by forcing IGNORE_INDEX.
                if args.ignore_rover_mask and "rover_mask" in table.column_names:
                    rover_ignore = decode_binary_mask(table["rover_mask"][i], args.image_size)
                    if rover_ignore is not None:
                        rover_pixels_ignored += int(rover_ignore.sum())
                        gt[rover_ignore] = IGNORE_INDEX
                if args.ignore_range_mask and "range_mask" in table.column_names:
                    range_ignore = decode_binary_mask(table["range_mask"][i], args.image_size)
                    if range_ignore is not None:
                        range_pixels_ignored += int(range_ignore.sum())
                        gt[range_ignore] = IGNORE_INDEX

                # model prediction
                img_tensor = transform(img_pil).unsqueeze(0).to(device)
                out = model(img_tensor)
                logits = out["out"] if isinstance(out, dict) else out
                pred = logits.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)

                # update confusion matrix (skip 255)
                valid = gt != IGNORE_INDEX
                gt_v = gt[valid]
                pr_v = pred[valid]
                # vectorized confusion update
                idx = gt_v.astype(np.int64) * args.num_classes + pr_v.astype(np.int64)
                bc = np.bincount(idx, minlength=args.num_classes ** 2)
                confusion += bc.reshape(args.num_classes, args.num_classes)

                total_pixels_evaluated += valid.sum()
                total_pixels_ignored += (~valid).sum()

                if rows_seen in visualization_indices and len(saved_visuals) < args.num_visualize:
                    img_display = np.array(
                        img_pil.resize((args.image_size, args.image_size))) / 255.0
                    saved_visuals.append((img_display, gt, pred, rows_seen, rover_ignore, range_ignore))

                rows_seen += 1
                if rows_seen % 25 == 0:
                    print(f"  {rows_seen}/{n_eval}", flush=True)

    # compute metrics
    print(f"\nEvaluated {total_pixels_evaluated:,} valid pixels "
          f"({total_pixels_ignored:,} ignored as 255)")
    if args.ignore_rover_mask:
        print(f"Rover-mask ignored pixels: {rover_pixels_ignored:,}")
    if args.ignore_range_mask:
        print(f"Range-mask ignored pixels: {range_pixels_ignored:,}")

    print("\nConfusion matrix (rows=GT, cols=Pred):")
    header = " " * 12 + " ".join(f"{n:>10s}" for n in CLASS_NAMES[:args.num_classes])
    print(header)
    for i in range(args.num_classes):
        row = " ".join(f"{confusion[i, j]:>10,d}" for j in range(args.num_classes))
        print(f"  {CLASS_NAMES[i]:>9s} {row}")

    # per-class IoU
    print("\nPer-class IoU:")
    iou_per_class = {}
    for c in range(args.num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou = tp / denom
            iou_per_class[CLASS_NAMES[c]] = float(iou)
            print(f"  {CLASS_NAMES[c]:10s}: IoU={iou:.4f}  "
                  f"(TP={tp:,}  FP={fp:,}  FN={fn:,})")
        else:
            print(f"  {CLASS_NAMES[c]:10s}: no GT pixels")

    miou = float(np.mean(list(iou_per_class.values()))) if iou_per_class else 0.0
    print(f"  {'mIoU':10s}: {miou:.4f}")

    pixel_acc = float(np.trace(confusion)) / max(int(confusion.sum()), 1)
    print(f"  {'PixelAcc':10s}: {pixel_acc:.4f}")

    # save metrics
    import json
    summary = {
        "checkpoint": args.checkpoint,
        "parquet": args.parquet_path,
        "n_images": rows_seen,
        "image_size": args.image_size,
        "ignore_rover_mask": args.ignore_rover_mask,
        "ignore_range_mask": args.ignore_range_mask,
        "pixels_evaluated": int(total_pixels_evaluated),
        "pixels_ignored": int(total_pixels_ignored),
        "rover_pixels_ignored": int(rover_pixels_ignored),
        "range_pixels_ignored": int(range_pixels_ignored),
        "per_class_iou": iou_per_class,
        "mIoU": miou,
        "pixel_accuracy": pixel_acc,
        "confusion_matrix": confusion.tolist(),
        "class_names": CLASS_NAMES[:args.num_classes],
    }
    with open(Path(args.output_dir) / "ai4mars_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {args.output_dir}/ai4mars_eval_summary.json")

    # confusion matrix plot
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_norm = confusion.astype(float) / confusion.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(args.num_classes))
    ax.set_yticks(range(args.num_classes))
    ax.set_xticklabels(CLASS_NAMES[:args.num_classes], rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES[:args.num_classes])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth (AI4Mars)")
    ax.set_title(f"AI4Mars — mIoU={miou:.4f}, PixelAcc={pixel_acc:.4f}")
    for i in range(args.num_classes):
        for j in range(args.num_classes):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.2f}",
                    ha="center", va="center", color=color, fontsize=10)
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "ai4mars_confusion_matrix.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    # sample predictions grid
    if saved_visuals:
        per_page = 5
        n_pages = (len(saved_visuals) + per_page - 1) // per_page
        legend_patches = [mpatches.Patch(color=CLASS_COLORS[c], label=CLASS_NAMES[c])
                          for c in range(args.num_classes)]
        if total_pixels_ignored > 0:
            legend_patches.append(
                mpatches.Patch(color=IGNORE_COLOR, label=IGNORE_LABEL_NAME)
            )
        if use_rover_overlay:
            legend_patches.append(
                mpatches.Patch(color=MASK_OVERLAY_COLORS["rover_mask"], label="rover_mask")
            )
        if use_range_overlay:
            legend_patches.append(
                mpatches.Patch(color=MASK_OVERLAY_COLORS["range_mask"], label="range_mask")
            )
        for page in range(n_pages):
            chunk = saved_visuals[page * per_page:(page + 1) * per_page]
            n = len(chunk)
            fig, axes = plt.subplots(n, 3, figsize=(14, 3.5 * n))
            if n == 1:
                axes = axes[np.newaxis, :]
            for i, (img, gt, pred, idx, rover_mask, range_mask) in enumerate(chunk):
                axes[i, 0].imshow(img)
                axes[i, 0].set_title(f"AI4Mars #{idx}", fontsize=8)
                axes[i, 0].axis("off")

                gt_vis = colorize_mask(gt, args.num_classes)
                if use_rover_overlay or use_range_overlay:
                    gt_vis = apply_gt_mask_overlays(
                        gt_vis,
                        rover_mask if use_rover_overlay else None,
                        range_mask if use_range_overlay else None,
                    )
                axes[i, 1].imshow(gt_vis)
                axes[i, 1].set_title("Ground Truth (AI4Mars)")
                axes[i, 1].axis("off")

                # Prediction display excludes ignored GT regions (rover/range/unlabeled)
                # so visualization matches the metric computation domain.
                pred_vis = pred.copy()
                pred_vis[gt == IGNORE_INDEX] = IGNORE_INDEX
                axes[i, 2].imshow(colorize_mask(pred_vis, args.num_classes))
                axes[i, 2].set_title("DeepLabV3 Prediction")
                axes[i, 2].axis("off")

            if page == 0:
                axes[0, 0].set_title("Mars Image", fontweight="bold")
                axes[0, 1].set_title("Ground Truth", fontweight="bold")
                axes[0, 2].set_title("DeepLabV3 Prediction", fontweight="bold")

            fig.legend(handles=legend_patches, loc="lower center",
                       ncol=len(legend_patches), fontsize=10)
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.04)
            out_path = Path(args.output_dir) / f"ai4mars_predictions_{page+1:03d}.png"
            plt.savefig(out_path, dpi=120, bbox_inches="tight")
            plt.close()
        print(f"Saved {n_pages} prediction grid pages")


if __name__ == "__main__":
    main()
