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

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None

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


def get_eval_class_names(num_classes):
    if num_classes <= len(CLASS_NAMES):
        return CLASS_NAMES[:num_classes]
    return CLASS_NAMES + [f"class_{i}" for i in range(len(CLASS_NAMES), num_classes)]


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
        rgb[mask == c] = CLASS_COLORS[c % len(CLASS_COLORS)]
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


def unwrap_state_dict(loaded_obj):
    if isinstance(loaded_obj, dict) and "model_state" in loaded_obj:
        return loaded_obj["model_state"]
    return loaded_obj


def infer_checkpoint_family(state_dict):
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint payload is not a state_dict-like mapping")

    keys = list(state_dict.keys())
    is_smp = any(k.startswith("encoder.") for k in keys) and any(k.startswith("decoder.") for k in keys)
    is_torchvision = any(k.startswith("backbone.") for k in keys) and any(k.startswith("classifier.") for k in keys)

    if is_smp:
        return "smp-v4"
    if is_torchvision:
        return "torchvision-v5"

    raise ValueError(
        "Unable to infer checkpoint family from state_dict keys. "
        f"First keys: {keys[:8]}"
    )


def build_and_load_model(checkpoint_path, num_classes, device):
    loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = unwrap_state_dict(loaded)
    ckpt_family = infer_checkpoint_family(state)

    if ckpt_family == "torchvision-v5":
        if "classifier.4.weight" not in state:
            raise ValueError("Could not infer output classes from torchvision checkpoint")
        model_num_classes = int(state["classifier.4.weight"].shape[0])
    elif ckpt_family == "smp-v4":
        if "segmentation_head.0.weight" not in state:
            raise ValueError("Could not infer output classes from SMP checkpoint")
        model_num_classes = int(state["segmentation_head.0.weight"].shape[0])
    else:
        raise ValueError(f"Unsupported checkpoint family: {ckpt_family}")

    if ckpt_family == "torchvision-v5":
        model = deeplabv3_resnet50(weights=None, aux_loss=True)
        model.classifier[-1] = torch.nn.Conv2d(256, model_num_classes, kernel_size=1)
        if model.aux_classifier is not None:
            model.aux_classifier[-1] = torch.nn.Conv2d(256, model_num_classes, kernel_size=1)
    elif ckpt_family == "smp-v4":
        if smp is None:
            raise RuntimeError(
                "Checkpoint is SMP/v4 style but segmentation_models_pytorch is not installed."
            )
        model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=model_num_classes,
        )

    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    if model_num_classes < num_classes:
        raise ValueError(
            f"Checkpoint has {model_num_classes} output classes, fewer than requested {num_classes}"
        )
    return model, ckpt_family, model_num_classes


def parse_channel_map(spec, eval_num_classes, model_num_classes):
    if spec is None:
        return list(range(eval_num_classes))

    raw = [p.strip() for p in spec.split(",") if p.strip()]
    if len(raw) != eval_num_classes:
        raise ValueError(
            f"--channel_map must have exactly {eval_num_classes} entries, got {len(raw)}"
        )

    try:
        mapped = [int(x) for x in raw]
    except ValueError as exc:
        raise ValueError("--channel_map must be a comma-separated list of integers") from exc

    if len(set(mapped)) != len(mapped):
        raise ValueError("--channel_map contains duplicate channel indices")

    for idx in mapped:
        if idx < 0 or idx >= model_num_classes:
            raise ValueError(
                f"--channel_map index {idx} is out of bounds for model outputs [0, {model_num_classes - 1}]"
            )

    return mapped


def build_eval_groups(group_specs, eval_class_names):
    """Build class groups from repeated --combine_groups flags.

    Returns:
        group_names: list[str]
        class_to_group: np.ndarray of shape (num_classes,)
    """
    num_classes = len(eval_class_names)
    if not group_specs:
        return None, None

    name_to_idx = {name: idx for idx, name in enumerate(eval_class_names)}
    assigned = set()
    groups = []
    group_names = []

    for spec in group_specs:
        names = [p.strip() for p in spec.split(",") if p.strip()]
        if len(names) < 2:
            raise ValueError(
                f"--combine_groups '{spec}' must include at least two class names"
            )

        idxs = []
        for name in names:
            if name not in name_to_idx:
                raise ValueError(
                    f"Unknown class '{name}' in --combine_groups '{spec}'. "
                    f"Valid names: {eval_class_names}"
                )
            idx = name_to_idx[name]
            if idx in assigned:
                raise ValueError(
                    f"Class '{name}' appears in more than one --combine_groups spec"
                )
            idxs.append(idx)

        groups.append(idxs)
        group_names.append("+".join(names))
        assigned.update(idxs)

    # Keep unmentioned classes as singleton groups.
    for class_idx, class_name in enumerate(eval_class_names):
        if class_idx not in assigned:
            groups.append([class_idx])
            group_names.append(class_name)

    class_to_group = np.full((num_classes,), -1, dtype=np.int64)
    for group_idx, idxs in enumerate(groups):
        for class_idx in idxs:
            class_to_group[class_idx] = group_idx

    return group_names, class_to_group


def compute_iou_metrics(confusion, names):
    iou_per_name = {}
    for c in range(len(names)):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou_per_name[names[c]] = float(tp / denom)
    miou = float(np.mean(list(iou_per_name.values()))) if iou_per_name else 0.0
    pixel_acc = float(np.trace(confusion)) / max(int(confusion.sum()), 1)
    return iou_per_name, miou, pixel_acc


def remap_mask_to_groups(mask, class_to_group, ignore_index):
    """Remap class-id mask to grouped class ids, preserving ignore_index."""
    out = np.full_like(mask, ignore_index)
    valid = mask != ignore_index
    if np.any(valid):
        out[valid] = class_to_group[mask[valid]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint (torchvision v5/v6 or SMP v4)",
    )
    parser.add_argument("--parquet_path", required=True, help="AI4Mars test parquet shard")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--num_visualize", type=int, default=20,
                        help="How many image-prediction grids to save")
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap number of evaluation images for testing")
    parser.add_argument(
        "--combine_groups",
        action="append",
        default=None,
        help=(
            "Combine classes for alternate grouped metrics. "
            "Pass multiple times, e.g. --combine_groups sand,soil --combine_groups bedrock,big_rock"
        ),
    )
    parser.add_argument(
        "--channel_map",
        type=str,
        default=None,
        help=(
            "Comma-separated output channel indices to map into eval classes. "
            "Example for 5-channel v4 -> 4 eval classes: --channel_map 1,2,3,4"
        ),
    )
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

    model, ckpt_family, model_num_classes = build_and_load_model(
        args.checkpoint, args.num_classes, device
    )
    eval_class_names = get_eval_class_names(args.num_classes)
    group_names, class_to_group = build_eval_groups(args.combine_groups, eval_class_names)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Detected checkpoint family: {ckpt_family}")
    print(f"Model output classes: {model_num_classes} | Eval classes: {args.num_classes}")
    channel_indices = parse_channel_map(args.channel_map, args.num_classes, model_num_classes)
    if args.channel_map is None and model_num_classes > args.num_classes:
        print(f"Note: using first {args.num_classes} output channels for evaluation.")
    print(f"Using output channel map: {channel_indices}")
    channel_indices_t = torch.tensor(channel_indices, dtype=torch.long, device=device)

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
                logits = logits.index_select(dim=1, index=channel_indices_t)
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

    # per-class IoU
    print("\nPer-class IoU:")
    for c in range(args.num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou = tp / denom
            print(f"  {eval_class_names[c]:10s}: IoU={iou:.4f}  "
                  f"(TP={tp:,}  FP={fp:,}  FN={fn:,})")
        else:
            print(f"  {eval_class_names[c]:10s}: no GT pixels")

    iou_per_class, miou, pixel_acc = compute_iou_metrics(confusion, eval_class_names)
    print(f"  {'mIoU':10s}: {miou:.4f}")
    print(f"  {'PixelAcc':10s}: {pixel_acc:.4f}")

    grouped_summary = None
    grouped_confusion = None
    display_class_names = eval_class_names
    display_class_colors = [CLASS_COLORS[c % len(CLASS_COLORS)] for c in range(args.num_classes)]
    display_num_classes = args.num_classes
    gt_title = "Ground Truth (AI4Mars)"
    pred_title = "DeepLabV3 Prediction"
    if group_names is not None:
        n_groups = len(group_names)
        grouped_confusion = np.zeros((n_groups, n_groups), dtype=np.int64)
        for gt_idx in range(args.num_classes):
            gt_group = class_to_group[gt_idx]
            for pr_idx in range(args.num_classes):
                pr_group = class_to_group[pr_idx]
                grouped_confusion[gt_group, pr_group] += confusion[gt_idx, pr_idx]

        grouped_iou, grouped_miou, grouped_pixel_acc = compute_iou_metrics(
            grouped_confusion, group_names
        )
        grouped_summary = {
            "group_names": group_names,
            "per_group_iou": grouped_iou,
            "mIoU": grouped_miou,
            "pixel_accuracy": grouped_pixel_acc,
            "confusion_matrix": grouped_confusion.tolist(),
        }

        print("\nGrouped Evaluation:")
        print(f"  Groups: {group_names}")
        for name in group_names:
            if name in grouped_iou:
                print(f"  {name:20s}: IoU={grouped_iou[name]:.4f}")
            else:
                print(f"  {name:20s}: no GT pixels")
        print(f"  {'group_mIoU':20s}: {grouped_miou:.4f}")
        print(f"  {'group_PixelAcc':20s}: {grouped_pixel_acc:.4f}")

        # Use grouped labels/colors in preview pages to match grouped evaluation mode.
        display_class_names = group_names
        display_num_classes = n_groups
        display_class_colors = []
        for group_idx in range(n_groups):
            members = np.where(class_to_group == group_idx)[0]
            if len(members) == 0:
                display_class_colors.append(CLASS_COLORS[group_idx % len(CLASS_COLORS)])
                continue
            member_colors = np.array([CLASS_COLORS[m % len(CLASS_COLORS)] for m in members], dtype=np.float32)
            display_class_colors.append(member_colors.mean(axis=0).tolist())
        gt_title = "Ground Truth (Grouped)"
        pred_title = "DeepLabV3 Prediction (Grouped)"

    shown_confusion = confusion
    shown_names = eval_class_names
    shown_label = "AI4Mars"
    if grouped_confusion is not None:
        shown_confusion = grouped_confusion
        shown_names = group_names
        shown_label = "AI4Mars Grouped"

    print(f"\nConfusion matrix (rows=GT, cols=Pred) [{shown_label}]:")
    header = " " * 12 + " ".join(f"{n:>10s}" for n in shown_names)
    print(header)
    for i in range(len(shown_names)):
        row = " ".join(f"{shown_confusion[i, j]:>10,d}" for j in range(len(shown_names)))
        print(f"  {shown_names[i]:>9s} {row}")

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
        "channel_map": channel_indices,
        "combine_groups": args.combine_groups,
        "per_class_iou": iou_per_class,
        "mIoU": miou,
        "pixel_accuracy": pixel_acc,
        "confusion_matrix": confusion.tolist(),
        "class_names": eval_class_names,
    }
    if grouped_summary is not None:
        summary["grouped_evaluation"] = grouped_summary
    with open(Path(args.output_dir) / "ai4mars_eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {args.output_dir}/ai4mars_eval_summary.json")

    # confusion matrix plot
    fig, ax = plt.subplots(figsize=(7, 6))
    cm_norm = shown_confusion.astype(float) / shown_confusion.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(shown_names)))
    ax.set_yticks(range(len(shown_names)))
    ax.set_xticklabels(shown_names, rotation=45, ha="right")
    ax.set_yticklabels(shown_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel(f"Ground Truth ({shown_label})")
    title_miou = grouped_summary["mIoU"] if grouped_summary is not None else miou
    title_pixel_acc = grouped_summary["pixel_accuracy"] if grouped_summary is not None else pixel_acc
    ax.set_title(f"{shown_label} — mIoU={title_miou:.4f}, PixelAcc={title_pixel_acc:.4f}")
    for i in range(len(shown_names)):
        for j in range(len(shown_names)):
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
        legend_patches = [mpatches.Patch(color=display_class_colors[c],
                         label=display_class_names[c])
                          for c in range(display_num_classes)]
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

                gt_display = gt
                pred_display = pred
                if class_to_group is not None:
                    gt_display = remap_mask_to_groups(gt, class_to_group, IGNORE_INDEX)
                    pred_display = remap_mask_to_groups(pred, class_to_group, IGNORE_INDEX)

                gt_vis = colorize_mask(gt_display, display_num_classes)
                if use_rover_overlay or use_range_overlay:
                    gt_vis = apply_gt_mask_overlays(
                        gt_vis,
                        rover_mask if use_rover_overlay else None,
                        range_mask if use_range_overlay else None,
                    )
                axes[i, 1].imshow(gt_vis)
                axes[i, 1].set_title(gt_title)
                axes[i, 1].axis("off")

                # Prediction display excludes ignored GT regions (rover/range/unlabeled)
                # so visualization matches the metric computation domain.
                pred_vis = pred_display.copy()
                pred_vis[gt == IGNORE_INDEX] = IGNORE_INDEX
                axes[i, 2].imshow(colorize_mask(pred_vis, display_num_classes))
                axes[i, 2].set_title(pred_title)
                axes[i, 2].axis("off")

            if page == 0:
                axes[0, 0].set_title("Mars Image", fontweight="bold")
                axes[0, 1].set_title(gt_title, fontweight="bold")
                axes[0, 2].set_title(pred_title, fontweight="bold")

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
