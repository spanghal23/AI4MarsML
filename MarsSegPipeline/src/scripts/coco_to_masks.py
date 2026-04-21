# coco_to_masks.py
# Converts Roboflow COCO-segmentation export into per-image PNG masks
# and resized copies of the original images.
#
# Output structure:
#   output_dir/
#     images/   ← resized RGB images
#     masks/    ← single-channel PNG masks (pixel value = class id)
#
# Class mapping (from Roboflow):
#   0 = background (unlabeled regions)
#   1 = Bedrock
#   2 = Big Rock
#   3 = Sand
#   4 = Soil

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def polygon_to_mask(polygon, width, height):
    """Rasterize a single COCO polygon into a binary mask."""
    mask = Image.new("L", (width, height), 0)
    # polygon is a flat list [x1,y1,x2,y2,...] — convert to tuples
    coords = [(float(polygon[i]), float(polygon[i + 1]))
              for i in range(0, len(polygon), 2)]
    ImageDraw.Draw(mask).polygon(coords, fill=1)
    return np.array(mask, dtype=np.uint8)


def rle_to_mask(rle, width, height):
    """Decode COCO compressed RLE segmentation into a binary mask.

    Some labelers used the brush tool in Roboflow, which stores masks
    as run-length encoded (RLE) data instead of polygon coordinates.
    Both encode the same thing — which pixels belong to the annotation.
    """
    counts_str = rle["counts"]
    if isinstance(counts_str, list):
        counts = counts_str
    else:
        # compressed RLE string — decode per COCO spec
        counts = []
        idx = 0
        while idx < len(counts_str):
            val = 0
            shift = 0
            more = True
            while more:
                c = ord(counts_str[idx]) - 48
                idx += 1
                val |= (c & 0x1F) << shift
                shift += 5
                more = (c & 0x20) != 0
            if val & 1:
                val = -(val >> 1)
            else:
                val = val >> 1
            counts.append(val)
    # RLE is column-major (Fortran order)
    flat = np.zeros(height * width, dtype=np.uint8)
    pos = 0
    for i, c in enumerate(counts):
        if c < 0:
            c = 0
        if i % 2 == 1:  # odd indices are foreground runs
            flat[pos:pos + c] = 1
        pos += c
    return flat.reshape((height, width), order="F")


def build_masks(coco_json_path, image_dir, output_dir, image_size=224):
    """Convert COCO annotations to class-index PNG masks.

    Args:
        coco_json_path: Path to _annotations.coco.json
        image_dir: Directory containing the source images
        output_dir: Where to write images/ and masks/
        image_size: Resize both images and masks to this square size
    """
    with open(coco_json_path) as f:
        coco = json.load(f)

    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    print(f"Categories: {cat_map}")

    img_lookup = {img["id"]: img for img in coco["images"]}

    # group annotations by image
    ann_by_img = {}
    for ann in coco["annotations"]:
        ann_by_img.setdefault(ann["image_id"], []).append(ann)

    out_images = Path(output_dir) / "images"
    out_masks = Path(output_dir) / "masks"
    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    stats = {cid: 0 for cid in cat_map}
    saved = 0

    for img_id, img_info in img_lookup.items():
        fname = img_info["file_name"]
        w, h = img_info["width"], img_info["height"]

        # start with all-zeros mask (background = 0)
        mask = np.zeros((h, w), dtype=np.uint8)

        anns = ann_by_img.get(img_id, [])
        for ann in anns:
            cat_id = ann["category_id"]
            if cat_id == 0:
                continue  # skip "objects" catch-all
            seg = ann["segmentation"]
            # RLE format (brush tool annotations) — dict with "counts" key
            if isinstance(seg, dict) and "counts" in seg:
                bin_mask = rle_to_mask(seg, w, h)
                mask[bin_mask > 0] = cat_id
                stats[cat_id] += 1
            # polygon format — list of coordinate lists
            elif isinstance(seg, list):
                for seg_poly in seg:
                    if isinstance(seg_poly, dict) and "counts" in seg_poly:
                        bin_mask = rle_to_mask(seg_poly, w, h)
                    else:
                        bin_mask = polygon_to_mask(seg_poly, w, h)
                    mask[bin_mask > 0] = cat_id
                    stats[cat_id] += 1

        # load and resize image
        src_path = Path(image_dir) / fname
        if not src_path.exists():
            print(f"  SKIP (image not found): {fname}")
            continue

        img = Image.open(src_path).convert("RGB")
        img_resized = img.resize((image_size, image_size), Image.BILINEAR)

        # resize mask with NEAREST to preserve class IDs
        mask_pil = Image.fromarray(mask)
        mask_resized = mask_pil.resize((image_size, image_size), Image.NEAREST)

        # save with clean names
        stem = fname.split(".rf.")[0]  # strip roboflow hash suffix
        img_resized.save(out_images / f"{stem}.png")
        mask_resized.save(out_masks / f"{stem}.png")
        saved += 1

    print(f"\nSaved {saved} image/mask pairs to {output_dir}")
    print(f"Image & mask size: {image_size}x{image_size}")
    print(f"Annotation counts per class:")
    for cid, count in sorted(stats.items()):
        if count > 0:
            print(f"  {cat_map[cid]} (id={cid}): {count} polygons")

    # also save class mapping as CSV for reference
    with open(Path(output_dir) / "classes.csv", "w") as f:
        f.write("class_id,class_name\n")
        for cid in sorted(cat_map):
            f.write(f"{cid},{cat_map[cid]}\n")
    print(f"Saved class mapping to {output_dir}/classes.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert Roboflow COCO export to PNG masks")
    parser.add_argument("--coco_json", required=True,
                        help="Path to _annotations.coco.json")
    parser.add_argument("--image_dir", required=True,
                        help="Directory with source images")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for images/ and masks/")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Resize to this square size (default 224)")
    args = parser.parse_args()

    build_masks(args.coco_json, args.image_dir, args.output_dir, args.image_size)
