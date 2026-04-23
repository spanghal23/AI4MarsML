# predict_classifier.py
# Runs the trained classifier head on the full BASEPROD dataset
# to produce improved pseudo-labels for downstream segmentation training.
#
# Input:  trained classifier checkpoint + BASEPROD parquet data
# Output: all_labels.npy (N, 16, 16) uint8 — per-patch class predictions
#         all_confidence.npy (N, 16, 16) float16 — prediction confidence
#
# These replace the KMeans pseudo-labels and can be fed into
# train_segmentation.py or upsample_labels.py for pixel-level masks.

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as transforms
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.scripts.learnFeatures import Classifier
from src.scripts.data_preprocess import BaseProdDataset, get_parquet_files

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Resize((224, 224), antialias=True),
    transforms.Normalize(mean=MEAN, std=STD),
])

CLASS_NAMES = {0: "background", 1: "bedrock", 2: "big_rock", 3: "sand", 4: "soil"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to best_classifier.pth")
    parser.add_argument("--parquet_dir", required=True,
                        help="BASEPROD parquet directory")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None,
                        help="Cap images for testing")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # load model
    model = Classifier(indim=384, outdim=args.num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    # load dataset
    parquet_files = get_parquet_files(args.parquet_dir)
    print(f"Found {len(parquet_files)} parquet shards")

    dataset = BaseProdDataset(parquet_files, image_col="color", limit=args.limit)
    print(f"Dataset: {len(dataset)} images")

    def collate_fn(batch):
        """Transform PIL images to tensors before batching."""
        images = []
        for item in batch:
            img = item[0] if isinstance(item, (list, tuple)) else item
            if not isinstance(img, torch.Tensor):
                img = TRANSFORM(img)
            images.append(img)
        return torch.stack(images)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=collate_fn
    )

    # preallocate output arrays
    n_images = len(dataset)
    patch_grid = 16  # 224 / 14
    all_labels = np.zeros((n_images, patch_grid, patch_grid), dtype=np.uint8)
    all_confidence = np.zeros((n_images, patch_grid, patch_grid), dtype=np.float16)

    # run inference
    print(f"\nRunning inference on {n_images} images...")
    t0 = time.time()
    idx = 0

    with torch.no_grad():
        for images in tqdm(loader):
            images = images.to(device)
            B = images.shape[0]

            logits = model(images)  # (B, 256, num_classes)
            logits_2d = logits.view(B, patch_grid, patch_grid, -1)

            # predictions and confidence
            probs = F.softmax(logits_2d, dim=-1)
            confidence, preds = probs.max(dim=-1)

            # store
            end_idx = min(idx + B, n_images)
            actual_B = end_idx - idx
            all_labels[idx:end_idx] = preds[:actual_B].cpu().numpy().astype(np.uint8)
            all_confidence[idx:end_idx] = confidence[:actual_B].cpu().numpy().astype(np.float16)
            idx = end_idx

    elapsed = time.time() - t0
    print(f"Inference done in {elapsed:.0f}s ({n_images / elapsed:.1f} img/s)")

    # save
    labels_path = Path(args.output_dir) / "all_labels.npy"
    conf_path = Path(args.output_dir) / "all_confidence.npy"
    np.save(labels_path, all_labels)
    np.save(conf_path, all_confidence)
    print(f"Saved labels: {labels_path} {all_labels.shape}")
    print(f"Saved confidence: {conf_path} {all_confidence.shape}")

    # print class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(all_labels, return_counts=True)
    total = counts.sum()
    for cls_id, count in zip(unique, counts):
        name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
        print(f"  {name} (id={cls_id}): {count:,} patches ({count/total*100:.1f}%)")

    # confidence stats
    print(f"\nConfidence: mean={all_confidence.mean():.3f}, "
          f"median={np.median(all_confidence):.3f}, "
          f">0.5: {(all_confidence > 0.5).mean()*100:.1f}%, "
          f">0.8: {(all_confidence > 0.8).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
