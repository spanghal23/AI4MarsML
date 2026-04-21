# train_segmentation.py
# train DeepLabV3+ on BASEPROD images using KMeans pseudo-labels as ground truth
# pre-caches all images to a numpy memmap for fast data loading

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as TF
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))
from src.scripts.data_preprocess import get_parquet_files, load_image

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def safe_torch_save(state_dict, dest_path):
    """Save to local temp file first, then copy to final path (avoids Lustre write errors)."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pth") as tmp:
        torch.save(state_dict, tmp.name)
        shutil.copy2(tmp.name, str(dest_path))
        Path(tmp.name).unlink()



def cache_images(parquet_dir, image_size, n_images, image_col="color"):
    """Read all images from parquet into a RAM numpy array for fast training."""
    gb = n_images * image_size * image_size * 3 / 1e9
    print(f"Loading {n_images} images at {image_size}x{image_size} into RAM (~{gb:.1f} GB)")
    cache = np.empty((n_images, image_size, image_size, 3), dtype=np.uint8)

    parquet_files = get_parquet_files(parquet_dir)
    ptr = 0
    t0 = time.time()
    for shard_path in parquet_files:
        if ptr >= n_images:
            break
        pf = pq.ParquetFile(shard_path)
        for rg in range(pf.metadata.num_row_groups):
            if ptr >= n_images:
                break
            table = pf.read_row_group(rg, columns=[image_col])
            for row in table[image_col]:
                if ptr >= n_images:
                    break
                img = load_image(row.as_py())
                img = img.resize((image_size, image_size))
                cache[ptr] = np.array(img)
                ptr += 1
                if ptr % 5000 == 0:
                    print(f"  {ptr}/{n_images} images loaded ({time.time() - t0:.0f}s)",
                          flush=True)

    print(f"  Loaded {ptr} images in {time.time() - t0:.0f}s", flush=True)
    return cache


class SegmentationDataset(Dataset):
    """Fast dataset using pre-cached image memmap and label memmap."""

    def __init__(self, image_cache, labels, indices, image_size=512, augment=False):
        self.image_cache = image_cache
        self.labels = labels
        self.indices = indices
        self.image_size = image_size
        self.augment = augment
        self.normalize = transforms.Normalize(mean=MEAN, std=STD)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]

        # image from cache — already at target size
        img = self.image_cache[global_idx]  # (H, W, 3) uint8
        img_tensor = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0

        # mask
        mask = self.labels[global_idx]  # (64, 64) or (896, 896)
        if mask.shape[0] != self.image_size:
            from PIL import Image as PILImage
            mask_pil = PILImage.fromarray(mask.astype(np.uint8))
            mask_pil = mask_pil.resize((self.image_size, self.image_size), PILImage.NEAREST)
            mask = np.array(mask_pil)
        mask_tensor = torch.from_numpy(mask.copy()).long()

        if self.augment:
            if torch.rand(1) > 0.5:
                img_tensor = TF.hflip(img_tensor)
                mask_tensor = TF.hflip(mask_tensor)
            if torch.rand(1) > 0.5:
                img_tensor = TF.vflip(img_tensor)
                mask_tensor = TF.vflip(mask_tensor)

        img_tensor = self.normalize(img_tensor)
        return img_tensor, mask_tensor


def compute_miou(preds, labels, num_classes):
    ious = []
    for c in range(num_classes):
        pred_c = (preds == c)
        label_c = (labels == c)
        intersection = (pred_c & label_c).sum().item()
        union = (pred_c | label_c).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0


def train_one_epoch(model, loader, optimizer, criterion, device, num_classes):
    model.train()
    total_loss = 0
    n_samples = 0
    running_miou = 0
    n_batches = 0

    for imgs, masks in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        n_samples += imgs.size(0)

        # compute miou on this batch only (avoid storing all preds in RAM)
        preds = logits.argmax(dim=1)
        batch_miou = compute_miou(preds.cpu(), masks.cpu(), num_classes)
        running_miou += batch_miou
        n_batches += 1

    return total_loss / n_samples, running_miou / n_batches


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0
    n_samples = 0
    running_miou = 0
    n_batches = 0

    for imgs, masks in loader:
        imgs = imgs.to(device)
        masks = masks.to(device)

        logits = model(imgs)
        loss = criterion(logits, masks)

        total_loss += loss.item() * imgs.size(0)
        n_samples += imgs.size(0)

        preds = logits.argmax(dim=1)
        batch_miou = compute_miou(preds.cpu(), masks.cpu(), num_classes)
        running_miou += batch_miou
        n_batches += 1

    return total_loss / n_samples, running_miou / n_batches


def save_predictions(model, dataset, device, output_dir, num_classes, n_show=10, suffix=""):
    model.eval()
    indices = np.linspace(0, len(dataset) - 1, n_show, dtype=int)

    fig, axes = plt.subplots(3, n_show, figsize=(3 * n_show, 9))
    if n_show == 1:
        axes = axes[:, np.newaxis]
    unnorm = transforms.Normalize(
        mean=[-m / s for m, s in zip(MEAN, STD)],
        std=[1.0 / s for s in STD]
    )

    for col, idx in enumerate(indices):
        img_tensor, mask = dataset[int(idx)]
        img_display = unnorm(img_tensor).clamp(0, 1).permute(1, 2, 0).numpy()

        with torch.no_grad():
            logits = model(img_tensor.unsqueeze(0).to(device))
            pred = logits.argmax(dim=1).squeeze().cpu().numpy()

        axes[0, col].imshow(img_display)
        axes[0, col].set_title("Image")
        axes[0, col].axis("off")

        axes[1, col].imshow(mask.numpy(), cmap="tab10", vmin=0, vmax=num_classes - 1,
                            interpolation="nearest")
        axes[1, col].set_title("Pseudo-label")
        axes[1, col].axis("off")

        axes[2, col].imshow(pred, cmap="tab10", vmin=0, vmax=num_classes - 1,
                            interpolation="nearest")
        axes[2, col].set_title("Prediction")
        axes[2, col].axis("off")

    plt.suptitle(f"DeepLabV3+ Predictions vs Pseudo-labels{suffix}", fontsize=14)
    plt.tight_layout()
    fname = f"predictions{suffix}.png"
    plt.savefig(Path(output_dir) / fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved {fname}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--labels_path", required=True,
                        help="Path to pseudo-labels npy (N, H, W)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_every", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # load labels into RAM
    print(f"Loading labels from {args.labels_path} ...")
    labels = np.load(args.labels_path)
    n_total = labels.shape[0]
    print(f"Labels shape: {labels.shape}")
    print(f"Total images: {n_total}")

    # load all images into RAM (avoids slow parquet random access during training)
    image_cache = cache_images(args.parquet_dir, args.image_size, n_total)
    print(f"Image cache: {image_cache.shape} ({image_cache.nbytes / 1e9:.1f} GB)")

    # train/val split
    all_idx = np.arange(n_total)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(all_idx)
    n_val = int(n_total * args.val_split)
    val_idx = np.sort(all_idx[:n_val])
    train_idx = np.sort(all_idx[n_val:])
    print(f"Train: {len(train_idx)}  Val: {len(val_idx)}")

    # datasets
    train_dataset = SegmentationDataset(
        image_cache, labels, train_idx,
        image_size=args.image_size, augment=True
    )
    val_dataset = SegmentationDataset(
        image_cache, labels, val_idx,
        image_size=args.image_size, augment=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # model
    print(f"\nBuilding DeepLabV3+ (encoder=resnet50, classes={args.num_classes})")
    model = smp.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        in_channels=3,
        classes=args.num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nTraining for {args.epochs} epochs on {device}")
    print(f"  image_size={args.image_size}  batch_size={args.batch_size}  lr={args.lr}")
    print(f"  {len(train_loader)} train batches, {len(val_loader)} val batches\n",
          flush=True)

    best_miou = 0.0
    history = {"train_loss": [], "val_loss": [], "train_miou": [], "val_miou": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_miou = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.num_classes
        )
        val_loss, val_miou = validate(
            model, val_loader, criterion, device, args.num_classes
        )
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_miou"].append(train_miou)
        history["val_miou"].append(val_miou)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:>3}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"train_mIoU={train_miou:.4f}  val_mIoU={val_miou:.4f}  "
              f"lr={lr_now:.2e}  ({elapsed:.0f}s)", flush=True)

        if val_miou > best_miou:
            best_miou = val_miou
            safe_torch_save(model.state_dict(), Path(args.output_dir) / "best_model.pth")
            print(f"  -> New best model (mIoU={best_miou:.4f})", flush=True)

        if epoch % args.save_every == 0:
            safe_torch_save(model.state_dict(),
                           Path(args.output_dir) / f"checkpoint_epoch{epoch}.pth")

        # save prediction visualization and training curves after every epoch
        save_predictions(model, val_dataset, device, args.output_dir, args.num_classes,
                         n_show=5, suffix=f"_epoch{epoch}")

        # update training curves plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ep_range = range(1, epoch + 1)
        ax1.plot(ep_range, history["train_loss"], "o-", label="Train")
        ax1.plot(ep_range, history["val_loss"], "o-", label="Val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Cross-Entropy Loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax2.plot(ep_range, history["train_miou"], "o-", label="Train")
        ax2.plot(ep_range, history["val_miou"], "o-", label="Val")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("mIoU")
        ax2.set_title("Mean IoU")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.suptitle(f"DeepLabV3+ Training (epoch {epoch}, best val mIoU={best_miou:.4f})", fontsize=13)
        plt.tight_layout()
        plt.savefig(Path(args.output_dir) / "training_curves.png", dpi=150, bbox_inches="tight")
        plt.close()

    # save final model
    safe_torch_save(model.state_dict(), Path(args.output_dir) / "final_model.pth")

    # plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ep_range = range(1, args.epochs + 1)

    ax1.plot(ep_range, history["train_loss"], label="Train")
    ax1.plot(ep_range, history["val_loss"], label="Val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(ep_range, history["train_miou"], label="Train")
    ax2.plot(ep_range, history["val_miou"], label="Val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mIoU")
    ax2.set_title("Mean IoU")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"DeepLabV3+ Training (best val mIoU={best_miou:.4f})", fontsize=13)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved training_curves.png")

    # prediction visualizations
    print("\nGenerating prediction visualizations ...")
    model.load_state_dict(torch.load(Path(args.output_dir) / "best_model.pth",
                                     map_location=device, weights_only=True))
    save_predictions(model, val_dataset, device, args.output_dir, args.num_classes)

    print(f"\nDone. Best val mIoU: {best_miou:.4f}")
    print(f"Results -> {args.output_dir}")


if __name__ == "__main__":
    main()
