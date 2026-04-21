# train_classifier_roboflow.py
# Trains the DINOv2 classifier head on hand-labeled Roboflow images.
#
# Input: directory with images/ and masks/ from coco_to_masks.py
# The classifier predicts per-patch labels (16x16 grid for 224x224 input).
# Masks are downsampled from 224x224 to 16x16 to match DINOv2's patch grid.
#
# Classes (4 terrain classes, background ignored via ignore_index=0):
#   0 = background (unlabeled) — IGNORED in loss
#   1 = Bedrock
#   2 = Big Rock
#   3 = Sand
#   4 = Soil

import argparse
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as transforms
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.scripts.learnFeatures import Classifier

# ImageNet normalization (same as rest of pipeline)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

NUM_CLASSES = 5  # 0=background, 1=bedrock, 2=big rock, 3=sand, 4=soil
IGNORE_INDEX = 0  # background = unlabeled, don't train on it


class FocalLoss(torch.nn.Module):
    """Focal Loss: downweights easy/dominant classes, focuses on hard examples.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=0 is standard cross-entropy. gamma=2 is the paper default.
    """

    def __init__(self, gamma=2.0, alpha=None, ignore_index=-100):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # per-class weights tensor
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        # logits: (N, C), targets: (N,)
        # filter out ignored pixels
        mask = targets != self.ignore_index
        logits = logits[mask]
        targets = targets[mask]

        if logits.numel() == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # probability of correct class
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_weight = alpha_t * focal_weight

        return (focal_weight * ce_loss).mean()


class RoboflowDataset(Dataset):
    """Loads hand-labeled images and masks from coco_to_masks.py output."""

    def __init__(self, image_dir, mask_dir, image_size=224, augment=True):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.augment = augment

        # match images to masks by filename
        self.samples = sorted([
            f.stem for f in self.image_dir.glob("*.png")
            if (self.mask_dir / f.name).exists()
        ])
        print(f"Found {len(self.samples)} image/mask pairs")

        self.img_transform = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.Normalize(mean=MEAN, std=STD),
        ])

        # precompute which classes are present in each image (for oversampling)
        self.image_classes = []
        for stem in self.samples:
            mask = np.array(Image.open(self.mask_dir / f"{stem}.png"))
            self.image_classes.append(set(np.unique(mask).tolist()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        stem = self.samples[idx]

        # load image
        img = Image.open(self.image_dir / f"{stem}.png").convert("RGB")
        # load mask
        mask = Image.open(self.mask_dir / f"{stem}.png")
        mask_np = np.array(mask, dtype=np.int64)

        # random horizontal flip (applied to both)
        if self.augment and torch.rand(1).item() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask_np = np.fliplr(mask_np).copy()

        # random vertical flip
        if self.augment and torch.rand(1).item() > 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask_np = np.flipud(mask_np).copy()

        # random 90-degree rotation
        if self.augment:
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                img = img.rotate(k * 90, expand=False)
                mask_np = np.rot90(mask_np, k).copy()

        # transform image
        img_tensor = self.img_transform(img)

        # downsample mask to 16x16 patch grid (224/14 = 16 patches)
        patch_size = self.image_size // 14
        mask_pil = Image.fromarray(mask_np.astype(np.uint8))
        mask_small = mask_pil.resize((patch_size, patch_size), Image.NEAREST)
        mask_tensor = torch.from_numpy(np.array(mask_small)).long()

        return img_tensor, mask_tensor


def build_oversampler_from_classes(image_classes_list):
    """Build a WeightedRandomSampler that oversamples images containing
    rare classes (sand, big rock) so the model sees them more often."""
    n_images = len(image_classes_list)

    # count how many images contain each class
    class_image_counts = Counter()
    for classes in image_classes_list:
        for c in classes:
            if c != IGNORE_INDEX:
                class_image_counts[c] += 1

    # weight for each class = total_images / count_of_images_with_that_class
    class_weight = {}
    for c, count in class_image_counts.items():
        class_weight[c] = n_images / count

    print(f"Class image counts: {dict(class_image_counts)}")
    print(f"Oversampling weights: { {c: f'{w:.2f}' for c, w in class_weight.items()} }")

    # each image's sampling weight = max weight of its classes
    # (images with rare classes get sampled more)
    sample_weights = []
    for classes in image_classes_list:
        terrain_classes = classes - {IGNORE_INDEX}
        if terrain_classes:
            w = max(class_weight.get(c, 1.0) for c in terrain_classes)
        else:
            w = 1.0
        sample_weights.append(w)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=n_images * 3,  # 3x oversampling per epoch
        replacement=True
    )


def compute_miou(logits, labels, num_classes=NUM_CLASSES):
    """Compute mean IoU, ignoring background (class 0) and absent classes."""
    preds = logits.argmax(dim=-1).view(-1)
    labels = labels.view(-1)

    # only evaluate on non-background pixels
    valid = labels != IGNORE_INDEX
    preds = preds[valid]
    labels = labels[valid]

    ious = []
    for c in range(1, num_classes):  # skip background
        pred_c = (preds == c)
        label_c = (labels == c)
        intersection = (pred_c & label_c).sum().item()
        union = (pred_c | label_c).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True,
                        help="Directory with images/ and masks/ subdirs")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--image_size", type=int, default=224,
                        help="Input image size (224=16x16 grid, 448=32x32 grid)")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Focal loss gamma (0=cross-entropy, 2=default)")
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Path to pretrained classifier checkpoint (e.g. from KMeans training) to fine-tune from")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # load dataset
    image_dir = Path(args.data_dir) / "images"
    mask_dir = Path(args.data_dir) / "masks"

    full_dataset = RoboflowDataset(image_dir, mask_dir,
                                    image_size=args.image_size, augment=True)

    # train/val split
    n_val = max(1, int(len(full_dataset) * args.val_split))
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    # build oversampler for training set
    train_image_classes = [full_dataset.image_classes[i] for i in train_set.indices]
    sampler = build_oversampler_from_classes(train_image_classes)

    # create val dataset without augmentation
    val_dataset = RoboflowDataset(image_dir, mask_dir,
                                   image_size=args.image_size, augment=False)
    val_set_clean = torch.utils.data.Subset(val_dataset, val_set.indices)

    print(f"Train: {n_train}, Val: {n_val}")

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_set_clean, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = Classifier(indim=384, outdim=args.num_classes).to(device)

    # optionally load pretrained weights (e.g. from KMeans pseudo-label training)
    if args.pretrained:
        state = torch.load(args.pretrained, map_location=device, weights_only=True)
        # handle possible shape mismatch in final layer (4 vs 5 classes)
        model_state = model.state_dict()
        loaded = 0
        for k, v in state.items():
            if k in model_state and v.shape == model_state[k].shape:
                model_state[k] = v
                loaded += 1
        model.load_state_dict(model_state)
        print(f"Loaded pretrained weights from {args.pretrained} ({loaded} params)")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    # focal loss with ignore_index=0 (background)
    # alpha weights computed from actual training pixel-level class frequencies
    # — auto-balances regardless of how skewed the annotations are.
    pixel_counts = np.zeros(args.num_classes, dtype=np.int64)
    for stem in [full_dataset.samples[i] for i in train_set.indices]:
        mask = np.array(Image.open(mask_dir / f"{stem}.png"))
        for c in range(args.num_classes):
            pixel_counts[c] += (mask == c).sum()

    # inverse frequency for non-background classes
    alpha_np = np.zeros(args.num_classes, dtype=np.float32)
    for c in range(1, args.num_classes):
        if pixel_counts[c] > 0:
            alpha_np[c] = 1.0 / pixel_counts[c]
    # normalize so weights average to 1.0 across non-background classes
    nonzero = alpha_np[1:][alpha_np[1:] > 0]
    if len(nonzero) > 0:
        alpha_np[1:] = alpha_np[1:] / nonzero.mean()
    alpha = torch.tensor(alpha_np, dtype=torch.float32).to(device)

    print("Pixel counts per class:")
    class_names = ["bg", "bedrock", "big_rock", "sand", "soil"]
    for c in range(args.num_classes):
        print(f"  {class_names[c]:10s}: {pixel_counts[c]:>10,d}  "
              f"(alpha={alpha_np[c]:.3f})")

    criterion = FocalLoss(gamma=args.focal_gamma, alpha=alpha,
                          ignore_index=IGNORE_INDEX)
    print(f"Loss: FocalLoss(gamma={args.focal_gamma}, "
          f"ignore_index={IGNORE_INDEX}, alpha=auto-from-frequency)")

    # training loop
    train_losses, val_losses = [], []
    train_mious, val_mious = [], []
    best_val_miou = 0.0

    print(f"\nStarting training — {args.epochs} epochs")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        # --- train ---
        model.train()
        model.dinobackbone.eval()  # keep backbone frozen in eval mode
        running_loss, n_steps = 0.0, 0
        all_logits, all_labels = [], []

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            # reshape logits to match mask shape
            B = images.shape[0]
            patch_grid = masks.shape[1]  # 16
            logits_2d = logits.view(B, patch_grid, patch_grid, -1)

            loss = criterion(
                logits_2d.reshape(-1, args.num_classes),
                masks.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_steps += 1
            all_logits.append(logits_2d.detach().cpu())
            all_labels.append(masks.detach().cpu())

        scheduler.step()
        train_loss = running_loss / max(n_steps, 1)
        train_miou = compute_miou(
            torch.cat(all_logits), torch.cat(all_labels), args.num_classes)
        train_losses.append(train_loss)
        train_mious.append(train_miou)

        # --- val ---
        model.eval()
        running_loss, n_steps = 0.0, 0
        all_logits, all_labels = [], []

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)

                logits = model(images)
                B = images.shape[0]
                patch_grid = masks.shape[1]
                logits_2d = logits.view(B, patch_grid, patch_grid, -1)

                loss = criterion(
                    logits_2d.reshape(-1, args.num_classes),
                    masks.reshape(-1)
                )
                running_loss += loss.item()
                n_steps += 1
                all_logits.append(logits_2d.cpu())
                all_labels.append(masks.cpu())

        val_loss = running_loss / max(n_steps, 1)
        val_miou = compute_miou(
            torch.cat(all_logits), torch.cat(all_labels), args.num_classes)
        val_losses.append(val_loss)
        val_mious.append(val_miou)

        print(f"Epoch {epoch:3d} | train_loss={train_loss:.4f} "
              f"train_mIoU={train_miou:.4f} | "
              f"val_loss={val_loss:.4f} val_mIoU={val_miou:.4f}",
              flush=True)

        # save best
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            best_path = Path(args.output_dir) / "best_classifier.pth"
            torch.save(model.state_dict(), str(best_path))
            print(f"  -> New best model (val_mIoU={best_val_miou:.4f})")

        # periodic checkpoint
        if epoch % 10 == 0 or epoch == args.epochs:
            ckpt = Path(args.output_dir) / f"checkpoint_epoch{epoch}.pth"
            torch.save(model.state_dict(), str(ckpt))

    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed:.0f}s")
    print(f"Best val mIoU: {best_val_miou:.4f}")

    # save final model
    torch.save(model.state_dict(),
               str(Path(args.output_dir) / "final_classifier.pth"))

    # plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_losses, "o-", label="Train", color="steelblue", markersize=2)
    ax1.plot(val_losses, "o-", label="Val", color="coral", markersize=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Focal Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(train_mious, "o-", label="Train", color="steelblue", markersize=2)
    ax2.plot(val_mious, "o-", label="Val", color="coral", markersize=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mIoU (excl. background)")
    ax2.set_title(f"Mean IoU (best val={best_val_miou:.4f})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "training_curves.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved training_curves.png")


if __name__ == "__main__":
    main()
