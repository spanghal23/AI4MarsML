import torch
import os
import os.path
import glob
import argparse
from io import BytesIO

import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F
import pandas as pd

from PIL import Image
from torch.utils.data import Dataset, DataLoader

#
# PIPELINE PARAMETERS
#
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
MEAN_TENSOR = torch.tensor(mean).view(3, 1, 1)
STD_TENSOR = torch.tensor(std).view(3, 1, 1)

#
# IMAGE INPUT/OUTPUT
#

def load_image(path):
    if isinstance(path, (str, os.PathLike)):
        return Image.open(path).convert("RGB")

    if isinstance(path, (bytes, bytearray)):
        return Image.open(BytesIO(path)).convert("RGB")

    if isinstance(path, dict):
        if path.get("bytes") is not None:
            return Image.open(BytesIO(path["bytes"])).convert("RGB")
        if path.get("path"):
            return Image.open(path["path"]).convert("RGB")
        if path.get("image") is not None:
            return load_image(path["image"])

    if isinstance(path, Image.Image):
        return path.convert("RGB")

    raise TypeError(f"Unsupported image value type: {type(path)}")


def convert_tensor_to_image(tensor_img):
    img = tensor_img.permute(1, 2, 0)
    # 2. Convert to numpy for matplotlib
    img = img.detach().cpu().numpy()

    return F.to_pil_image(img)

def convert_img_arr_to_tensor(img_arr):
    return torch.from_numpy(img_arr).permute(2, 0, 1)


def unnormalize(tensor):
    """
    Reverses the ImageNet normalization so we can view the image.
    Written by Gemini 3
    """
    # Reverse the math: (pixel * std) + mean
    unnorm_tensor = tensor * STD_TENSOR + MEAN_TENSOR

    # Clip values to [0, 1] to avoid artifacts from floating point math
    return torch.clamp(unnorm_tensor, 0, 1)

#
# IMAGE TRANSFORMATION
#

data_transform_fn = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=False),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(
        size=(224, 224),
        scale=(0.40, 1.0),
        ratio=(0.75, 1.33),
        interpolation=transforms.InterpolationMode.BILINEAR,
        antialias=True
    ),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.Normalize(mean=mean, std=std)
    ])


def _build_global_transform(size=224):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.RandomResizedCrop(
            size=(size, size),
            scale=(0.40, 1.0),
            ratio=(0.75, 1.33),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.Normalize(mean=mean, std=std),
    ])


def _build_local_transform(size=96):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.RandomResizedCrop(
            size=(size, size),
            scale=(0.05, 0.40),
            ratio=(0.75, 1.33),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.Normalize(mean=mean, std=std),
    ])


class BaseProdDataset(Dataset):
    def __init__(self, image_list, transform=None):
        self.image_paths = image_list
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        item = self.image_paths[idx]
        
        if isinstance(item, tuple):
            img_path, label = item
        elif isinstance(item, dict):
            img_path = item.get("image", item)
            label = item.get("label", -1)
        else:
            img_path = item
            label = -1
            
        img = load_image(img_path)

        if self.transform:
            img = self.transform(img)
            
        return img, label


class DINOMultiCropDataset(Dataset):
    """Returns DINO-style global and local crops for one image."""

    def __init__(
        self,
        image_list,
        num_global_crops=2,
        num_local_crops=6,
        global_transform=None,
        local_transform=None,
    ):
        self.image_paths = image_list
        self.num_global_crops = num_global_crops
        self.num_local_crops = num_local_crops
        self.global_transform = global_transform or _build_global_transform()
        self.local_transform = local_transform or _build_local_transform()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        item = self.image_paths[idx]
        if isinstance(item, dict):
            img = load_image(item.get("image", item))
        else:
            img = load_image(item)
        global_crops = [self.global_transform(img) for _ in range(self.num_global_crops)]
        local_crops = [self.local_transform(img) for _ in range(self.num_local_crops)]
        return {
            "global_crops": global_crops,
            "local_crops": local_crops,
        }


def dino_multicrop_collate(batch):
    """Collates a list of crop-dicts into per-view batched tensors."""
    num_global = len(batch[0]["global_crops"])
    num_local = len(batch[0]["local_crops"])

    global_crops = [
        torch.stack([sample["global_crops"][i] for sample in batch], dim=0)
        for i in range(num_global)
    ]
    local_crops = [
        torch.stack([sample["local_crops"][i] for sample in batch], dim=0)
        for i in range(num_local)
    ]

    return {
        "global_crops": global_crops,
        "local_crops": local_crops,
    }


def readData_unlabeled(image_root):
    parquet_files = glob.glob(os.path.join(image_root, "**", "*.parquet"), recursive=True)
    if parquet_files:
        return readData_unlabeled_from_parquet(parquet_files)

    image_list = [
        p for p in glob.glob(os.path.join(image_root, "**", "*.*"), recursive=True)
        if p.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    return sorted(image_list)


def _resolve_column(columns, explicit_name, candidates, required=True):
    if explicit_name is not None:
        if explicit_name not in columns:
            raise ValueError(f"Column '{explicit_name}' not found in parquet columns: {list(columns)}")
        return explicit_name

    for name in candidates:
        if name in columns:
            return name

    if required:
        raise ValueError(
            f"Could not infer required parquet column from candidates {candidates}. "
            f"Available columns: {list(columns)}"
        )
    return None


def readData_unlabeled_from_parquet(
    parquet_paths,
    image_col=None,
    label_col=None,
    path_col=None,
    limit=None,
):
    """Return a list of records that BaseProdDataset/DINOMultiCropDataset can consume.

    Each record is a dict with keys: image, label, path.
    """
    records = []
    image_candidates = ("image", "img", "pixel_values", "image_bytes", "bytes")
    label_candidates = ("label", "labels", "target", "class", "class_id", "y")
    path_candidates = ("path", "image_path", "filepath", "file_name")

    for parquet_path in sorted(parquet_paths):
        frame = pd.read_parquet(parquet_path)
        resolved_image_col = _resolve_column(frame.columns, image_col, image_candidates, required=True)
        resolved_label_col = _resolve_column(frame.columns, label_col, label_candidates, required=False)
        resolved_path_col = _resolve_column(frame.columns, path_col, path_candidates, required=False)

        for _, row in frame.iterrows():
            records.append(
                {
                    "image": row[resolved_image_col],
                    "label": row[resolved_label_col] if resolved_label_col else -1,
                    "path": row[resolved_path_col] if resolved_path_col else None,
                }
            )
            if limit is not None and len(records) >= limit:
                return records

    return records

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data preprocessing script")
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default='./src/LocalSubset/RS_COLOR',
        help="Path to the directory containing unlabeled images"
    )
    args = parser.parse_args()

    unlabeled_files = readData_unlabeled(args.data_dir)
    dataset = BaseProdDataset(image_list=unlabeled_files, transform=data_transform_fn)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    for images, labels in dataloader:
        print(f"Image batch shape: {images.shape}")  
        print(f"Labels: {labels}")        
        break

    dino_dataset = DINOMultiCropDataset(image_list=unlabeled_files)
    dino_loader = DataLoader(
        dino_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=dino_multicrop_collate,
    )

    sample_batch = next(iter(dino_loader))
    print(f"Global views: {len(sample_batch['global_crops'])}")
    print(f"Local views: {len(sample_batch['local_crops'])}")
    print(f"Global crop shape: {sample_batch['global_crops'][0].shape}")
    print(f"Local crop shape: {sample_batch['local_crops'][0].shape}")


# def readData_labeled(image_root):
#     """
#     Read in all labeled AI4Mars images along with their ground truth label for testing
    
#     Args: 
#         image_root: Path to the parent directory with the data which is to be read in
#         GTPaths: List of paths to corresponding ground truth
#     Returns: 
#         imageList: List of tuples shape (filepath,label) with to be indexed during training and testing

#     """

#     return
