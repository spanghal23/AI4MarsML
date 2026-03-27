import torch
import os
import os.path
import glob
import argparse
import numpy as np
import random
from io import BytesIO
import pyarrow.parquet as pq

import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F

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
    # Load image from any possible data storage type
    if isinstance(path, (str, os.PathLike)):
        return Image.open(path).convert("RGB")

    if isinstance(path, (bytes, bytearray)):
        return Image.open(BytesIO(path)).convert("RGB")

    # Common parquet/huggingface image struct: {"bytes": ..., "path": ...}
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
    # Change shape
    img = tensor_img.permute(1, 2, 0)
    # Convert to numpy for matplotlib
    img = img.detach().cpu().numpy()

    return F.to_pil_image(img)

def convert_img_arr_to_tensor(img_arr):
    return torch.from_numpy(img_arr).permute(2, 0, 1)


def unnormalize(tensor):
    """Reverses the ImageNet normalization so we can view a post-transform image."""
    # Reverse the math: (pixel * std) + mean
    unnorm_tensor = tensor * STD_TENSOR + MEAN_TENSOR

    # Clip values to [0, 1] to avoid artifacts from floating point math
    return torch.clamp(unnorm_tensor, 0, 1)

#
# IMAGE TRANSFORMATION
#

data_transform_fn = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=True),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    # transforms.RandomHorizontalFlip(),
    # transforms.RandomResizedCrop(
    #     size=(224, 224),
    #     scale=(0.40, 1.0),
    #     ratio=(0.75, 1.33),
    #     interpolation=transforms.InterpolationMode.BILINEAR,
    #     antialias=True
    # ),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.Normalize(mean=mean, std=std)
    ])


def _build_global_transform(size=224,resizedCrop=False):
    if resizedCrop:
        globalTransform= transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            # transforms.RandomResizedCrop(
            #     size=(size, size),
            #     scale=(0.40, 1.0),
            #     ratio=(0.75, 1.33),
            #     interpolation=transforms.InterpolationMode.BILINEAR,
            #     antialias=True,
            # ),
            # transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.Normalize(mean=mean, std=std),
        ])

    return globalTransform

def _build_local_transform(size=96,resizedCrop=False):
    
    if resizedCrop:
        transforms= transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            # transforms.RandomResizedCrop(
            #     size=(size, size),
            #     scale=(0.05, 0.40),
            #     ratio=(0.75, 1.33),
            #     interpolation=transforms.InterpolationMode.BILINEAR,
            #     antialias=True,
            # ),
            # transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.Normalize(mean=mean, std=std),
        ])


    return transforms

class BaseProdDataset(Dataset):
    def __init__(self, parquet_paths, transform=None, image_col="color", limit=None):
        self.parquet_paths = [parquet_paths] if isinstance(parquet_paths, str) else list(parquet_paths)
        self.transform = transform
        self.image_col = image_col
        self.limit = limit
        self.cumulative_sizes = []
        
        total_rows = 0
        for path in self.parquet_paths:
            pf = pq.ParquetFile(path)
            rows_in_file = pf.metadata.num_rows
            
            if self.limit is not None:
                remaining = self.limit - total_rows
                if remaining <= 0:
                    break
                rows_to_add = min(rows_in_file, remaining)
            else:
                rows_to_add = rows_in_file
                
            total_rows += rows_to_add
            self.cumulative_sizes.append(total_rows)

    def __getitem__(self, idx):
        img = self.get_raw_image(idx)
        label = self.get_label(idx)  # TODO: Create this function
        if self.transform:
            img = self.transform(img)
        if random.random() < 0.5:
            img = F.hflip(img)
            label = F.hflip(label)  # flip along width dimension
        return img, label

    def get_label(self, idx):
        mask_path = self.get_mask_path(idx)  # implement to return mask file/path for this image
        mask = Image.open(mask_path)
        mask = mask.resize((16, 16), resample=Image.NEAREST)  # nearest preserves class IDs
        mask_tensor = torch.tensor(np.array(mask), dtype=torch.long)  # [16,16] integer labels
        return mask_tensor

    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0


    def get_raw_image(self, idx):
        file_idx = 0
        for i, size in enumerate(self.cumulative_sizes):
            if idx < size:
                file_idx = i
                break
        
        local_idx = idx if file_idx == 0 else idx - self.cumulative_sizes[file_idx-1]
        path = self.parquet_paths[file_idx]
        
        pf = pq.ParquetFile(path)
        
        rg_idx = 0
        current_rg_start = 0
        for i in range(pf.metadata.num_row_groups):
            rg_num_rows = pf.metadata.row_group(i).num_rows
            if local_idx < current_rg_start + rg_num_rows:
                rg_idx = i
                break
            current_rg_start += rg_num_rows
            
        idx_in_rg = local_idx - current_rg_start
        table = pf.read_row_group(rg_idx, columns=[self.image_col])
        img_data = table[self.image_col][idx_in_rg].as_py()
        return load_image(img_data)
    

class DINOMultiCropDataset(Dataset):
    """Returns DINO-style global and local crops for one image."""

    def __init__(
        self,
        parquet_paths,
        num_global_crops=2,
        num_local_crops=6,
        global_transform=None,
        local_transform=None,
        image_col="color",
        limit=None
    ):
        self.base_dataset = BaseProdDataset(parquet_paths, image_col=image_col, limit=limit)
        self.num_global_crops = num_global_crops
        self.num_local_crops = num_local_crops
        self.global_transform = global_transform or _build_global_transform()
        self.local_transform = local_transform or _build_local_transform()

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        global_crops = [self.global_transform(img) for _ in range(self.num_global_crops)]
        local_crops = [self.local_transform(img) for _ in range(self.num_local_crops)]
        patch_label = label.view(-1)  # flatten 16x16 to get a 256


        return {
            "global_crops": global_crops,
            "local_crops": local_crops,
            "patch_labels": [patch_label for _ in range(self.num_global_crops)]
        }


def dino_multicrop_collate(batch):
    """Collates a list of crop-dicts into per-view batched tensors."""
    num_global = len(batch[0]["global_crops"])
    num_local = len(batch[0]["local_crops"])

    global_crops = [torch.stack([sample["global_crops"][i] for sample in batch], dim=0)
        for i in range(num_global)]
    
    local_crops = [torch.stack([sample["local_crops"][i] for sample in batch], dim=0)
        for i in range(num_local)]
    patch_labels = [torch.stack([sample["patch_labels"][i] for sample in batch], dim=0) for i in range(num_global)]

    return {
        "global_crops": global_crops,
        "local_crops": local_crops,
        "patch_labels": patch_labels
    }


def get_parquet_files(data_dir, specific_files=None):
    """
    Finds parquet files in a directory, optionally filtering by specific filenames.
    """
    all_files = glob.glob(os.path.join(data_dir, "**", "*.parquet"), recursive=True)
    
    if specific_files:
        if isinstance(specific_files, str):
            specific_files = [specific_files]
        return [f for f in all_files if os.path.basename(f) in specific_files]
    
    return sorted(all_files)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data preprocessing script")
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default='./src/LocalSubset/RS_COLOR',
        help="Path to the directory containing parquet files"
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="Specific parquet filenames to load (e.g. train-00009-of-00106.parquet)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit the total number of images to load"
    )
    args = parser.parse_args()

    parquet_files = get_parquet_files(args.data_dir, args.files)
    if not parquet_files:
        print("No parquet files found!")
        exit()
        
    print(f"Loading {len(parquet_files)} parquet files...")
    
    dataset = BaseProdDataset(parquet_paths=parquet_files, transform=data_transform_fn, limit=args.limit)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    for images, labels in dataloader:
        print(f"Image batch shape: {images.shape}")  
        print(f"Labels: {labels}")        
        break

    dino_dataset = DINOMultiCropDataset(parquet_paths=parquet_files, limit=args.limit)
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
