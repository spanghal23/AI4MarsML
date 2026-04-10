import os
import glob
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import tv_tensors
from torchvision.transforms import v2

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents))


class AI4MarsSegDataset(Dataset):
    """Loads and syncs images and ground-truth masks for DeepLabV3 semantic segmentation"""

    def __init__(self, image_dir, mask_dir, spatial_transform=None, image_transform=None):
        """Initialize the AI4Mars dataset directories and transformation pipelines"""
        super().__init__()
        
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.spatial_transform = spatial_transform
        self.image_transform = image_transform

        # Grab all standard jpeg/jpg files
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpeg')))
        if not self.image_paths:
            self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.jpg')))

        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        Dictates what a single retrieval from the dataset looks like

        Args:
            idx: (int) Index of the current batch item
        Returns:
            dict: Contains the preprocessed image and label tensors
                -images: Tensor of shape
                -labels: Tensor of shape
        """
        # Match the image filename to the corresponding PNG mask
        img_path = self.image_paths
        filename = os.path.basename(img_path).rsplit('.', 1) + '.png'
        mask_path = os.path.join(self.mask_dir, filename)

        # Load images and masks into memory
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Wrapping the mask ensures spatial transforms use nearest-neighbor interpolation
        img = tv_tensors.Image(img)
        mask = tv_tensors.Mask(mask)

        # Both image and mask receive the exact same crops/flips
        if self.spatial_transform:
            img, mask = self.spatial_transform(img, mask)

        # Apply color jitter and normalization only to the image
        if self.image_transform:
            img = self.image_transform(img)

        # DeepLabV3's cross_entropy loss requires 2D masks of type Long
        mask_tensor = mask.to(torch.long).squeeze(0)

        return {
            'images': img,
            'labels': mask_tensor
        }


if __name__ == "__main__":
    
    # Applied to BOTH images and masks to maintain physical alignment
    spatial_pipeline = v2.Compose()

    # Applied ONLY to the images
    image_pipeline = v2.Compose([
        # Optional: Add color augmentation back in
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        
        # CRITICAL: Convert 0-255 ints to 0.0-1.0 floats
        v2.ToDtype(torch.float32, scale=True),
        
        # Now normalize using ImageNet standards
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Instantiate the dataset
    train_dataset = AI4MarsSegDataset(
        image_dir='./data/merged/images',
        mask_dir='./data/merged/labels',
        spatial_transform=spatial_pipeline,
        image_transform=image_pipeline
    )

    # Initialize the DataLoader
    train_loader = DataLoader(
        train_dataset, 
        batch_size=16, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True
    )

    # Verify the shapes match what the DeepLab training loop expects
    for batch in train_loader:
        images = batch
        labels = batch
        
        print(f"Images: Shape {images.shape}, Type {images.dtype}") 
        print(f"Labels: Shape {labels.shape}, Type {labels.dtype}") 
        
        unique_classes = torch.unique(labels)
        print(f"Unique classes in this batch: {unique_classes.tolist()}")
        
        break