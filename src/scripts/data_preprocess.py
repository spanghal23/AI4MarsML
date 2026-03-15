import cv2
import numpy as np
import torch
import os
import os.path
import glob

import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader

#
# PIPELINE PARAMETERS
#
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

#
# IMAGE INPUT/OUTPUT
#

def load_image(path):
    return Image.open(path)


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
    # Create tensors for mean and std to allow element-wise math
    global mean, std
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    # Reverse the math: (pixel * std) + mean
    unnorm_tensor = tensor * std + mean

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
        else:
            img_path = item
            label = -1
            
        img = load_image(img_path)

        if self.transform:
            img = self.transform(img)
            
        return img, label

if __name__ == "__main__":
    unlabeled_files = readData_unlabeled('/Users/sameer/Documents/CS 7641/CS7641-Group-6-Proposal/src/LocalSubset/RS_COLOR')
    dataset = BaseProdDataset(image_list=unlabeled_files, transform=data_transform_fn)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)

    for images, labels in dataloader:
        print(f"Image batch shape: {images.shape}")  
        print(f"Labels: {labels}")        
        break

def readData_unlabeled(image_root):
#     """
#     Read in all unlabeled BaseProd images to a list to be indexed during training
    
#     Args: 
#         image_root: Path to the parent directory with the data which is to be read in

#     Returns: 
#         imageList: List of filepaths 
#     """

    imageList = [p for p in glob.glob(os.path.join(image_root, '*.*')) 
        if p.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return imageList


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
