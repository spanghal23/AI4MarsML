import cv2
import numpy as np
import torch
import os
import os.path
import glob

import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F

from PIL import Image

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


# def readData_unlabeled(image_root):
#     """
#     Read in all unlabeled BaseProd images to a list to be indexed during training
    
#     Args: 
#         image_root: Path to the parent directory with the data which is to be read in

#     Returns: 
#         imageList: List of filepaths 

#     """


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
