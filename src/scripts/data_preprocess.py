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

#
# IMAGE TRANSFORMATION
#

data_transform_fn = transforms.Compose([
    transforms.ToImage(),
    transforms.ToDtype(torch.float32, scale=False),
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    # # transforms.randomresizedcrop() #TODO: decide on the proper parameters for this
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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
