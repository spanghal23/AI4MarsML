import cv2
import numpy as np
import torch
import os
import os.path
import glob

import torchvision.transforms.v2 as transforms
import torchvision.transforms.functional as F

from PIL import Image


def dataTransform(path):
    """
    First step in our pipeline. Should always be used before 
    training to ensure images are of proper size and are adquetely
    augmented ensure proper domain adjustment

    Args: 
        path: Path to image

    Returns:
        image: Torch tensor of standard (224,224) size with transforms applied
        plotImg: image Tensor converted to Pil image for plotting


    """

    img_clrd= Image.open(path)


    #Convert to
    img=img_clrd.convert('L')


    # Define a composition of transforms
    data_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        # transforms.randomresizedcrop() #TODO: decide on the proper parameters for this
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image= data_transform(img)
    plotImg = F.to_pil_image(image)

    return image, plotImg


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
#         GTPaths: List of paths to cooresponding ground truth
#     Returns: 
#         imageList: List of tuples shape (filepath,label) with to be indexed during training and testing

#     """

#     return
