import cv2
import imageio
import numpy as np
import torch

import os
import os.path
import glob

def readData_unlabeled(image_root):
    """
    Read in all unlabeled BaseProd images to a list to be indexed during training
    
    Args: 
        image_root: Path to the parent directory with the data which is to be read in

    Returns: 
        imageList: List of filepaths 

    """
    return

def readData_labeled(image_root):
    """
    Read in all labeled AI4Mars images along with their ground truth label for testing
    
    Args: 
        image_root: Path to the parent directory with the data which is to be read in
        GTPaths: List of paths to cooresponding ground truth
    Returns: 
        imageList: List of filepaths to be indexed during training and testing

    """

    return


def normalizeData(index):
    """
    First step in our pipeline. Should always be used before 
    training to ensure images are of proper size and type

    Args: 
        index: The index of the image to be processed

    Returns:
        image: Torch tensor (type torch.float32) of dimension (C,H,W) 
        label: Torch tensor (type torch.long) of dimension (H,W) 
            Returns: None for unlabled images (BASEPROD)
    """
