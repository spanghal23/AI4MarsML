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


def normalizeData(datalist,index):
    """
    First step in our pipeline. Should always be used before 
    training to ensure images are of proper size and type

    Args: 
        datalist: List of the paths from readData_unlabeled or readData_labeled
        index: The index of the image to be processed

    Returns:
        image: Torch tensor (type torch.float32) of dimension (C,H,W) 
        label: Torch tensor (type torch.long) of dimension (H,W) 
            Returns: None for unlabled images (BASEPROD)
    """
    #Grab the image data
    data= datalist[index]

    # Try and except to deal with labeled and unlabled data
    try:
        img= cv2.imread(data[0])
        label= cv2.imread(data[1])

        # convert image from BGR order to RGB order
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  
        label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)


        ### Normalize the image to a range [0, 255]
        # Create a blank target array
        normImg = np.zeros(img.shape)
        normLabel = np.zeros(label.shape)
        cv2.normalize(img, normImg, 0, 255, cv2.NORM_MINMAX)
        cv2.normalize(label, normLabel, 0, 255, cv2.NORM_MINMAX)


        # Convert the normalized images to floats
        normalized_img = np.float32(normImg)
        normalized_label = normLabel.astype(np.int64)

        ### Resize the image to be a square (256,256) for training
        image = cv2.resize(normalized_img, (256,256))
        label = cv2.resize(normalized_label, (256,256))

    except:
        img= cv2.imread(data[0])


        # convert image from BGR order to RGB order
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  


        ### Normalize the image to a range [0, 255]
        # Create a blank target array
        normImg = np.zeros(img.shape)
        cv2.normalize(img, normImg, 0, 255, cv2.NORM_MINMAX)


        # Convert the normalized image to floats
        normalized_img = np.float32(normImg)


        ### Resize the image to be a square (256,256) for training
        image = cv2.resize(normalized_img, (256,256))

    return image, label