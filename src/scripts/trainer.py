import torch
from torch import nn 
import torch.nn.functional as F
from tqdm import tqdm

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))
from src.scripts import Encoder as E


def train(optimizer, epochs, dataloader, numLayers=9, mom=0.9995):
    """
    Function used to train the dino encoder using the Student-Teacher method, for a specified number of epochs.
    
    Args:
        optomizer: (optim.Optimizer) The optomizer to use for training (with parameters already set)
        epochs: (int) number of epochs to train for
        dataloader: (iterable) Provides multiple global and local crops to be used by the student and teacher during training
        numLayers: (int) Number of layers to freeze. All layers afterward will get retrained
        mom= (float) Momentum coefficient for teacher updates.
    Returns:
        None- Trains the model
        TODO: Add outputs (like loss for each epoch) so we can analyze the training process

    """
    #Initialize the Encoder class
    encoder= E.Encoder()

    #Freeze the weights of the student and teacher
    encoder.freezeWts(numLayers)

    #Train based on the number of epoch
    for epoch in range(epochs):
        print('Epoch %d' % (epoch+1))
        print('\nTraining...')
        
        # for S_crop, T_crop in dataloader:
        for S_crop, T_crop in tqdm(dataloader):

            #Forward pass for the student
            studentFeatures=encoder.forward(S_crop)

            # Forward pass for the teacher (SEE TODO inside forward about feeding the teacher through!!)
            with torch.no_grad:
                teacherFeatures=encoder.forward(T_crop)

            #Get the loss
            epoch_loss=encoder.loss(studentFeatures,teacherFeatures)

            #Back propagation
            optimizer.zero_grad()
            epoch_loss.backward()
            optimizer.step()

            #Update the teacher
            encoder.updateTeacher(mom)
