import torch
from tqdm import tqdm
import os
from torch import nn 
import torch.nn.functional as F

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))


class DeepLab(nn.Module):
    """Freeze the weights of the pretrained DeepLabV3 and adding the classifier head"""

    def __init__(self ,checkpoint_path=None):
        """Initialize the DeepLabV3 backbone"""
        super().__init__()

        self.model = torch.hub.load('pytorch/vision:v0.10.0', 'deeplabv3_resnet50', 
                                    pretrained=True, aux_loss=True)
        
 
        # Freeze all the pretrained weights
        for param in self.model.parameters():
            param.requires_grad= False

       #Replace the classifier layers so the model outputs just 4 classes rather than the default (ie. 21)
        self.model.classifier[-1]=  torch.nn.Conv2d(256, 4, kernel_size=1)
        if self.model.aux_classifier is not None: 
            self.model.aux_classifier[-1]=torch.nn.Conv2d(256, 4, kernel_size=1)

        #TODO: Is it necessary to explicitly set all the classifer gradients to True?



        # If a checkpoint is provided, load the weights
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading custom weights from {checkpoint_path}")
            self.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        else:
            print("Loading with original pretrained DeepLabV3 weights")

    def forward(self, processedImg):
        """
        Dictates what a single forward pass through the model looks like

        Args:
            processedImg: (tensor) Preprocessed batch image crops
                -shape:[Batch dim, Number of channels, Height, Width]
        Returns:
            pred: Main logits
                -shape [B, num_classes, H, W]

            aux_pred: Auxilary logits 
                -shape [B, num_classes, H, W]
        """
        #Get the predicted logits for the main and auxilary chanel 
        outputs= self.model(processedImg)
        pred = outputs['out']  

        # Use .get('aux') to handle the possiblity that aux values None
        aux_pred = outputs.get('aux')

        return pred, aux_pred
    
    def loss(self, pred, aux_pred,labels, aux_wt=0.4):
        """
        Compute the loss between the predictions and labels (both main and auxilary)
        Args:
            pred: Predicted logits from the model
            aux_pred: Logits from the auxilary path
            labels: True class indices 
                -shape [B, H, W]
            aux_wt: (float) define how much of the auxilary path is included in the loss


        Returns:
            loss: loss between predictions and labels

        """
        main_loss= F.cross_entropy(pred, labels)
        if aux_pred is not None:
            aux_loss= F.cross_entropy(aux_pred,labels)
            loss= main_loss+ aux_loss*aux_wt
        else:
            loss = main_loss

        return loss


    def TrainingStep(self, epochs, dataloader, optimizer=None, device=None, lr=1e-4,weight_decay=1e-4):
        """
        Function used to train the dino classifier head, for a specified number of epochs.
        
        Args:

            epochs: (int) number of epochs to train for
            dataloader: (iterable) Provides multiple global and local crops to be used by the student and teacher during training
        
        Returns:
            tuple[nn.Module, list[float]]: trained encoder and average loss per epoch

        """


        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"


        epoch_losses = []

        self.to(device)
        # model=DeepLab().to(device)

        # self.train()

        # #Set the Batchnorm modules to eval for the ptretrained stats aren't overwritten
        # for module in self.model.backbone.modules():
        #     if isinstance(module, torch.nn.BatchNorm2d):
        #         module.eval()


        #Is this necessary since we are only leaving the classifier layer to train?
        if optimizer is None:
            trainable_params = [param for param in self.parameters() if param.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=lr,weight_decay=weight_decay)


        #Train based on the number of epoch
        for epoch in range(epochs):
            print('Epoch %d' % (epoch+1))
            print('\nTraining...')
            running_loss = 0.0
            num_steps = 0

            #Explicitly set the model into training mode
            self.train()

            #Set the Batchnorm modules to eval for the ptretrained stats aren't overwritten
            for module in self.model.backbone.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()

            for batch in tqdm(dataloader):
                
                
                images = batch['images'].to(device)
                labels = batch['labels'].to(device)

                # Get the logits from the forward function
                logits, aux_logits=self(images)
                
                # Compute the cross entropy loss from the logits and labels
                loss = self.loss(logits,aux_logits,labels, aux_wt=0.4)
                

                #Back propagate
                optimizer.zero_grad(set_to_none=True) #Improve performance by setting grads to None rather than 0
                loss.backward()
                optimizer.step()


                running_loss += loss.item()
                num_steps += 1

            avg_loss = running_loss / max(num_steps, 1)
            epoch_losses.append(avg_loss)
            print(f"Epoch {epoch + 1} loss: {avg_loss:.6f}")

        return self, epoch_losses


