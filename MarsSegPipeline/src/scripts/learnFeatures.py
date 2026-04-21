import torch
from tqdm import tqdm

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))
# from src.scripts import Encoder as E

from torch import nn 
import torch.nn.functional as F

class Classifier(nn.Module):
    """
    Training the classifier head to identify rock, big rock, etc
    See: https://arxiv.org/pdf/2509.00833 for more details
    
    """

    def __init__(self, indim=384, outdim=4, hidden1=64):
        """Initialize the DINO backbone and classifier head"""
        super().__init__()

        # Using DINOv2 ViT-s14 for the teacher and student
        self.dinobackbone = torch.hub.load('facebookresearch/dinov2', 
                                        'dinov2_vits14', pretrained=True)


        # Freeze all backbone's weights
        for param in self.dinobackbone.parameters():
            param.requires_grad = False

        self.dinobackbone.eval()

        # Initialize the classifier head
        # self.classifier = nn.Linear(indim, outdim) #<-- Let's actually try a linear classifer first to avoid overfitting
        self.classifier = nn.Sequential(
            nn.Linear(indim, hidden1),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden1, outdim)
        )


    def forward(self, processedImg):
        """
        Dictates what a single forward pass through the model looks like

        Args:
            processedImg: (tensor) Preprocessed batch image crops
                shape:[Batch dim, Number of channels, Height, Width]
        Returns:
            norm_proj: normalized backbone features
        """
        
        #Need to make sure we have a good mix of intermediate tokens (should we keep all or just a certain selection)
        # cls_token = fdict["x_norm_clstoken"]
        # patch_mean = fdict["x_norm_patchtokens"].mean(dim=1)
        # patch_std = fdict["x_norm_patchtokens"].std(dim=1, unbiased=False) #<--- May help use captures more texture variabilty
        # features = torch.cat([cls_token, patch_mean, patch_std], dim=1)


        # Extract features from the backbone
        fdict = self.dinobackbone.forward_features(processedImg)
        features= fdict["x_norm_patchtokens"]
        
        # Apply the classification head
        norm_feat = F.normalize(features, dim=2)

        logits = self.classifier(norm_feat)
    
        return logits
    

    
def train(epochs, dataloader, optimizer, device=None, lr=1e-4,weight_decay=1e-4):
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
    dino=Classifier().to(device)



    if optimizer is None:
        trainable_params = [param for param in dino.parameters() if param.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr,weight_decay=weight_decay)


    #Train based on the number of epoch
    for epoch in range(epochs):
        print('Epoch %d' % (epoch+1))
        print('\nTraining...')
        running_loss = 0.0
        num_steps = 0
        
        for batch in tqdm(dataloader):
            
            all_views = []
            all_labels = []

            for crop, crop_labels in zip(batch["global_crops"], batch["patch_labels"]):
                all_views.append(crop.to(device))
                all_labels.append(crop_labels.to(device))

            # Concatenate along batch dimension
            views = torch.cat(all_views, dim=0)          # [B, C, H, W]
            labels = torch.cat(all_labels, dim=0)       # [B, N]

    
            logits=dino(views)
            
            # Cross entropy expects [B*N, outdim] and labels [B*N]
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]),
                                   labels.view(-1))
            #Back propagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


            running_loss += loss.item()
            num_steps += 1

        avg_loss = running_loss / max(num_steps, 1)
        epoch_losses.append(avg_loss)
        print(f"Epoch {epoch + 1} loss: {avg_loss:.6f}")

    return dino, epoch_losses


