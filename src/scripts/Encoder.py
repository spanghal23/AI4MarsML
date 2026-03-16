import torch
from torch import nn 
import torch.nn.functional as F

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))


class Encoder(nn.Module):
    """Building off the pretrained DINO backbone + projection head"""

    def __init__(self,indim=384,outdim=256, hidden1=350, hidden2=275):
        """Initialize the DINO backbone"""
        super().__init__()

        #Using DINOv2 ViT-s14 for the teacher and student
        self.dino_student = torch.hub.load('facebookresearch/dinov2', 
                                        'dinov2_vits14', pretrained=True)
        self.dino_teacher = torch.hub.load('facebookresearch/dinov2', 
                                        'dinov2_vits14', pretrained=True)
        
        #Use our freezeWts() to freeze the student and teacher as specifed in the docsting
        self.freezeWts(n=9)

        #Initialize the projection head
        # TODO: What are the good dimensions for our hidden1 and hidden2
        # TODO: Write lines to make sure the projection intakes the same size that our model outputs
        self.projection= nn.Sequential(
            nn.Linear(indim, hidden1),
            nn.GELU(),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Linear(hidden2, outdim)
        )



    def freezeWts(self,n=9):
        """
        Freeze the student's first n layers and freeze all of the teacher weights
        
        Args:
            n: (int) number of student layers to freeze during training
        Return:
            None
        
        """
        #Freeze selected student weights
        for name, param in self.dino_student.named_parameters():
            if "patch_embed" in name:
                param.requires_grad=False
            
            for i in range(n):
                # or "blocks.1" in name or "blocks.2" in name or "blocks.3" in name or "blocks.4" in name or "blocks.5" in name or "blocks.6" in name:
                testName= f"blocks.{i}"
                if testName in name :
                    param.requires_grad=False

        #Freeze all teacher wieghts
        for param in self.dino_teacher.parameters():
            param.requires_grad=False

    def updateTeacher(self, mom=0.9995):
        """
        Updates the teacher weights using an EMA (expected moving average) wrt the student
        Args: 
            mom: (int) momentum coefficient for the teacher
        Returns:
            None
        """

        # Teacher updates using expected moving averge
        for student_param, teacher_param in zip(self.dino_student.parameters(), self.dino_teacher.parameters()):
            teacher_param.data = mom * teacher_param.data + (1 - mom) * student_param.data


    def _extract_tokens(self, backbone, processedImg):
        """Extract CLS and patch-token averages from a DINOv2 backbone output."""
        if hasattr(backbone, "forward_features"):
            features = backbone.forward_features(processedImg)
            cls_token = features["x_norm_clstoken"]
            patch_tokens = features["x_norm_patchtokens"]
            return cls_token, patch_tokens.mean(dim=1)

        tokens = backbone(processedImg)
        cls_token = tokens[:, 0]
        patch_tokens = tokens[:, 1:]
        return cls_token, patch_tokens.mean(dim=1)


    def forward(self, processedImg, use_teacher=False):
        """
        Dictates what a single forward pass through the model looks like

        Args:
            processedImg: (tensor) Preprocessed batch image crops
                shape:[Batch dim, Number of channels, Height, Width]
        Returns:
            norm_proj: normalized student features
                shape: [batch, outdim]

                
        """
        #TODO: Make sure we are able to process batches of images


        backbone = self.dino_teacher if use_teacher else self.dino_student
        cls_token, patch_avg = self._extract_tokens(backbone, processedImg)

        projection = self.projection(patch_avg + cls_token)
        norm_proj = F.normalize(projection, dim=-1)

    
        return norm_proj
    
        # Define the loss function
    def loss(self, student_features, teacher_features, student_temp=0.1, teacher_temp=0.04):
        """
        Compute the loss between the normalized student and teacher features from forward()
        Args:
            x: student features
            y: teacher features

        Returns: 
            loss: loss between them 

        """
        # DINO-style distillation objective on temperature-scaled distributions.
        student_log_probs = F.log_softmax(student_features / student_temp, dim=-1)
        teacher_probs = F.softmax(teacher_features.detach() / teacher_temp, dim=-1)
        return -(teacher_probs * student_log_probs).sum(dim=-1).mean()
