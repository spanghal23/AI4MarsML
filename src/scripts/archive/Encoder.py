import torch
import os
from torch import nn 
import torch.nn.functional as F

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))


class Encoder(nn.Module):
    """Building off the pretrained DINO backbone + projection head"""

    def __init__(self, indim=384, outdim=256, hidden1=350, hidden2=275, checkpoint_path=None):
        """Initialize the DINO backbone"""
        super().__init__()

        # Using DINOv2 ViT-s14 for the teacher and student
        self.dino_student = torch.hub.load('facebookresearch/dinov2', 
                                        'dinov2_vits14', pretrained=True)
        self.dino_teacher = torch.hub.load('facebookresearch/dinov2', 
                                        'dinov2_vits14', pretrained=True)
        
        # Use our freezeWts() to freeze the student and teacher as specified in the docstring
        self.freezeWts(n=9)

        # Initialize the projection head
        self.projection = nn.Sequential(
            nn.Linear(indim, hidden1),
            nn.GELU(),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Linear(hidden2, outdim)
        )

        # If a checkpoint is provided, load the weights
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading custom weights from {checkpoint_path}")
            self.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        else:
            print("Loading with original pretrained DINOv2 weights")

    def freezeWts(self, n=9):
        """
        Freeze the student's first n layers and freeze all of the teacher weights
        """
        # Freeze selected student weights
        for name, param in self.dino_student.named_parameters():
            if "patch_embed" in name:
                param.requires_grad = False
            
            for i in range(n):
                testName = f"blocks.{i}"
                if testName in name:
                    param.requires_grad = False

        # Freeze all teacher weights
        for param in self.dino_teacher.parameters():
            param.requires_grad = False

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

    def get_patch_features(self, x):
        """
        Helper for feature extraction (segmentation). 
        Returns raw patch tokens from the student backbone.
        """
        fdict = self.dino_student.forward_features(x)
        return fdict["x_norm_patchtokens"]

    def forward(self, processedImg, use_teacher=False):
        """
        Dictates what a single forward pass through the model looks like

        Args:
            processedImg: (tensor) Preprocessed batch image crops
                shape:[Batch dim, Number of channels, Height, Width]
        Returns:
            norm_proj: normalized student features
        """
        backbone = self.dino_teacher if use_teacher else self.dino_student
        
        # Extract features from the backbone
        fdict = backbone.forward_features(processedImg)
        cls_token = fdict["x_norm_clstoken"]
        patch_avg = fdict["x_norm_patchtokens"].mean(dim=1)

        # Apply the projection head
        projection = self.projection(patch_avg + cls_token)
        norm_proj = F.normalize(projection, dim=-1)
    
        return norm_proj
    
    def loss(self, student_features, teacher_features, student_temp=0.1, teacher_temp=0.04):
        """
        Compute the loss between the normalized student and teacher features from forward()
        Args:
            x: student features
            y: teacher features

        Returns:
            loss: loss between them

        """
        student_log_probs = F.log_softmax(student_features / student_temp, dim=-1)
        teacher_probs = F.softmax(teacher_features.detach() / teacher_temp, dim=-1)
        return -(teacher_probs * student_log_probs).sum(dim=-1).mean()
