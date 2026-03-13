import torch
from torch import nn 

#Add src to the cwd
import sys
from pathlib import Path
sys.path.append(str(Path().resolve().parents[0]))
from src.scripts import data_preprocess as dp


class Encoder(nn.module):
    """Building off the pretrained DINO backbone"""

    def __init__(self):
        """Initialize the DINO backbone"""
        #DINOv2 ViT-s14
        self.dino_student = torch.hub.load('facebookresearch/dinov2', 
                                           'dinov2_vits14', pretrained=True)
        self.dino_teacher = torch.hub.load('facebookresearch/dinov2', 
                                           'dinov2_vits14', pretrained=True)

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
            
            for i in n:
                # or "blocks.1" in name or "blocks.2" in name or "blocks.3" in name or "blocks.4" in name or "blocks.5" in name or "blocks.6" in name:
                testName= f"blocks.{i}"
                if testName in name :
                    param.requires_grad=False

        #Freeze all teacher wieghts
        for param in self.dino_teacher.parameters():
            param.requires_grad=False


        #Example code for the teacher updates
        # for student_param, teacher_param in zip(dino_student.parameters(), dino_teacher.parameters()):
        #     teacher_param.data = m * teacher_param.data + (1 - m) * student_param.data
