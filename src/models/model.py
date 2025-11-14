"""
Model Architecture Module
Defines the neural network model for waste classification
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class WasteClassificationModel(nn.Module):
    """CNN Model for Waste Classification using Transfer Learning"""
    
    def __init__(self, num_classes: int = 12, pretrained: bool = True, 
                 model_name: str = 'resnet50'):
        """
        Initialize the model
        
        Args:
            num_classes: Number of waste classes
            pretrained: Whether to use pretrained weights
            model_name: Name of the base model (resnet50, efficientnet, mobilenet)
        """
        super(WasteClassificationModel, self).__init__()
        self.num_classes = num_classes
        self.model_name = model_name
        
        if model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        
        elif model_name == 'efficientnet':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        
        elif model_name == 'mobilenet':
            self.backbone = models.mobilenet_v2(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        
        else:
            raise ValueError(f"Model {model_name} not supported")
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def freeze_backbone(self):
        """Freeze backbone weights for transfer learning"""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone weights"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_layers(self, num_layers: int):
        """
        Freeze first n layers of backbone
        
        Args:
            num_layers: Number of layers to freeze
        """
        layer_count = 0
        for param in self.backbone.parameters():
            if layer_count < num_layers:
                param.requires_grad = False
                layer_count += 1
            else:
                param.requires_grad = True
