"""
Unit Tests for Waste Classification System
"""

import unittest
import torch
import os
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.model import WasteClassificationModel
from config.config import config


class TestModel(unittest.TestCase):
    """Test model architecture"""
    
    def setUp(self):
        """Setup test fixtures"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = WasteClassificationModel(
            num_classes=config.NUM_CLASSES,
            pretrained=False,
            model_name='resnet50'
        ).to(self.device)
    
    def test_model_creation(self):
        """Test model creation"""
        self.assertIsNotNone(self.model)
    
    def test_forward_pass(self):
        """Test forward pass"""
        batch_size = 2
        x = torch.randn(batch_size, 3, config.IMAGE_SIZE, config.IMAGE_SIZE).to(self.device)
        output = self.model(x)
        
        # Check output shape
        self.assertEqual(output.shape, (batch_size, config.NUM_CLASSES))
    
    def test_freeze_backbone(self):
        """Test freezing backbone"""
        self.model.freeze_backbone()
        
        # Check if backbone parameters are frozen
        for param in self.model.backbone.parameters():
            self.assertFalse(param.requires_grad)
    
    def test_unfreeze_backbone(self):
        """Test unfreezing backbone"""
        self.model.freeze_backbone()
        self.model.unfreeze_backbone()
        
        # Check if backbone parameters are unfrozen
        for param in self.model.backbone.parameters():
            self.assertTrue(param.requires_grad)


class TestConfig(unittest.TestCase):
    """Test configuration"""
    
    def test_config_creation(self):
        """Test config creation"""
        self.assertIsNotNone(config)
    
    def test_config_values(self):
        """Test config values"""
        self.assertEqual(config.NUM_CLASSES, 12)
        self.assertEqual(config.IMAGE_SIZE, 224)
        self.assertTrue(config.PRETRAINED)
    
    def test_config_to_dict(self):
        """Test config to dictionary conversion"""
        config_dict = config.to_dict()
        self.assertIn('model_name', config_dict)
        self.assertIn('num_classes', config_dict)


if __name__ == '__main__':
    unittest.main()
