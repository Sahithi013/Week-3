"""
Data Loading and Preprocessing Module
Handles dataset loading, augmentation, and preprocessing for waste classification
"""

import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Dict


class WasteDataset(Dataset):
    """Custom Dataset for Waste Classification"""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Initialize dataset
        
        Args:
            image_paths: List of image file paths
            labels: List of corresponding labels
            transform: Image transformations to apply
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item at index
        
        Args:
            idx: Index
            
        Returns:
            Tuple of (image tensor, label)
        """
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label


class DataManager:
    """Manages dataset loading and preprocessing"""
    
    def __init__(self, dataset_path: str, img_size: int = 224):
        """
        Initialize DataManager
        
        Args:
            dataset_path: Path to dataset root directory
            img_size: Size to resize images to
        """
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.classes = []
        self.class_to_idx = {}
        self.idx_to_class = {}
    
    def load_dataset(self) -> Dict:
        """
        Load dataset from directory structure
        
        Returns:
            Dictionary with image paths, labels, and class mappings
        """
        image_paths = []
        labels = []
        
        # Get class directories
        self.classes = sorted([d for d in os.listdir(self.dataset_path) 
                               if os.path.isdir(os.path.join(self.dataset_path, d))])
        
        # Create class to index mapping
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # Load images
        for class_name in self.classes:
            class_path = os.path.join(self.dataset_path, class_name)
            
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                    img_path = os.path.join(class_path, img_file)
                    image_paths.append(img_path)
                    labels.append(self.class_to_idx[class_name])
        
        return {
            'image_paths': image_paths,
            'labels': labels,
            'classes': self.classes,
            'class_to_idx': self.class_to_idx,
            'idx_to_class': self.idx_to_class
        }
    
    def get_dataloaders(self, batch_size: int = 32, 
                       train_split: float = 0.8,
                       num_workers: int = 2) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create train, validation, and test dataloaders
        
        Args:
            batch_size: Batch size for dataloaders
            train_split: Proportion of data for training
            num_workers: Number of workers for data loading
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        dataset_info = self.load_dataset()
        image_paths = dataset_info['image_paths']
        labels = dataset_info['labels']
        
        # Split: 80% train+val, 20% test
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            image_paths, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Split train+val: 80% train, 20% val
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths, train_val_labels, test_size=0.2, 
            random_state=42, stratify=train_val_labels
        )
        
        # Define transforms
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(self.img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_test_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Create datasets
        train_dataset = WasteDataset(train_paths, train_labels, transform=train_transform)
        val_dataset = WasteDataset(val_paths, val_labels, transform=val_test_transform)
        test_dataset = WasteDataset(test_paths, test_labels, transform=val_test_transform)
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                               shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                                shuffle=False, num_workers=num_workers)
        
        return train_loader, val_loader, test_loader
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        Get distribution of classes in dataset
        
        Returns:
            Dictionary with class names and counts
        """
        dataset_info = self.load_dataset()
        labels = dataset_info['labels']
        idx_to_class = dataset_info['idx_to_class']
        
        distribution = {}
        for label in labels:
            class_name = idx_to_class[label]
            distribution[class_name] = distribution.get(class_name, 0) + 1
        
        return distribution
