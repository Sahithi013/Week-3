"""
Model Training Module
Handles model training, validation, and checkpointing
"""

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
import os
from typing import Dict, Tuple, Optional
import json
from datetime import datetime


class Trainer:
    """Trainer class for model training and evaluation"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 learning_rate: float = 0.001, optimizer_type: str = 'adam'):
        """
        Initialize trainer
        
        Args:
            model: Neural network model
            device: Device to use (cuda or cpu)
            learning_rate: Learning rate
            optimizer_type: Type of optimizer (adam or sgd)
        """
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        
        # Initialize optimizer using only parameters that require gradients
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if optimizer_type == 'adam':
            self.optimizer = Adam(trainable_params, lr=learning_rate)
        else:
            self.optimizer = SGD(trainable_params, lr=learning_rate, momentum=0.9)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Scheduler (avoid passing `verbose` for maximum compatibility)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5,
                          patience=5)
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        """
        Train for one epoch
        
        Args:
            train_loader: Training dataloader
            
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def validate(self, val_loader) -> Tuple[float, float]:
        """
        Validate model
        
        Args:
            val_loader: Validation dataloader
            
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, num_epochs: int = 50, 
              save_dir: str = 'models_saved') -> Dict:
        """
        Full training loop
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            num_epochs: Number of epochs to train
            save_dir: Directory to save best model
            
        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)
        best_val_acc = 0
        patience_counter = 0
        max_patience = 15
        
        print(f"Training on {self.device}")
        
        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}] '
                      f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
                      f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pt'))
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return self.history
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        print(f"Model loaded from {filepath}")
