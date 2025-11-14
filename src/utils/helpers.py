"""
Utilities Module
Helper functions for logging, visualization, and data processing
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict
import logging
import os
from datetime import datetime


def setup_logger(name: str, log_dir: str = 'logs') -> logging.Logger:
    """
    Setup logger for the project
    
    Args:
        name: Logger name
        log_dir: Directory to save logs
        
    Returns:
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # File handler
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    fh = logging.FileHandler(os.path.join(log_dir, f'{name}_{timestamp}.log'))
    fh.setLevel(logging.DEBUG)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def plot_training_history(history: Dict, save_path: str = None):
    """
    Plot training history
    
    Args:
        history: Dictionary with training metrics
        save_path: Path to save figure
    """
    # Check if history has data
    if not history or all(len(v) == 0 for v in history.values()):
        print("Warning: No training history data to plot. Training may not have completed.")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    if history.get('train_loss'):
        ax1.plot(history['train_loss'], label='Train Loss', linewidth=2)
    if history.get('val_loss'):
        ax1.plot(history['val_loss'], label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy
    if history.get('train_acc'):
        ax2.plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    if history.get('val_acc'):
        ax2.plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_class_distribution(class_distribution: Dict, save_path: str = None):
    """
    Plot class distribution
    
    Args:
        class_distribution: Dictionary with class counts
        save_path: Path to save figure
    """
    classes = list(class_distribution.keys())
    counts = list(class_distribution.values())
    
    plt.figure(figsize=(12, 6))
    plt.bar(classes, counts, color='steelblue')
    plt.xlabel('Waste Class')
    plt.ylabel('Number of Images')
    plt.title('Class Distribution in Dataset')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def display_sample_images(images: List, labels: List, class_names: List, 
                         num_samples: int = 9, save_path: str = None):
    """
    Display sample images from dataset
    
    Args:
        images: List of image tensors
        labels: List of label indices
        class_names: List of class names
        num_samples: Number of samples to display
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        img = images[i].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min())  # Normalize to 0-1
        
        axes[i].imshow(img)
        axes[i].set_title(class_names[labels[i]])
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def get_dataset_statistics(data_manager) -> Dict:
    """
    Get detailed dataset statistics
    
    Args:
        data_manager: DataManager instance
        
    Returns:
        Dictionary with statistics
    """
    class_dist = data_manager.get_class_distribution()
    
    total_images = sum(class_dist.values())
    num_classes = len(class_dist)
    
    stats = {
        'total_images': total_images,
        'num_classes': num_classes,
        'class_distribution': class_dist,
        'min_images_per_class': min(class_dist.values()),
        'max_images_per_class': max(class_dist.values()),
        'avg_images_per_class': total_images / num_classes
    }
    
    return stats


def print_model_summary(model) -> None:
    """
    Print model architecture summary
    
    Args:
        model: PyTorch model
    """
    print("Model Architecture:")
    print("=" * 50)
    print(model)
    print("=" * 50)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    print("=" * 50)
