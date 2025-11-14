"""
Model Evaluation and Metrics Module
Provides evaluation metrics and performance analysis
"""

import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, roc_auc_score)
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """Evaluates model performance"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize evaluator
        
        Args:
            model: Neural network model
            device: Device to use
        """
        self.model = model.to(device)
        self.device = device
    
    def evaluate(self, test_loader: DataLoader, idx_to_class: Dict) -> Dict:
        """
        Evaluate model on test set
        
        Args:
            test_loader: Test dataloader
            idx_to_class: Dictionary mapping class indices to names
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        
        # Per-class metrics
        class_report = classification_report(all_labels, all_preds, 
                                            target_names=[idx_to_class[i] for i in range(len(idx_to_class))],
                                            zero_division=0, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm,
            'class_report': class_report,
            'predictions': all_preds,
            'labels': all_labels
        }
    
    def predict(self, image_path: str, transform, idx_to_class: Dict) -> Tuple[str, float]:
        """
        Predict class for single image
        
        Args:
            image_path: Path to image
            transform: Image transformation
            idx_to_class: Dictionary mapping class indices to names
            
        Returns:
            Tuple of (predicted class, confidence)
        """
        from PIL import Image
        
        self.model.eval()
        
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(image)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)
        
        predicted_class = idx_to_class[predicted_idx.item()]
        confidence = confidence.item()
        
        return predicted_class, confidence
    
    def plot_confusion_matrix(self, eval_results: Dict, idx_to_class: Dict, save_path: str = None):
        """
        Plot confusion matrix
        
        Args:
            eval_results: Dictionary with evaluation results
            idx_to_class: Dictionary mapping class indices to names
            save_path: Path to save figure
        """
        cm = eval_results['confusion_matrix']
        class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_metrics(self, eval_results: Dict, idx_to_class: Dict, save_path: str = None):
        """
        Plot per-class metrics
        
        Args:
            eval_results: Dictionary with evaluation results
            idx_to_class: Dictionary mapping class indices to names
            save_path: Path to save figure
        """
        class_report = eval_results['class_report']
        
        classes = [idx_to_class[i] for i in range(len(idx_to_class))]
        precision = [class_report[cls]['precision'] for cls in classes]
        recall = [class_report[cls]['recall'] for cls in classes]
        f1 = [class_report[cls]['f1-score'] for cls in classes]
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(x - width, precision, width, label='Precision')
        ax.bar(x, recall, width, label='Recall')
        ax.bar(x + width, f1, width, label='F1-Score')
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
