"""
API and Inference Module
Provides API endpoints and inference utilities
"""

import torch
from PIL import Image
from torchvision import transforms
import os
from typing import Dict, Tuple, List
import json


class InferenceEngine:
    """Inference engine for waste classification"""
    
    def __init__(self, model, model_path: str, idx_to_class: Dict, 
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize inference engine
        
        Args:
            model: Model architecture
            model_path: Path to trained model weights
            idx_to_class: Dictionary mapping class indices to names
            device: Device to use
        """
        self.device = device
        self.model = model.to(device)
        self.idx_to_class = idx_to_class
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def predict_single(self, image_path: str) -> Dict:
        """
        Predict waste class for single image
        
        Args:
            image_path: Path to image file
            
        Returns:
            Dictionary with prediction results
        """
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
        
        conf, pred_idx = torch.max(probabilities, 1)
        pred_class = self.idx_to_class[pred_idx.item()]
        confidence = conf.item()
        
        # Get top-3 predictions
        top3_conf, top3_idx = torch.topk(probabilities, 3, dim=1)
        top3_results = []
        for conf, idx in zip(top3_conf[0], top3_idx[0]):
            top3_results.append({
                'class': self.idx_to_class[idx.item()],
                'confidence': round(conf.item(), 4)
            })
        
        return {
            'predicted_class': pred_class,
            'confidence': round(confidence, 4),
            'top3_predictions': top3_results,
            'image_path': image_path
        }
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        Predict waste classes for multiple images
        
        Args:
            image_paths: List of image file paths
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for img_path in image_paths:
            results.append(self.predict_single(img_path))
        return results
    
    def predict_from_directory(self, directory_path: str) -> Dict:
        """
        Predict waste classes for all images in directory
        
        Args:
            directory_path: Path to directory containing images
            
        Returns:
            Dictionary with predictions for all images
        """
        results = {}
        
        for img_file in os.listdir(directory_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif')):
                img_path = os.path.join(directory_path, img_file)
                results[img_file] = self.predict_single(img_path)
        
        return results


class BatchPredictor:
    """Batch prediction and analysis"""
    
    def __init__(self, inference_engine: InferenceEngine):
        """
        Initialize batch predictor
        
        Args:
            inference_engine: InferenceEngine instance
        """
        self.inference_engine = inference_engine
    
    def predict_and_save_results(self, image_paths: List[str], output_file: str):
        """
        Predict and save results to JSON file
        
        Args:
            image_paths: List of image paths
            output_file: Path to save results JSON
        """
        predictions = self.inference_engine.predict_batch(image_paths)
        
        with open(output_file, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Results saved to {output_file}")
    
    def get_statistics(self, predictions: List[Dict]) -> Dict:
        """
        Get statistics from predictions
        
        Args:
            predictions: List of prediction dictionaries
            
        Returns:
            Dictionary with statistics
        """
        class_counts = {}
        conf_scores = []
        
        for pred in predictions:
            cls = pred['predicted_class']
            conf = pred['confidence']
            
            class_counts[cls] = class_counts.get(cls, 0) + 1
            conf_scores.append(conf)
        
        return {
            'total_images': len(predictions),
            'class_distribution': class_counts,
            'average_confidence': sum(conf_scores) / len(conf_scores),
            'min_confidence': min(conf_scores),
            'max_confidence': max(conf_scores)
        }
