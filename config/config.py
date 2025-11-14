"""
Configuration Module
Central configuration management for the project
"""

import os
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Config:
    """Configuration for waste classification project"""
    
    # Dataset
    DATASET_PATH: str = "datasets/garbage_classification"
    IMAGE_SIZE: int = 224
    BATCH_SIZE: int = 32
    NUM_WORKERS: int = 2
    
    # Training
    NUM_EPOCHS: int = 50
    LEARNING_RATE: float = 0.001
    OPTIMIZER_TYPE: str = "adam"  # adam or sgd
    WEIGHT_DECAY: float = 1e-5
    EARLY_STOPPING_PATIENCE: int = 15
    
    # Model
    MODEL_NAME: str = "mobilenet"  # resnet50, efficientnet, mobilenet
    PRETRAINED: bool = True
    NUM_CLASSES: int = 12
    
    # Data splits
    TRAIN_SPLIT: float = 0.8
    VAL_SPLIT: float = 0.1
    TEST_SPLIT: float = 0.1
    
    # Paths
    MODEL_SAVE_DIR: str = "models_saved"
    CHECKPOINT_DIR: str = "checkpoints"
    LOGS_DIR: str = "logs"
    RESULTS_DIR: str = "results"
    
    # Device
    DEVICE: str = "cuda"  # cuda or cpu
    
    # Waste classes
    WASTE_CLASSES: List[str] = None
    
    def __post_init__(self):
        """Post-initialization setup"""
        # Priority 1: Check local dataset folder first (user-downloaded)
        local_path = os.path.abspath(os.path.join(os.getcwd(), 'datasets', 'garbage_classification'))
        if os.path.exists(local_path):
            self.DATASET_PATH = local_path
        # Priority 2: Environment variable
        elif 'DATASET_PATH' in os.environ:
            self.DATASET_PATH = os.environ['DATASET_PATH']
        # Priority 3: Use whatever is set (may be kagglehub cache or relative path)
        else:
            self.DATASET_PATH = os.path.abspath(self.DATASET_PATH)
        
        if self.WASTE_CLASSES is None:
            self.WASTE_CLASSES = [
                'battery', 'biological', 'brown-glass', 'cardboard', 
                'clothes', 'green-glass', 'metal', 'paper', 'plastic', 
                'shoes', 'trash', 'white-glass'
            ]
        
        # Create necessary directories
        for directory in [self.MODEL_SAVE_DIR, self.CHECKPOINT_DIR, 
                         self.LOGS_DIR, self.RESULTS_DIR]:
            os.makedirs(directory, exist_ok=True)
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            'dataset_path': self.DATASET_PATH,
            'image_size': self.IMAGE_SIZE,
            'batch_size': self.BATCH_SIZE,
            'num_epochs': self.NUM_EPOCHS,
            'learning_rate': self.LEARNING_RATE,
            'model_name': self.MODEL_NAME,
            'num_classes': self.NUM_CLASSES,
            'optimizer_type': self.OPTIMIZER_TYPE,
            'device': self.DEVICE
        }


# Default configuration instance
config = Config()

