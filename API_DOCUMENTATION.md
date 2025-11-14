# API Documentation

## Waste Classification System - Complete API Reference

### Table of Contents
1. [Data Loading API](#data-loading-api)
2. [Model API](#model-api)
3. [Training API](#training-api)
4. [Evaluation API](#evaluation-api)
5. [Inference API](#inference-api)
6. [Configuration](#configuration)

---

## Data Loading API

### `DataManager` Class

Manages dataset loading, preprocessing, and dataloader creation.

#### Constructor
```python
DataManager(dataset_path: str, img_size: int = 224)
```

**Parameters:**
- `dataset_path` (str): Root path to dataset
- `img_size` (int): Size to resize images to (default: 224)

#### Methods

##### `load_dataset()`
Loads dataset from directory structure.

**Returns:** Dict with keys:
- `image_paths`: List of image file paths
- `labels`: List of label indices
- `classes`: List of class names
- `class_to_idx`: Dict mapping class names to indices
- `idx_to_class`: Dict mapping indices to class names

**Example:**
```python
data_manager = DataManager('dataset/garbage_classification')
dataset_info = data_manager.load_dataset()
print(dataset_info['classes'])  # ['battery', 'biological', ...]
```

##### `get_dataloaders(batch_size=32, train_split=0.8, num_workers=2)`
Creates train, validation, and test dataloaders.

**Parameters:**
- `batch_size` (int): Batch size (default: 32)
- `train_split` (float): Training data proportion (default: 0.8)
- `num_workers` (int): Number of workers (default: 2)

**Returns:** Tuple of (train_loader, val_loader, test_loader)

**Example:**
```python
train_loader, val_loader, test_loader = data_manager.get_dataloaders(
    batch_size=32,
    num_workers=4
)
```

##### `get_class_distribution()`
Returns class distribution in dataset.

**Returns:** Dict with class names as keys and counts as values

**Example:**
```python
distribution = data_manager.get_class_distribution()
print(distribution)  # {'battery': 945, 'biological': 985, ...}
```

### `WasteDataset` Class

PyTorch Dataset for waste classification.

#### Constructor
```python
WasteDataset(image_paths: List[str], labels: List[int], transform=None)
```

**Parameters:**
- `image_paths`: List of image file paths
- `labels`: List of label indices
- `transform`: Torchvision transforms

---

## Model API

### `WasteClassificationModel` Class

CNN model using transfer learning.

#### Constructor
```python
WasteClassificationModel(num_classes: int = 12, pretrained: bool = True, 
                         model_name: str = 'resnet50')
```

**Parameters:**
- `num_classes` (int): Number of waste classes (default: 12)
- `pretrained` (bool): Use pretrained weights (default: True)
- `model_name` (str): Base architecture - 'resnet50', 'efficientnet', 'mobilenet'

#### Methods

##### `forward(x: torch.Tensor) -> torch.Tensor`
Forward pass through the model.

**Parameters:**
- `x`: Input tensor of shape (batch_size, 3, height, width)

**Returns:** Output logits of shape (batch_size, num_classes)

**Example:**
```python
model = WasteClassificationModel(num_classes=12)
x = torch.randn(4, 3, 224, 224)
output = model(x)  # Shape: (4, 12)
```

##### `freeze_backbone()`
Freezes all backbone parameters for transfer learning.

##### `unfreeze_backbone()`
Unfreezes all backbone parameters.

##### `freeze_layers(num_layers: int)`
Freezes first n layers of backbone.

---

## Training API

### `Trainer` Class

Handles model training, validation, and checkpointing.

#### Constructor
```python
Trainer(model: nn.Module, device: str = 'cuda', learning_rate: float = 0.001, 
        optimizer_type: str = 'adam')
```

**Parameters:**
- `model`: PyTorch model
- `device`: Device to use ('cuda' or 'cpu')
- `learning_rate`: Learning rate
- `optimizer_type`: 'adam' or 'sgd'

#### Methods

##### `train_epoch(train_loader) -> Tuple[float, float]`
Trains for one epoch.

**Returns:** Tuple of (average_loss, accuracy)

##### `validate(val_loader) -> Tuple[float, float]`
Validates model.

**Returns:** Tuple of (average_loss, accuracy)

##### `train(train_loader, val_loader, num_epochs=50, save_dir='models_saved')`
Full training loop.

**Parameters:**
- `train_loader`: Training dataloader
- `val_loader`: Validation dataloader
- `num_epochs`: Number of epochs
- `save_dir`: Directory to save models

**Returns:** Training history dictionary

**Example:**
```python
trainer = Trainer(model, device='cuda', learning_rate=0.001)
history = trainer.train(train_loader, val_loader, num_epochs=50)
```

##### `save_checkpoint(filepath: str)`
Saves model checkpoint.

##### `load_checkpoint(filepath: str)`
Loads model checkpoint.

---

## Evaluation API

### `ModelEvaluator` Class

Evaluates model performance and metrics.

#### Constructor
```python
ModelEvaluator(model: nn.Module, device: str = 'cuda')
```

#### Methods

##### `evaluate(test_loader, idx_to_class) -> Dict`
Evaluates model on test set.

**Returns:** Dict with metrics:
- `accuracy`: Overall accuracy
- `precision`: Weighted precision
- `recall`: Weighted recall
- `f1`: Weighted F1-score
- `confusion_matrix`: Confusion matrix array
- `class_report`: Per-class metrics
- `predictions`: Predicted labels
- `labels`: True labels

**Example:**
```python
evaluator = ModelEvaluator(model, device='cuda')
results = evaluator.evaluate(test_loader, idx_to_class)
print(f"Accuracy: {results['accuracy']:.4f}")
```

##### `predict(image_path, transform, idx_to_class) -> Tuple[str, float]`
Predicts class for single image.

**Returns:** Tuple of (predicted_class, confidence)

##### `plot_confusion_matrix(eval_results, idx_to_class, save_path=None)`
Plots and optionally saves confusion matrix.

##### `plot_metrics(eval_results, idx_to_class, save_path=None)`
Plots per-class metrics.

---

## Inference API

### `InferenceEngine` Class

Performs inference on images.

#### Constructor
```python
InferenceEngine(model, model_path: str, idx_to_class: Dict, 
                device: str = 'cuda')
```

**Parameters:**
- `model`: Model architecture
- `model_path`: Path to trained weights
- `idx_to_class`: Dict mapping indices to class names
- `device`: Device to use

#### Methods

##### `predict_single(image_path: str) -> Dict`
Predicts class for single image.

**Returns:** Dict with:
- `predicted_class`: Predicted waste class
- `confidence`: Confidence score (0-1)
- `top3_predictions`: List of top-3 predictions
- `image_path`: Image path

**Example:**
```python
engine = InferenceEngine(model, 'models_saved/best_model.pt', idx_to_class)
result = engine.predict_single('waste_image.jpg')
print(f"{result['predicted_class']}: {result['confidence']:.2%}")
```

##### `predict_batch(image_paths: List[str]) -> List[Dict]`
Predicts classes for multiple images.

##### `predict_from_directory(directory_path: str) -> Dict`
Predicts classes for all images in directory.

### `BatchPredictor` Class

Batch prediction and analysis.

#### Methods

##### `predict_and_save_results(image_paths, output_file)`
Predicts and saves results to JSON.

##### `get_statistics(predictions) -> Dict`
Gets statistics from predictions.

---

## Configuration

### `Config` Class

Central configuration management.

**Key Attributes:**
```python
# Dataset
DATASET_PATH: str = "dataset/garbage_classification"
IMAGE_SIZE: int = 224
BATCH_SIZE: int = 32
NUM_WORKERS: int = 2

# Training
NUM_EPOCHS: int = 50
LEARNING_RATE: float = 0.001
OPTIMIZER_TYPE: str = "adam"
EARLY_STOPPING_PATIENCE: int = 15

# Model
MODEL_NAME: str = "resnet50"
PRETRAINED: bool = True
NUM_CLASSES: int = 12

# Paths
MODEL_SAVE_DIR: str = "models_saved"
CHECKPOINT_DIR: str = "checkpoints"
LOGS_DIR: str = "logs"
RESULTS_DIR: str = "results"

# Device
DEVICE: str = "cuda"

# Waste Classes
WASTE_CLASSES: List[str] = [12 waste categories]
```

**Example:**
```python
from config.config import config

config.BATCH_SIZE = 64
config.NUM_EPOCHS = 100
config.LEARNING_RATE = 0.0001
```

---

## Utility Functions

### Logging
```python
from src.utils.helpers import setup_logger

logger = setup_logger('my_logger')
logger.info("Starting training...")
```

### Visualization
```python
from src.utils.helpers import plot_training_history, plot_class_distribution

plot_training_history(history, save_path='training_history.png')
plot_class_distribution(class_dist, save_path='class_dist.png')
```

### Dataset Statistics
```python
from src.utils.helpers import get_dataset_statistics

stats = get_dataset_statistics(data_manager)
print(f"Total images: {stats['total_images']}")
print(f"Classes: {stats['num_classes']}")
```

---

## Complete Example

```python
import torch
from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.models.trainer import Trainer
from src.models.evaluator import ModelEvaluator
from src.api.inference import InferenceEngine
from config.config import config

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load data
data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
train_loader, val_loader, test_loader = data_manager.get_dataloaders()

# Create and train model
model = WasteClassificationModel(config.NUM_CLASSES, model_name='resnet50')
trainer = Trainer(model, device=device)
history = trainer.train(train_loader, val_loader, num_epochs=50)

# Evaluate
evaluator = ModelEvaluator(model, device)
results = evaluator.evaluate(test_loader, data_manager.idx_to_class)
print(f"Test Accuracy: {results['accuracy']:.4f}")

# Make predictions
engine = InferenceEngine(model, 'models_saved/best_model.pt', 
                        data_manager.idx_to_class, device)
prediction = engine.predict_single('waste_image.jpg')
print(f"Predicted: {prediction['predicted_class']}")
```
