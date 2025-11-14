"""
Example: Complete Waste Classification Pipeline
This notebook demonstrates the full workflow from data loading to inference
"""

# %%
# Cell 1: Imports and Setup

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.models.trainer import Trainer
from src.models.evaluator import ModelEvaluator
from src.api.inference import InferenceEngine
from src.utils.helpers import (setup_logger, plot_training_history, 
                              get_dataset_statistics, print_model_summary)
from config.config import config

print("✓ All imports successful!")

# %%
# Cell 2: Setup and Configuration

device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger = setup_logger('waste_classifier')

print(f"Device: {device}")
print(f"Dataset Path: {config.DATASET_PATH}")
print(f"Model: {config.MODEL_NAME}")
print(f"Batch Size: {config.BATCH_SIZE}")

# %%
# Cell 3: Load and Explore Dataset

data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
dataset_info = data_manager.load_dataset()

print(f"Classes: {dataset_info['classes']}")
print(f"Total images: {sum([len([f for f in os.listdir(os.path.join(config.DATASET_PATH, cls)) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]) for cls in dataset_info['classes']])}")

# %%
# Cell 4: Dataset Statistics

stats = get_dataset_statistics(data_manager)

print(f"Total Images: {stats['total_images']}")
print(f"Number of Classes: {stats['num_classes']}")
print(f"Average Images per Class: {stats['avg_images_per_class']:.2f}")
print(f"Min Images in Class: {stats['min_images_per_class']}")
print(f"Max Images in Class: {stats['max_images_per_class']}")

print("\nClass Distribution:")
for cls, count in sorted(stats['class_distribution'].items()):
    print(f"  {cls}: {count}")

# %%
# Cell 5: Create Dataloaders

train_loader, val_loader, test_loader = data_manager.get_dataloaders(
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS
)

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")
print(f"Test batches: {len(test_loader)}")

# %%
# Cell 6: Create Model

model = WasteClassificationModel(
    num_classes=config.NUM_CLASSES,
    pretrained=config.PRETRAINED,
    model_name=config.MODEL_NAME
)

print_model_summary(model)

# %%
# Cell 7: Train Model

trainer = Trainer(
    model=model,
    device=device,
    learning_rate=config.LEARNING_RATE,
    optimizer_type=config.OPTIMIZER_TYPE
)

history = trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=config.NUM_EPOCHS,
    save_dir=config.MODEL_SAVE_DIR
)

print("✓ Training completed!")

# %%
# Cell 8: Plot Training History

plot_training_history(history, save_path=os.path.join(config.RESULTS_DIR, 'training_history.png'))

# %%
# Cell 9: Evaluate on Test Set

evaluator = ModelEvaluator(model, device)
eval_results = evaluator.evaluate(test_loader, data_manager.idx_to_class)

print(f"Test Accuracy: {eval_results['accuracy']:.4f}")
print(f"Test Precision: {eval_results['precision']:.4f}")
print(f"Test Recall: {eval_results['recall']:.4f}")
print(f"Test F1-Score: {eval_results['f1']:.4f}")

# %%
# Cell 10: Confusion Matrix

evaluator.plot_confusion_matrix(
    eval_results, 
    data_manager.idx_to_class,
    save_path=os.path.join(config.RESULTS_DIR, 'confusion_matrix.png')
)

# %%
# Cell 11: Per-Class Metrics

evaluator.plot_metrics(
    eval_results,
    data_manager.idx_to_class,
    save_path=os.path.join(config.RESULTS_DIR, 'metrics.png')
)

# %%
# Cell 12: Make Single Prediction

# Create inference engine
inference_engine = InferenceEngine(
    model=model,
    model_path=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt'),
    idx_to_class=data_manager.idx_to_class,
    device=device
)

# Get a test image
test_image_path = os.path.join(config.DATASET_PATH, config.WASTE_CLASSES[0], 
                               os.listdir(os.path.join(config.DATASET_PATH, config.WASTE_CLASSES[0]))[0])

result = inference_engine.predict_single(test_image_path)

print(f"Predicted Class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print("\nTop-3 Predictions:")
for pred in result['top3_predictions']:
    print(f"  {pred['class']}: {pred['confidence']:.2%}")

# %%
# Cell 13: Batch Prediction

from src.api.inference import BatchPredictor

batch_predictor = BatchPredictor(inference_engine)

# Get multiple test images
test_images = []
for i in range(min(5, len(config.WASTE_CLASSES))):
    cls_path = os.path.join(config.DATASET_PATH, config.WASTE_CLASSES[i])
    img_path = os.path.join(cls_path, os.listdir(cls_path)[0])
    test_images.append(img_path)

predictions = inference_engine.predict_batch(test_images)
stats = batch_predictor.get_statistics(predictions)

print(f"Total Images: {stats['total_images']}")
print(f"Average Confidence: {stats['average_confidence']:.2%}")
print(f"Class Distribution:")
for cls, count in stats['class_distribution'].items():
    print(f"  {cls}: {count}")

# %%
print("\n✓ Complete pipeline executed successfully!")
print("\nNext steps:")
print("1. Launch web app: streamlit run app.py")
print("2. Use trained model for production: python train.py")
print("3. Deploy model API: See deployment guide")
