"""
Quick Start Guide for Waste Classification Project
"""

# Step 1: Install Dependencies
# Run: pip install -r requirements.txt

# Step 2: Download Dataset
# The dataset is automatically downloaded in the first notebook cell

# Step 3: Explore Dataset (from AICTE.ipynb)
import os
import matplotlib.pyplot as plt

# The notebook already does this:
# - Lists available waste classes
# - Counts images per class
# - Displays sample images

# Step 4: Train Model
# Run: python train.py --epochs 50 --batch-size 32 --lr 0.001 --model resnet50

# OR

# Use the training code programmatically:
from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.models.trainer import Trainer
from config.config import config
import torch

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load data
data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
train_loader, val_loader, test_loader = data_manager.get_dataloaders(
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS
)

# Create model
model = WasteClassificationModel(
    num_classes=config.NUM_CLASSES,
    pretrained=config.PRETRAINED,
    model_name=config.MODEL_NAME
)

# Train
trainer = Trainer(model, device=device, learning_rate=config.LEARNING_RATE)
history = trainer.train(train_loader, val_loader, num_epochs=config.NUM_EPOCHS)

# Step 5: Evaluate Model
from src.models.evaluator import ModelEvaluator

evaluator = ModelEvaluator(model, device)
results = evaluator.evaluate(test_loader, data_manager.idx_to_class)

print(f"Accuracy: {results['accuracy']:.4f}")
print(f"Precision: {results['precision']:.4f}")
print(f"Recall: {results['recall']:.4f}")
print(f"F1-Score: {results['f1']:.4f}")

# Step 6: Make Predictions
from src.api.inference import InferenceEngine

inference_engine = InferenceEngine(
    model=model,
    model_path=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt'),
    idx_to_class=data_manager.idx_to_class,
    device=device
)

# Single image
result = inference_engine.predict_single('path/to/image.jpg')
print(f"Predicted: {result['predicted_class']} ({result['confidence']:.2%})")

# Step 7: Run Web Application
# streamlit run app.py

print("""
✓ Project setup complete!

Next steps:
1. Train model: python train.py
2. Launch web app: streamlit run app.py
3. Make predictions using the API

For more details, see PROJECT_GUIDE.md
""")
