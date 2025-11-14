# Waste Classification System

A comprehensive deep learning project for automated waste classification and recycling management.

## Project Overview

This project implements a state-of-the-art CNN-based system to automatically classify waste materials into 12 different categories for efficient waste management and recycling:

- 🔋 **Battery** - Rechargeable and non-rechargeable batteries
- 🌱 **Biological** - Organic and biodegradable waste
- 🍾 **Brown Glass** - Brown colored glass containers
- 📦 **Cardboard** - Cardboard boxes and paper products
- 👕 **Clothes** - Textile and fabric waste
- 🟢 **Green Glass** - Green colored glass containers
- 🔧 **Metal** - Metal cans, scraps, and materials
- 📰 **Paper** - Paper sheets and documents
- 🥤 **Plastic** - Plastic bottles and containers
- 👠 **Shoes** - Footwear waste
- 🗑️ **Trash** - General waste and miscellaneous items
- ⚪ **White Glass** - Clear and white glass containers

## Project Structure

```
Waste_Classification/
├── src/
│   ├── data/
│   │   └── dataloader.py          # Data loading and preprocessing
│   ├── models/
│   │   ├── model.py               # Model architecture
│   │   ├── trainer.py             # Training loop
│   │   └── evaluator.py           # Evaluation metrics
│   ├── api/
│   │   └── inference.py           # Inference engine
│   └── utils/
│       └── helpers.py             # Utility functions
├── config/
│   └── config.py                  # Configuration management
├── notebooks/
│   └── (exploration notebooks)
├── tests/
│   └── test_model.py              # Unit tests
├── models_saved/                  # Trained model checkpoints
├── logs/                          # Training logs
├── results/                       # Evaluation results
├── app.py                         # Streamlit web application
├── train.py                       # Main training script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Key Features

### 1. **Data Pipeline**
- Automatic dataset loading and exploration
- Data augmentation (rotation, flip, color jitter, crop)
- Train/validation/test split
- Class distribution analysis

### 2. **Model Architecture**
- Transfer learning using pre-trained models (ResNet50, EfficientNet, MobileNet)
- Custom classifier head with batch normalization and dropout
- Layer freezing for efficient fine-tuning
- Support for multiple model architectures

### 3. **Training System**
- Adaptive learning rate scheduling
- Early stopping with patience mechanism
- Model checkpointing and resuming
- Training history logging and visualization

### 4. **Evaluation & Metrics**
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix visualization
- Per-class performance metrics
- Classification reports

### 5. **Inference Engine**
- Single image prediction
- Batch prediction capability
- Top-3 confidence scores
- Directory-based processing

### 6. **Web Interface**
- Interactive Streamlit application
- Single image classification
- Batch processing
- Dataset visualization
- Model information dashboard

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.0+ (for GPU support, optional)
- pip or conda

### Setup

1. Clone or download the project:
```bash
cd Waste_Classification
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows
# or
source venv/bin/activate      # On Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

```bash
python train.py --epochs 50 --batch-size 32 --lr 0.001 --model resnet50
```

**Command-line arguments:**
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--model`: Model architecture (default: resnet50)
  - Options: `resnet50`, `efficientnet`, `mobilenet`
- `--device`: Device to use (default: cuda if available)

### Running the Web Application

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501` with the following features:

**Pages:**
1. **Home** - Project overview and waste categories
2. **Single Image Prediction** - Classify individual waste images
3. **Batch Prediction** - Process multiple images and get statistics
4. **Dataset Statistics** - Explore dataset distribution and information
5. **Model Information** - View model architecture and parameters

### Python API Usage

```python
from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.api.inference import InferenceEngine
from config.config import config

# Load dataset
data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
train_loader, val_loader, test_loader = data_manager.get_dataloaders()

# Create model
model = WasteClassificationModel(num_classes=config.NUM_CLASSES)

# Make predictions
inference_engine = InferenceEngine(model, model_path, config.idx_to_class)
result = inference_engine.predict_single('path/to/image.jpg')
print(f"Predicted: {result['predicted_class']} ({result['confidence']:.2%})")
```

## Configuration

Edit `config/config.py` to customize:

```python
# Dataset
DATASET_PATH = "dataset/garbage_classification"
IMAGE_SIZE = 224
BATCH_SIZE = 32

# Training
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
MODEL_NAME = "resnet50"

# Model
NUM_CLASSES = 12
PRETRAINED = True
```

## Model Performance

After training, evaluation metrics are saved to `results/`:

- `training_history.png` - Training and validation curves
- `confusion_matrix.png` - Confusion matrix heatmap
- `metrics.png` - Per-class metrics visualization

## Dependencies

Key packages:
- `torch` - Deep learning framework
- `torchvision` - Computer vision utilities
- `scikit-learn` - Machine learning tools
- `matplotlib` - Visualization
- `seaborn` - Statistical visualization
- `streamlit` - Web framework
- `Pillow` - Image processing
- `kagglehub` - Dataset downloading

See `requirements.txt` for complete list.

## Development & Testing

Run unit tests:
```bash
python -m pytest tests/
```

## Future Enhancements

- [ ] Multi-GPU training support
- [ ] REST API with FastAPI
- [ ] Docker containerization
- [ ] Real-time camera feed processing
- [ ] Mobile app integration
- [ ] Advanced data augmentation techniques
- [ ] Ensemble model support
- [ ] Explainable AI (LIME/SHAP) integration

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is open source and available for educational and research purposes.

## Author

**Sahithi013**

## Acknowledgments

- Dataset: [Garbage Classification - Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- PyTorch team for the excellent deep learning framework
- Streamlit team for the amazing web framework

## Contact

For questions or support, please open an issue on GitHub.

---

**Made with ❤️ for better waste management**
