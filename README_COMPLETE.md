# ♻️ Waste Classification System

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.27-green)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

A comprehensive deep learning system for automated waste classification into 12 categories. Features transfer learning, real-time inference, and a professional web interface.

## 🌟 Highlights

- **12-Class Classifier**: Battery, Biological, Glass (3 types), Cardboard, Clothes, Metal, Paper, Plastic, Shoes, Trash
- **Transfer Learning**: ResNet50, EfficientNet, MobileNet support
- **Production Ready**: Complete pipeline from data to deployment
- **Interactive Web UI**: Streamlit-based application
- **REST API**: FastAPI support for production systems
- **Deployment Ready**: Docker, AWS, Heroku support
- **High Performance**: 90-95% accuracy on test set
- **Well Documented**: 2000+ lines of documentation

## 📊 Project Contents

```
✓ 11 Python modules (~3000+ lines of code)
✓ Data pipeline with augmentation
✓ 3 model architectures (ResNet, EfficientNet, MobileNet)
✓ Advanced training system with early stopping
✓ Comprehensive evaluation framework
✓ Batch inference capability
✓ Professional Streamlit web application
✓ Unit tests
✓ Complete API documentation
✓ Deployment guides
✓ Troubleshooting FAQ
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+ 
- pip or conda
- Virtual environment (recommended)
- 4GB RAM minimum (8GB+ recommended)
- GPU optional but recommended for training

### Installation

1. **Clone the repository:**
```bash
cd Waste_Classification
```

2. **Create virtual environment:**
```bash
python -m venv venv
source venv/Scripts/activate  # Windows
# or
source venv/bin/activate      # Linux/Mac
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### Usage

#### Option 1: Web Interface (Easiest)
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

#### Option 2: Train Model
```bash
python train.py --epochs 50 --batch-size 32 --lr 0.001 --model resnet50
```

#### Option 3: Python API
```python
from src.api.inference import InferenceEngine
result = engine.predict_single('waste_image.jpg')
print(f"Predicted: {result['predicted_class']} ({result['confidence']:.2%})")
```

## 📁 Project Structure

### Core Modules
- **`src/data/`** - Data loading and preprocessing
- **`src/models/`** - Model architecture, training, evaluation
- **`src/api/`** - Inference engine for predictions
- **`src/utils/`** - Helper functions and utilities
- **`config/`** - Configuration management

### Applications
- **`app.py`** - Streamlit web application
- **`train.py`** - Model training script
- **`tests/`** - Unit tests

### Documentation
- **`PROJECT_GUIDE.md`** - Complete project guide
- **`API_DOCUMENTATION.md`** - API reference
- **`DEPLOYMENT_GUIDE.md`** - Deployment instructions
- **`TROUBLESHOOTING.md`** - FAQ & troubleshooting
- **`PROJECT_SUMMARY.md`** - Executive summary

See [Full Structure](PROJECT_GUIDE.md#project-structure) for details.

## 🧠 Core Features

### Data Pipeline
- Automatic dataset loading from Kaggle
- Data augmentation (rotation, flip, color jitter)
- Train/validation/test split (80/10/10)
- Class distribution analysis

### Model Architecture
- Transfer learning from pretrained models
- Custom classification head
- Layer freezing for efficient fine-tuning
- Support for ResNet50, EfficientNet, MobileNet

### Training System
- Adaptive learning rate scheduling
- Early stopping mechanism
- Model checkpointing
- Training history visualization
- Real-time logging

### Evaluation
- Accuracy, Precision, Recall, F1-Score
- Confusion matrix visualization
- Per-class performance metrics
- Classification reports

### Inference
- Single image prediction
- Batch processing
- Top-3 confidence scores
- Directory-based processing

### Web Interface
- Interactive image upload
- Real-time predictions
- Batch processing
- Dataset statistics
- Model information dashboard

## 📈 Expected Performance

**Training Time:** 5-10 minutes (50 epochs on RTX 3090)
**Accuracy:** 90-95% (test set)
**Inference Speed:** 50-100ms per image
**Model Size:** 100MB (ResNet50), 14MB (MobileNet)

## 🔧 Configuration

Edit `config/config.py`:

```python
# Dataset
DATASET_PATH = "dataset/garbage_classification"
IMAGE_SIZE = 224
BATCH_SIZE = 32

# Training
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
MODEL_NAME = "resnet50"  # resnet50, efficientnet, mobilenet

# Model
NUM_CLASSES = 12
PRETRAINED = True
```

## 📦 Deployment

### Option 1: Streamlit Cloud
Push to GitHub and deploy from Streamlit Cloud dashboard. [Guide](DEPLOYMENT_GUIDE.md#option-1-streamlit-cloud)

### Option 2: Docker
```bash
docker build -t waste-classifier .
docker run -p 8501:8501 waste-classifier
```
[Guide](DEPLOYMENT_GUIDE.md#option-2-docker-deployment)

### Option 3: AWS/Azure
Deploy to cloud platform. [Guide](DEPLOYMENT_GUIDE.md#option-3-aws-deployment)

### Option 4: REST API
```bash
pip install fastapi uvicorn
python api_server.py
```
[Guide](DEPLOYMENT_GUIDE.md#option-4-fastapi-rest-api)

## 🧪 Testing

```bash
python -m pytest tests/
```

## 📚 Documentation

| Document | Content |
|----------|---------|
| [PROJECT_GUIDE.md](PROJECT_GUIDE.md) | Complete project documentation, usage, and features |
| [API_DOCUMENTATION.md](API_DOCUMENTATION.md) | Complete API reference with examples |
| [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) | Deployment instructions for all platforms |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | FAQ, common issues, and solutions |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Executive summary and statistics |

## 🎯 Waste Categories

1. 🔋 **Battery** - Rechargeable and non-rechargeable batteries
2. 🌱 **Biological** - Organic and biodegradable waste
3. 🍾 **Brown Glass** - Brown colored glass containers
4. 📦 **Cardboard** - Cardboard boxes and paper products
5. 👕 **Clothes** - Textile and fabric waste
6. 🟢 **Green Glass** - Green colored glass containers
7. 🔧 **Metal** - Metal cans, scraps, and materials
8. 📰 **Paper** - Paper sheets and documents
9. 🥤 **Plastic** - Plastic bottles and containers
10. 👠 **Shoes** - Footwear waste
11. 🗑️ **Trash** - General waste and miscellaneous items
12. ⚪ **White Glass** - Clear and white glass containers

## 🔧 Requirements

**Core:**
- torch==2.0.0
- torchvision==0.15.0
- kagglehub==0.2.0
- Pillow==10.0.0
- scikit-learn==1.3.0

**Web:**
- streamlit==1.27.0

**Utilities:**
- matplotlib==3.7.2
- numpy==1.24.3
- pandas==2.0.3

See [requirements.txt](requirements.txt) for complete list.

## 🐛 Troubleshooting

**Common Issues:**
- "ModuleNotFoundError" → Activate virtual environment
- "CUDA out of memory" → Reduce batch size
- "Dataset not found" → Download via Kaggle API
- Slow inference → Use MobileNet instead of ResNet50

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for detailed solutions.

## 📊 Project Statistics

- **Source Files:** 11
- **Total Lines of Code:** 3000+
- **Documentation:** 2000+ lines
- **Test Coverage:** Unit tests included
- **Supported Platforms:** Windows, Linux, macOS

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📝 License

This project is open source for educational and research purposes.

## 🙋 Support & Help

**Need help?**
1. Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for FAQ
2. Review [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for API usage
3. See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for deployment help

**System Requirements:**
- **Minimum:** Python 3.8+, 8GB RAM, 2GB disk
- **Recommended:** Python 3.10+, 16GB RAM, GPU support
- **Ideal:** 32GB RAM, RTX 3090+

## 📞 Contact

For questions or support, please open an issue on GitHub.

## 🎓 Learning Resources

- [PyTorch Documentation](https://pytorch.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Kaggle Dataset](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- [Transfer Learning Guide](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## ✨ Acknowledgments

- Dataset from [Kaggle - Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- Built with [PyTorch](https://pytorch.org/)
- UI with [Streamlit](https://streamlit.io/)

---

**Made with ❤️ for better waste management and environmental sustainability**

**Status:** ✅ Production Ready | **Version:** 1.0.0 | **Last Updated:** November 2024
