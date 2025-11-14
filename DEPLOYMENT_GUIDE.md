# Deployment Guide

## Deploying Waste Classification Model

### Option 1: Streamlit Cloud (Recommended for quick deployment)

#### Prerequisites
- GitHub account
- Streamlit Cloud account (free)
- Project pushed to GitHub

#### Steps

1. **Push project to GitHub:**
```bash
git add .
git commit -m "Add waste classification project"
git push origin main
```

2. **Create `streamlit_config.yaml` in `.streamlit/` folder:**
```yaml
[client]
showErrorDetails = true

[logger]
level = "info"

[theme]
primaryColor = "#2E7D32"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"
```

3. **Deploy to Streamlit Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click "New app"
   - Select your GitHub repo, branch, and `app.py` file
   - Click "Deploy"

### Option 2: Docker Deployment

#### Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose port
EXPOSE 8501

# Run app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

#### Create `.dockerignore`:
```
.git
.gitignore
__pycache__
*.pyc
.pytest_cache
.venv
venv
dataset/
models_saved/
logs/
```

#### Build and Run:
```bash
# Build image
docker build -t waste-classifier:latest .

# Run container
docker run -p 8501:8501 waste-classifier:latest
```

Access at: `http://localhost:8501`

### Option 3: AWS Deployment

#### Using AWS EC2:

1. **Launch EC2 instance:**
   - AMI: Ubuntu 22.04 LTS
   - Instance type: t3.medium (minimum)
   - Security groups: Allow ports 8501 (Streamlit), 22 (SSH)

2. **Connect and setup:**
```bash
# Connect to instance
ssh -i your-key.pem ubuntu@your-instance-ip

# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install Python and dependencies
sudo apt-get install -y python3-pip python3-venv

# Clone repo
git clone https://github.com/yourusername/waste-classification.git
cd waste-classification

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install packages
pip install -r requirements.txt

# Run Streamlit
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

3. **Keep running in background:**
```bash
# Using tmux
tmux new -d -s streamlit "streamlit run app.py --server.port 8501"

# Or using systemd service
sudo nano /etc/systemd/system/streamlit.service
```

### Option 4: FastAPI REST API

#### Create `api_server.py`:
```python
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
from PIL import Image
from io import BytesIO
import os

from src.models.model import WasteClassificationModel
from src.api.inference import InferenceEngine
from config.config import config

app = FastAPI(title="Waste Classification API")

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = WasteClassificationModel(config.NUM_CLASSES, model_name=config.MODEL_NAME)
inference_engine = InferenceEngine(
    model=model,
    model_path=os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt'),
    idx_to_class={i: cls for i, cls in enumerate(config.WASTE_CLASSES)},
    device=device
)

@app.get("/health")
async def health():
    return {"status": "OK", "model": config.MODEL_NAME}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert('RGB')
        
        # Save temporarily
        temp_path = '/tmp/temp_image.jpg'
        image.save(temp_path)
        
        # Predict
        result = inference_engine.predict_single(temp_path)
        
        return {
            "success": True,
            "predicted_class": result['predicted_class'],
            "confidence": float(result['confidence']),
            "top3_predictions": result['top3_predictions']
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

#### Run API:
```bash
pip install fastapi uvicorn
python api_server.py
```

API will be available at: `http://localhost:8000`
Docs: `http://localhost:8000/docs`

### Option 5: Heroku Deployment

#### Create `Procfile`:
```
web: streamlit run app.py --server.port=$PORT --server.address 0.0.0.0
```

#### Deploy:
```bash
# Login to Heroku
heroku login

# Create app
heroku create your-app-name

# Push to Heroku
git push heroku main

# View logs
heroku logs --tail
```

## Performance Optimization

### Model Optimization

```python
import torch

# Quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# ONNX Export
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy_input, "model.onnx")
```

### Batch Processing

```python
# Process multiple images efficiently
batch_size = 64
predictions = inference_engine.predict_batch(image_paths, batch_size=batch_size)
```

### Caching

```python
import streamlit as st

@st.cache_resource
def load_model():
    # Load model once and cache
    return InferenceEngine(...)
```

## Monitoring

### Application Metrics
- Model accuracy
- Inference time
- API response time
- Error rates

### Tools
- Prometheus for metrics collection
- Grafana for visualization
- ELK Stack for logging

## Troubleshooting

### Common Issues

1. **GPU Memory Error:**
   - Reduce batch size
   - Use smaller model (MobileNet instead of ResNet)
   - Enable mixed precision training

2. **Slow Inference:**
   - Use model quantization
   - Use ONNX Runtime
   - Increase batch size for batch processing

3. **Memory Leak:**
   - Ensure models are properly unloaded
   - Use context managers for resource cleanup

## Security

- Use environment variables for sensitive data
- Validate input file sizes
- Implement rate limiting
- Use HTTPS for API endpoints
- Sanitize file uploads

## Maintenance

- Monitor model performance
- Retrain periodically with new data
- Keep dependencies updated
- Regular backups
- Version control for models
