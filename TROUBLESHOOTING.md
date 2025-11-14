# Troubleshooting & FAQ

## Frequently Asked Questions

### Installation & Setup

**Q: Getting "ModuleNotFoundError" when importing packages?**
A: Ensure you're in the correct virtual environment:
```bash
# On Windows
.venv\Scripts\activate

# On Linux/Mac
source venv/bin/activate

# Then reinstall
pip install -r requirements.txt
```

**Q: pip install fails with "Could not find a version"?**
A: Try upgrading pip first:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Q: CUDA not found even though I have GPU?**
A: Install CUDA-compatible PyTorch:
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Dataset Issues

**Q: Dataset not found - "FileNotFoundError"?**
A: Ensure dataset structure is correct:
```
dataset/
└── garbage_classification/
    ├── battery/
    ├── biological/
    ├── brown-glass/
    └── ... (other classes)
```

**Q: Dataset download fails?**
A: Try manual download:
```python
import kagglehub
path = kagglehub.dataset_download("mostafaabla/garbage-classification")
print(path)
```

**Q: Out of memory when loading dataset?**
A: Reduce batch size in config:
```python
config.BATCH_SIZE = 16  # Instead of 32
```

### Training Issues

**Q: Training is very slow?**
A: 
- Check if GPU is being used: `nvidia-smi`
- Reduce number of workers: `NUM_WORKERS = 0`
- Use smaller model: `MODEL_NAME = 'mobilenet'`

**Q: CUDA out of memory during training?**
A: 
```python
# Reduce batch size
config.BATCH_SIZE = 8

# Use smaller model
config.MODEL_NAME = 'mobilenet'

# Clear cache
torch.cuda.empty_cache()
```

**Q: Model not improving - loss plateaus?**
A: 
- Increase learning rate: `LEARNING_RATE = 0.01`
- Use different optimizer: `OPTIMIZER_TYPE = 'sgd'`
- Increase epochs: `NUM_EPOCHS = 100`
- Check data - may have quality issues

**Q: NaN loss during training?**
A: 
- Reduce learning rate: `LEARNING_RATE = 0.0001`
- Use gradient clipping (add to trainer)
- Check for corrupted images in dataset

### Model & Inference

**Q: Model predictions always same class?**
A: 
- Model needs more training
- Data imbalance issue
- Learning rate too high

**Q: Inference is slow?**
A: 
```python
# Use smaller model
model = WasteClassificationModel(model_name='mobilenet')

# Use batch processing
predictions = engine.predict_batch(images)

# Quantize model
import torch.quantization
```

**Q: Model accuracy on test set much lower than validation?**
A: 
- Check test set quality
- May have distribution shift
- Consider data augmentation

### Web Application

**Q: Streamlit app not loading?**
A: 
```bash
# Clear cache
rm -rf ~/.streamlit/
streamlit run app.py --logger.level=debug
```

**Q: Upload feature not working?**
A: 
- Check file format (jpg, jpeg, png)
- Check file size (should be < 10MB)
- Browser cache issue - try incognito mode

**Q: App crashes on prediction?**
A: 
```python
# Check model path exists
import os
print(os.path.exists('models_saved/best_model.pt'))

# Check GPU memory
nvidia-smi
```

### Performance

**Q: How to speed up inference?**
A: 
```python
# 1. Use smaller model
model = WasteClassificationModel(model_name='mobilenet')

# 2. Batch predictions
predictions = engine.predict_batch(image_paths)

# 3. Quantization
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# 4. Move to CPU for speed (if single image)
model = model.to('cpu')
```

**Q: How to reduce model size?**
A: 
```python
# Use smaller architecture
MODEL_NAME = 'mobilenet'  # 14MB vs 100MB for ResNet50

# Quantization
torch.quantization.quantize_dynamic(model, ...)

# Pruning
torch.nn.utils.prune.global_unstructured(...)
```

## Troubleshooting Checklist

### Before Training
- [ ] Dataset downloaded and in correct location
- [ ] Virtual environment activated
- [ ] All dependencies installed: `pip list | grep torch`
- [ ] GPU visible: `nvidia-smi` (if using GPU)
- [ ] Config.py updated if needed
- [ ] Sufficient disk space for models (~2GB)

### During Training
- [ ] GPU memory monitored: `nvidia-smi -l 1`
- [ ] Loss decreasing: Check logs
- [ ] Training speed reasonable (~10-20 sec/epoch)
- [ ] No warnings about deprecated functions

### After Training
- [ ] Model checkpoint saved: `ls models_saved/`
- [ ] Evaluation metrics reasonable
- [ ] Confusion matrix shows expected patterns
- [ ] Can load model for inference

### Web Application
- [ ] Model file exists: `ls models_saved/best_model.pt`
- [ ] All imports work: `python -c "from src.models.model import *"`
- [ ] Port 8501 available
- [ ] Browser JavaScript enabled

## Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# In config.py
DEBUG = True
VERBOSE = True
```

## Getting Help

1. **Check logs:**
   ```bash
   cat logs/waste_classifier_*.log
   ```

2. **Test imports:**
   ```python
   python -c "from src.models.model import WasteClassificationModel; print('OK')"
   ```

3. **Verify setup:**
   ```python
   from src.data.dataloader import DataManager
   from config.config import config
   
   dm = DataManager(config.DATASET_PATH)
   dataset_info = dm.load_dataset()
   print(f"Classes: {dataset_info['classes']}")
   ```

4. **Check GPU:**
   ```bash
   nvidia-smi
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## Common Error Messages

### "CUDA out of memory"
**Solution:** Reduce `BATCH_SIZE` or use smaller model

### "No module named 'torch'"
**Solution:** `pip install torch torchvision`

### "FileNotFoundError: dataset not found"
**Solution:** Check `DATASET_PATH` in config.py

### "RuntimeError: Expected all tensors on same device"
**Solution:** Check device consistency - move all tensors to same device

### "AttributeError: 'Config' object has no attribute"
**Solution:** Restart Python, clear cache: `rm -rf __pycache__`

## Performance Benchmarks

Expected performance on GPU (RTX 3090):
- Training time: ~5-10 minutes (50 epochs)
- Inference time: ~50-100ms per image
- Model size: 100MB (ResNet50), 14MB (MobileNet)
- Accuracy: 90-95% (with good data)

## System Requirements

**Minimum:**
- Python 3.8+
- 8GB RAM
- 2GB disk space
- CPU with 4 cores

**Recommended:**
- Python 3.10+
- 16GB RAM
- GPU (NVIDIA with CUDA)
- 10GB disk space (including dataset)

**Ideal:**
- Python 3.11+
- 32GB RAM
- RTX 3090 or better
- 50GB disk space

## Additional Resources

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Streamlit Docs](https://docs.streamlit.io/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [scikit-learn Docs](https://scikit-learn.org/stable/)

## Reporting Issues

When reporting an issue, include:
1. Error message (full traceback)
2. Python version: `python --version`
3. Key packages: `pip show torch`
4. Hardware: `nvidia-smi` output
5. Steps to reproduce
6. System OS (Windows/Linux/Mac)
