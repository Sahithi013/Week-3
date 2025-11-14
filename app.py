"""
Streamlit Web Application for Waste Classification
Interactive interface for model inference and visualization
"""

import streamlit as st
import os
import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Ensure project root is on sys.path so `src` imports work from any CWD
ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
# Ensure config is available to the Streamlit app even if model fails to load
from config.config import config

# Configure Streamlit
st.set_page_config(
    page_title="Waste Classification System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .header {
        color: #2E7D32;
        text-align: center;
        padding: 20px 0;
    }
</style>
""", unsafe_allow_html=True)


def load_model():
    """Load trained model"""
    try:
        from src.models.model import WasteClassificationModel
        from config.config import config
        
        model = WasteClassificationModel(
            num_classes=config.NUM_CLASSES,
            pretrained=False,
            model_name=config.MODEL_NAME
        )
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Try to load checkpoint
        model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            st.success("✓ Model loaded successfully!")
        else:
            st.warning("⚠️ No pre-trained model found. Please train the model first.")
            return None, None
        
        return model, config
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None


def predict_image(image, model, config):
    """Make prediction on image"""
    from torchvision import transforms
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
    
    conf, pred_idx = torch.max(probabilities, 1)
    pred_class = config.WASTE_CLASSES[pred_idx.item()]
    confidence = conf.item()
    
    # Get top-3 predictions
    top3_conf, top3_idx = torch.topk(probabilities, 3, dim=1)
    top3_results = []
    for c, idx in zip(top3_conf[0], top3_idx[0]):
        top3_results.append({
            'class': config.WASTE_CLASSES[idx.item()],
            'confidence': c.item()
        })
    
    return {
        'predicted_class': pred_class,
        'confidence': confidence,
        'top3_predictions': top3_results,
        'all_probabilities': probabilities[0].cpu().numpy()
    }


def main():
    """Main Streamlit app"""
    
    # Header
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<h1 class="header">♻️ Waste Classification System</h1>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page", 
                            ["Home", "Single Image Prediction", "Batch Prediction", 
                             "Dataset Statistics", "Model Information"])
    
    # Load model (do not overwrite the global `config` import)
    model, _ = load_model()
    
    if page == "Home":
        st.markdown("""
        # Welcome to Waste Classification System
        
        This application uses deep learning to automatically classify waste materials 
        into different categories for better waste management and recycling.
        
        ## Features
        - 🖼️ **Single Image Classification**: Upload and classify waste images
        - 📁 **Batch Processing**: Process multiple images at once
        - 📊 **Dataset Visualization**: Explore dataset statistics
        - 🔍 **Model Information**: View model architecture details
        
        ## Waste Categories
        The model can classify waste into 12 categories:
        """)
        
        cols = st.columns(3)
        categories = ["🔋 Battery", "🌱 Biological", "🍾 Brown Glass", 
                     "📦 Cardboard", "👕 Clothes", "🟢 Green Glass",
                     "🔧 Metal", "📰 Paper", "🥤 Plastic",
                     "👠 Shoes", "🗑️ Trash", "⚪ White Glass"]
        
        for idx, cat in enumerate(categories):
            cols[idx % 3].markdown(f"- {cat}")
    
    elif page == "Single Image Prediction":
        st.header("Single Image Prediction")
        
        if model is None:
            st.error("Model not loaded. Please check if the model exists.")
            return
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload Image")
            uploaded_file = st.file_uploader("Choose an image file", 
                                            type=['jpg', 'jpeg', 'png', 'bmp'])
            
            if uploaded_file is not None:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)
                
                if st.button("🔍 Classify Waste", key="predict"):
                    with st.spinner("Classifying..."):
                        result = predict_image(image, model, config)
                    
                    with col2:
                        st.subheader("Prediction Result")
                        
                        # Main prediction
                        st.markdown(f"### Predicted Class: **{result['predicted_class'].upper()}**")
                        st.markdown(f"### Confidence: **{result['confidence']*100:.2f}%**")
                        
                        # Progress bar
                        st.progress(result['confidence'])
                        
                        # Top-3 predictions
                        st.subheader("Top-3 Predictions")
                        for i, pred in enumerate(result['top3_predictions'], 1):
                            st.write(f"{i}. {pred['class']}: {pred['confidence']*100:.2f}%")
            
            else:
                with col2:
                    st.info("👈 Upload an image to get started!")
    
    elif page == "Batch Prediction":
        st.header("Batch Prediction")
        
        if model is None:
            st.error("Model not loaded. Please check if the model exists.")
            return
        
        st.info("Upload multiple images for batch classification")
        
        uploaded_files = st.file_uploader("Choose image files", 
                                         type=['jpg', 'jpeg', 'png', 'bmp'],
                                         accept_multiple_files=True)
        
        if uploaded_files and st.button("🔍 Classify All Images"):
            results = []
            progress_bar = st.progress(0)
            
            for idx, uploaded_file in enumerate(uploaded_files):
                image = Image.open(uploaded_file)
                result = predict_image(image, model, config)
                result['filename'] = uploaded_file.name
                results.append(result)
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            st.success(f"✓ Processed {len(uploaded_files)} images!")
            
            # Display results table
            st.subheader("Results")
            table_data = []
            for result in results:
                table_data.append({
                    'Filename': result['filename'],
                    'Predicted Class': result['predicted_class'],
                    'Confidence': f"{result['confidence']*100:.2f}%"
                })
            
            st.dataframe(table_data)
            
            # Statistics
            st.subheader("Statistics")
            class_counts = {}
            for result in results:
                cls = result['predicted_class']
                class_counts[cls] = class_counts.get(cls, 0) + 1
            
            fig, ax = plt.subplots()
            ax.bar(class_counts.keys(), class_counts.values(), color='steelblue')
            ax.set_ylabel('Count')
            ax.set_xlabel('Waste Class')
            ax.set_title('Distribution of Predictions')
            plt.xticks(rotation=45)
            st.pyplot(fig)
    
    elif page == "Dataset Statistics":
        st.header("Dataset Statistics")
        
        try:
            from src.data.dataloader import DataManager
            
            data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
            class_dist = data_manager.get_class_distribution()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Images", sum(class_dist.values()))
            
            with col2:
                st.metric("Number of Classes", len(class_dist))
            
            with col3:
                avg = sum(class_dist.values()) / len(class_dist)
                st.metric("Avg Images/Class", f"{avg:.0f}")
            
            st.subheader("Class Distribution")
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.bar(class_dist.keys(), class_dist.values(), color='steelblue')
            ax.set_ylabel('Number of Images')
            ax.set_xlabel('Waste Class')
            ax.set_title('Dataset Class Distribution')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")
    
    elif page == "Model Information":
        st.header("Model Information")
        
        if model is not None:
            st.subheader("Model Configuration")
            
            config_dict = {
                'Model Architecture': config.MODEL_NAME,
                'Number of Classes': config.NUM_CLASSES,
                'Image Size': f"{config.IMAGE_SIZE}x{config.IMAGE_SIZE}",
                'Batch Size': config.BATCH_SIZE,
                'Learning Rate': config.LEARNING_RATE,
                'Device': 'GPU' if torch.cuda.is_available() else 'CPU'
            }
            
            for key, value in config_dict.items():
                st.metric(key, value)
            
            st.subheader("Model Architecture")
            with st.expander("View Full Architecture"):
                st.text(str(model))
            
            # Model stats
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Parameters", f"{total_params:,}")
            with col2:
                st.metric("Trainable Parameters", f"{trainable_params:,}")
            with col3:
                st.metric("Non-trainable", f"{total_params - trainable_params:,}")


if __name__ == "__main__":
    main()
