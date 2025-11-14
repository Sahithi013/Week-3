"""
Main Training Script
Entry point for model training pipeline
"""

import os
import torch
import argparse
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.models.trainer import Trainer
from src.models.evaluator import ModelEvaluator
from src.utils.helpers import (setup_logger, plot_training_history, 
                               get_dataset_statistics, print_model_summary)
from config.config import config

# Override dataset path to use local folder if it exists
import os
if os.path.exists('dataset/garbage_classification'):
    config.DATASET_PATH = os.path.abspath('dataset/garbage_classification')


def main(args):
    """Main training function"""
    
    # Setup logger
    logger = setup_logger('waste_classifier')
    logger.info("Starting Waste Classification Training")
    
    # Log configuration
    logger.info(f"Configuration: {config.to_dict()}")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading dataset...")
    data_manager = DataManager(config.DATASET_PATH, config.IMAGE_SIZE)
    
    # Get dataset statistics
    stats = get_dataset_statistics(data_manager)
    logger.info(f"Dataset Statistics: {stats}")
    
    # Get dataloaders
    train_loader, val_loader, test_loader = data_manager.get_dataloaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
    
    # Create model
    logger.info(f"Creating {config.MODEL_NAME} model with {config.NUM_CLASSES} classes...")
    model = WasteClassificationModel(
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        model_name=config.MODEL_NAME
    )
    
    # Print model summary
    print_model_summary(model)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        device=device,
        learning_rate=config.LEARNING_RATE,
        optimizer_type=config.OPTIMIZER_TYPE
    )
    
    # Train model
    logger.info("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.NUM_EPOCHS,
        save_dir=config.MODEL_SAVE_DIR
    )
    
    logger.info("Training completed!")
    
    # Plot training history
    plot_training_history(history, save_path=os.path.join(config.RESULTS_DIR, 'training_history.png'))
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    evaluator = ModelEvaluator(model, device)
    eval_results = evaluator.evaluate(test_loader, data_manager.idx_to_class)
    
    logger.info(f"Test Accuracy: {eval_results['accuracy']:.4f}")
    logger.info(f"Test Precision: {eval_results['precision']:.4f}")
    logger.info(f"Test Recall: {eval_results['recall']:.4f}")
    logger.info(f"Test F1-Score: {eval_results['f1']:.4f}")
    
    # Plot evaluation results
    evaluator.plot_confusion_matrix(eval_results, data_manager.idx_to_class,
                                   save_path=os.path.join(config.RESULTS_DIR, 'confusion_matrix.png'))
    evaluator.plot_metrics(eval_results, data_manager.idx_to_class,
                          save_path=os.path.join(config.RESULTS_DIR, 'metrics.png'))
    
    logger.info("Training pipeline completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Waste Classification Model")
    
    default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    parser.add_argument('--epochs', type=int, default=config.NUM_EPOCHS,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=config.BATCH_SIZE,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=config.LEARNING_RATE,
                       help='Learning rate')
    parser.add_argument('--model', type=str, default=config.MODEL_NAME,
                       help='Model architecture (resnet50, efficientnet, mobilenet)')
    parser.add_argument('--device', type=str, default=default_device,
                       help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Update config
    config.NUM_EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.MODEL_NAME = args.model
    config.DEVICE = args.device
    
    main(args)
