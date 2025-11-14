"""
Main Training Script
Entry point for model training pipeline
"""

import os
import torch
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` imports work from any CWD
ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data.dataloader import DataManager
from src.models.model import WasteClassificationModel
from src.models.trainer import Trainer
from src.models.evaluator import ModelEvaluator
from src.utils.helpers import (setup_logger, plot_training_history, 
                               get_dataset_statistics, print_model_summary)
from config.config import config


def main(args):
    """Main training function"""
    
    # Setup logger
    logger = setup_logger('waste_classifier')
    logger.info("Starting Waste Classification Training")
    
    # Log configuration
    logger.info(f"Configuration: {config.to_dict()}")
    
    # Device
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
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

    # Optionally freeze backbone to speed up CPU training
    if getattr(config, 'FREEZE_BACKBONE', False):
        try:
            model.freeze_backbone()
            logger.info("Backbone frozen (only classifier head will be trained)")
        except Exception:
            logger.warning("Model does not support freezing backbone for the chosen architecture")
    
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
    try:
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=config.NUM_EPOCHS,
            save_dir=config.MODEL_SAVE_DIR
        )
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise
    
    logger.info("Training completed!")
    
    # Plot training history (with error handling)
    try:
        plot_training_history(history, save_path=os.path.join(config.RESULTS_DIR, 'training_history.png'))
    except Exception as e:
        logger.warning(f"Failed to plot training history: {e}")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    try:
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
    except Exception as e:
        logger.warning(f"Evaluation failed: {e}")
    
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
    parser.add_argument('--freeze-backbone', action='store_true',
                       help='Freeze backbone weights and train only classifier head (faster on CPU)')
    parser.add_argument('--image-size', type=int, default=config.IMAGE_SIZE,
                       help='Input image size (square)')
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode: override settings for a fast low-resource run (1 epoch, smaller images)')
    
    args = parser.parse_args()
    
    # Quick mode overrides
    if args.quick:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 32)
        args.image_size = min(args.image_size, 128)

    # Update config
    config.NUM_EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.MODEL_NAME = args.model
    config.DEVICE = args.device
    config.IMAGE_SIZE = args.image_size
    config.FREEZE_BACKBONE = args.freeze_backbone or args.quick
    
    main(args)
