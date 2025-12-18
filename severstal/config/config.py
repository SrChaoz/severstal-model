import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
SUBMISSION_DIR = PROJECT_ROOT / 'submission'
CHECKPOINT_DIR = PROJECT_ROOT / 'checkpoints'

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SUBMISSION_DIR, CHECKPOINT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data paths
TRAIN_CSV = RAW_DATA_DIR / 'train.csv'
TEST_CSV = RAW_DATA_DIR / 'sample_submission.csv'
TRAIN_IMAGES_DIR = RAW_DATA_DIR / 'train_images'
TEST_IMAGES_DIR = RAW_DATA_DIR / 'test_images'

# Model configuration
MODEL_CONFIG = {
    'encoder_name': 'efficientnet-b3',
    'encoder_weights': 'imagenet',
    'in_channels': 3,
    'classes': 4,
    'activation': None,  # We'll use sigmoid in training
}

# Training hyperparameters
TRAINING_CONFIG = {
    'img_size': (256, 1600),  # Height x Width
    'batch_size': 4,
    'num_workers': 0,
    'epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'scheduler_patience': 5,
    'scheduler_factor': 0.5,
    'early_stopping_patience': 10,
    'gradient_accumulation_steps': 1,
    'mixed_precision': True,
    'n_folds': 5,
    'seed': 42,
}

# Loss configuration
LOSS_CONFIG = {
    'bce_weight': 0.5,
    'dice_weight': 0.5,
}

# Thresholds for each class (can be tuned)
CLASS_THRESHOLDS = {
    1: 0.5,
    2: 0.5,
    3: 0.5,
    4: 0.5,
}

# Post-processing configuration
POSTPROCESS_CONFIG = {
    'min_area_threshold': 600,  # Minimum area in pixels to keep a prediction
    'use_connected_components': True,
}

# Test Time Augmentation
TTA_CONFIG = {
    'use_tta': True,
    'tta_transforms': ['original', 'horizontal_flip'],
}

# Device configuration
DEVICE = 'cuda'  # Will be set to 'cpu' if CUDA is not available
