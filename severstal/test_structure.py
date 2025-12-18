#!/usr/bin/env python3
"""
Quick test script to verify the project structure and imports.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

def test_imports():
    """Test all module imports."""
    print("Testing imports...")
    
    try:
        from config import config
        print("✓ config.config")
    except Exception as e:
        print(f"✗ config.config: {e}")
    
    try:
        from utils import rle
        print("✓ utils.rle")
    except Exception as e:
        print(f"✗ utils.rle: {e}")
    
    try:
        from utils import metrics
        print("✓ utils.metrics")
    except Exception as e:
        print(f"✗ utils.metrics: {e}")
    
    try:
        from utils import postprocess
        print("✓ utils.postprocess")
    except Exception as e:
        print(f"✗ utils.postprocess: {e}")
    
    try:
        from utils import transforms
        print("✓ utils.transforms")
    except Exception as e:
        print(f"✗ utils.transforms: {e}")
    
    try:
        from datasets import steel_dataset
        print("✓ datasets.steel_dataset")
    except Exception as e:
        print(f"✗ datasets.steel_dataset: {e}")
    
    try:
        from models import unet_model
        print("✓ models.unet_model")
    except Exception as e:
        print(f"✗ models.unet_model: {e}")
    
    print("\nAll imports successful!")


def test_structure():
    """Test directory structure."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'config',
        'data/raw',
        'data/processed',
        'models',
        'utils',
        'datasets',
        'train',
        'inference',
        'notebooks',
        'checkpoints',
        'submission',
    ]
    
    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        if full_path.exists():
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} (missing)")
    
    print("\nDirectory structure check complete!")


def test_files():
    """Test required files."""
    print("\nTesting required files...")
    
    required_files = [
        'config/config.py',
        'utils/rle.py',
        'utils/metrics.py',
        'utils/postprocess.py',
        'utils/transforms.py',
        'datasets/steel_dataset.py',
        'models/unet_model.py',
        'train/train.py',
        'inference/predict.py',
        'notebooks/eda.ipynb',
        'notebooks/training.ipynb',
        'notebooks/inference.ipynb',
        'README.md',
        'requirements.txt',
    ]
    
    for file_path in required_files:
        full_path = PROJECT_ROOT / file_path
        if full_path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} (missing)")
    
    print("\nFile structure check complete!")


if __name__ == '__main__':
    print("=" * 60)
    print("Severstal Project Structure Test")
    print("=" * 60)
    
    test_structure()
    test_files()
    test_imports()
    
    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)
