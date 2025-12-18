#!/bin/bash

# Severstal Steel Defect Detection - Setup Script

echo "=========================================="
echo "Severstal Steel Defect Detection Setup"
echo "=========================================="

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing requirements..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/raw/train_images
mkdir -p data/raw/test_images
mkdir -p data/processed
mkdir -p checkpoints
mkdir -p submission

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Download Kaggle data and place in data/raw/"
echo "2. Activate environment: source venv/bin/activate"
echo "3. Run EDA: jupyter notebook notebooks/eda.ipynb"
echo "4. Train model: python train/train.py --fold 0"
echo "5. Generate submission: python inference/predict.py --fold 0"
echo ""
