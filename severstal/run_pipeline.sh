#!/bin/bash

# Severstal Steel Defect Detection - Complete Pipeline Runner

set -e  # Exit on error

echo "=========================================="
echo "Severstal Steel Defect Detection Pipeline"
echo "=========================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Error: Virtual environment not found!"
    echo "Please run ./setup.sh first"
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Parse arguments
FOLD=${1:-0}
MODE=${2:-train}

echo ""
echo "Configuration:"
echo "  Fold: $FOLD"
echo "  Mode: $MODE"
echo ""

case $MODE in
    train)
        echo "Starting training on fold $FOLD..."
        python train/train.py --fold $FOLD
        ;;
    
    train-all)
        echo "Training all folds..."
        for fold in {0..4}; do
            echo ""
            echo "=========================================="
            echo "Training Fold $fold"
            echo "=========================================="
            python train/train.py --fold $fold
        done
        ;;
    
    predict)
        echo "Generating predictions using fold $FOLD..."
        python inference/predict.py --fold $FOLD
        ;;
    
    predict-no-tta)
        echo "Generating predictions (no TTA) using fold $FOLD..."
        python inference/predict.py --fold $FOLD --no-tta
        ;;
    
    test)
        echo "Testing project structure..."
        python test_structure.py
        ;;
    
    *)
        echo "Unknown mode: $MODE"
        echo ""
        echo "Usage: ./run_pipeline.sh [FOLD] [MODE]"
        echo ""
        echo "Modes:"
        echo "  train         - Train on specified fold (default: 0)"
        echo "  train-all     - Train on all folds (0-4)"
        echo "  predict       - Generate predictions with TTA"
        echo "  predict-no-tta - Generate predictions without TTA"
        echo "  test          - Test project structure"
        echo ""
        echo "Examples:"
        echo "  ./run_pipeline.sh 0 train"
        echo "  ./run_pipeline.sh 0 predict"
        echo "  ./run_pipeline.sh 0 train-all"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "Pipeline completed!"
echo "=========================================="
