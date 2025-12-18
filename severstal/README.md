# Severstal Steel Defect Detection

Complete PyTorch implementation for the Severstal Steel Defect Detection challenge on Kaggle.

## 📋 Project Overview

This project implements a U-Net segmentation model with EfficientNet-B3 encoder to detect and segment 4 types of steel defects. The solution includes:

- **Model**: U-Net with EfficientNet-B3 backbone (using segmentation_models_pytorch)
- **Loss**: Combined BCE + Dice Loss
- **Augmentation**: Albumentations pipeline
- **Training**: Mixed precision training with AMP, K-fold cross-validation
- **Inference**: Test Time Augmentation (TTA) support
- **Post-processing**: Threshold tuning, small region removal

## 📁 Project Structure

```
severstal/
│
├── config/
│   └── config.py                 # Configuration file
│
├── data/
│   ├── raw/                      # Raw data (train.csv, test images)
│   │   ├── train_images/
│   │   ├── test_images/
│   │   ├── train.csv
│   │   └── sample_submission.csv
│   └── processed/                # Processed data
│
├── models/
│   └── unet_model.py            # U-Net model definition
│
├── utils/
│   ├── rle.py                   # RLE encoding/decoding
│   ├── metrics.py               # Dice coefficient, losses
│   ├── postprocess.py           # Post-processing utilities
│   └── transforms.py            # Albumentations transforms
│
├── datasets/
│   └── steel_dataset.py         # PyTorch Dataset
│
├── train/
│   └── train.py                 # Training script
│
├── inference/
│   └── predict.py               # Inference script
│
├── notebooks/
│   ├── eda.ipynb                # Exploratory Data Analysis
│   ├── training.ipynb           # Training notebook
│   └── inference.ipynb          # Inference notebook
│
├── checkpoints/                  # Model checkpoints
├── submission/                   # Submission files
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations
pip install opencv-python
pip install pandas numpy scikit-learn
pip install matplotlib seaborn
pip install tqdm
pip install jupyter
```

### 2. Download Data

Download the competition data from Kaggle and place it in the `data/raw/` directory:

```
data/raw/
├── train_images/
├── test_images/
├── train.csv
└── sample_submission.csv
```

### 3. Exploratory Data Analysis

```bash
jupyter notebook notebooks/eda.ipynb
```

### 4. Training

**Option 1: Using Python script**

```bash
# Train on fold 0
python train/train.py --fold 0

# Train on all folds
for fold in {0..4}; do
    python train/train.py --fold $fold
done
```

**Option 2: Using Jupyter notebook**

```bash
jupyter notebook notebooks/training.ipynb
```

### 5. Inference

**Option 1: Using Python script**

```bash
# Generate submission using best model from fold 0
python inference/predict.py --fold 0

# Use specific checkpoint
python inference/predict.py --checkpoint checkpoints/best_model_fold0.pth

# Disable TTA for faster inference
python inference/predict.py --fold 0 --no-tta
```

**Option 2: Using Jupyter notebook**

```bash
jupyter notebook notebooks/inference.ipynb
```

The submission file will be saved to `submission/submission.csv`.

## ⚙️ Configuration

All configuration is centralized in `config/config.py`:

### Model Configuration
- **Encoder**: EfficientNet-B3
- **Architecture**: U-Net
- **Input channels**: 3 (RGB)
- **Output classes**: 4 (one per defect type)

### Training Configuration
- **Image size**: 256 x 1600
- **Batch size**: 8
- **Learning rate**: 1e-4
- **Epochs**: 50
- **Mixed precision**: Enabled
- **K-folds**: 5

### Loss Configuration
- **BCE weight**: 0.5
- **Dice weight**: 0.5

### Thresholds (tunable)
```python
CLASS_THRESHOLDS = {
    1: 0.5,
    2: 0.5,
    3: 0.5,
    4: 0.5,
}
```

## 📊 Model Architecture

```
Input (3, 256, 1600)
    ↓
EfficientNet-B3 Encoder
    ↓
U-Net Decoder
    ↓
Output (4, 256, 1600)
    ↓
Sigmoid Activation
    ↓
Post-processing
    ↓
RLE Encoding
```

## 🎯 Training Pipeline

1. **Data Loading**: Load images and decode RLE masks
2. **Augmentation**: Apply Albumentations transforms
3. **Forward Pass**: U-Net prediction with mixed precision
4. **Loss Calculation**: Combined BCE + Dice loss
5. **Backward Pass**: Gradient computation and optimization
6. **Validation**: Calculate Dice coefficient per class
7. **Checkpointing**: Save best model based on validation Dice

## 🔍 Inference Pipeline

1. **Load Model**: Load trained checkpoint
2. **Test Time Augmentation**: Apply TTA transforms (optional)
3. **Prediction**: Generate probability masks
4. **Post-processing**:
   - Apply class-specific thresholds
   - Remove small regions (< 600 pixels)
   - Connected components filtering
5. **RLE Encoding**: Encode masks to RLE format
6. **Submission**: Generate CSV file

## 📈 Metrics

- **Training**: Combined BCE + Dice Loss
- **Validation**: Dice Coefficient (overall and per-class)

## 🛠️ Advanced Usage

### Custom Thresholds

Edit `config/config.py`:

```python
CLASS_THRESHOLDS = {
    1: 0.45,  # Lower threshold for class 1
    2: 0.55,  # Higher threshold for class 2
    3: 0.50,
    4: 0.50,
}
```

### Custom Augmentations

Edit `utils/transforms.py` to add/modify augmentations.

### Ensemble Predictions

```python
# Average predictions from multiple folds
predictions_fold0 = predictor0.predict()
predictions_fold1 = predictor1.predict()

# Merge predictions
for image_id in predictions_fold0:
    predictions_fold0[image_id] = (predictions_fold0[image_id] + predictions_fold1[image_id]) / 2
```

## 📝 Notes

- The original image size is 256x1600 pixels
- Each image can have 0-4 defect types
- RLE encoding is 1-indexed (starts from 1, not 0)
- Empty predictions should be represented as empty string in submission

## 🐛 Troubleshooting

**CUDA Out of Memory**
- Reduce batch size in `config/config.py`
- Disable mixed precision: `python train/train.py --no-amp`

**Slow Training**
- Reduce image size
- Reduce number of workers
- Use smaller encoder (e.g., efficientnet-b0)

**Poor Performance**
- Tune class thresholds
- Adjust loss weights
- Increase training epochs
- Use more augmentations

## 📚 References

- [Severstal: Steel Defect Detection (Kaggle)](https://www.kaggle.com/c/severstal-steel-defect-detection)
- [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch)
- [Albumentations](https://albumentations.ai/)

## 📄 License

MIT License
