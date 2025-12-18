import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.rle import rle_decode


class SteelDataset(Dataset):
    """
    Dataset for Severstal Steel Defect Detection.
    """
    
    def __init__(self, df, images_dir, transform=None, mode='train'):
        """
        Args:
            df: DataFrame with ImageId and EncodedPixels columns
            images_dir: directory with images
            transform: albumentations transform
            mode: 'train' or 'test'
        """
        self.df = df
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.mode = mode
        
        # Get unique image IDs
        if mode == 'train':
            self.image_ids = df['ImageId'].unique().tolist()
        else:
            self.image_ids = df['ImageId'].tolist()
        
        # Original image size (Severstal images are 256x1600)
        self.original_height = 256
        self.original_width = 1600
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        
        # Load image
        image_path = self.images_dir / image_id
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.mode == 'train':
            # Create mask with 4 channels (one per class)
            mask = np.zeros((self.original_height, self.original_width, 4), dtype=np.float32)
            
            # Get all rows for this image
            image_df = self.df[self.df['ImageId'] == image_id]
            
            for _, row in image_df.iterrows():
                class_id = row['ClassId']
                rle = row['EncodedPixels']
                
                # Decode RLE to mask
                class_mask = rle_decode(rle, (self.original_height, self.original_width))
                mask[:, :, class_id - 1] = class_mask
            
            # Apply augmentations
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
                
                # Permute mask to (C, H, W)
                mask = mask.permute(2, 0, 1)
            
            return {
                'image': image,
                'mask': mask,
                'image_id': image_id
            }
        
        else:  # test mode
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            
            return {
                'image': image,
                'image_id': image_id
            }


def prepare_train_df(csv_path):
    """
    Prepare training DataFrame from CSV.
    
    Args:
        csv_path: path to train.csv
        
    Returns:
        DataFrame with columns: ImageId, ClassId, EncodedPixels
    """
    df = pd.read_csv(csv_path)
    
    # Check if columns are already separated
    if 'ImageId' in df.columns and 'ClassId' in df.columns:
        # CSV already has the correct format
        pass
    elif 'ImageId_ClassId' in df.columns:
        # Split ImageId_ClassId into separate columns
        df['ImageId'] = df['ImageId_ClassId'].apply(lambda x: x.split('_')[0])
        df['ClassId'] = df['ImageId_ClassId'].apply(lambda x: int(x.split('_')[1]))
    else:
        raise ValueError("CSV must have either 'ImageId' and 'ClassId' columns or 'ImageId_ClassId' column")
    
    # Fill NaN with empty string for images without defects
    df['EncodedPixels'] = df['EncodedPixels'].fillna('')
    
    return df[['ImageId', 'ClassId', 'EncodedPixels']]


def prepare_test_df(csv_path):
    """
    Prepare test DataFrame from sample submission CSV.
    
    Args:
        csv_path: path to sample_submission.csv
        
    Returns:
        DataFrame with unique ImageId
    """
    df = pd.read_csv(csv_path)
    
    # Check if columns are already separated
    if 'ImageId' in df.columns:
        # CSV already has the correct format
        image_ids = df['ImageId'].unique()
    elif 'ImageId_ClassId' in df.columns:
        # Split ImageId_ClassId into separate columns
        df['ImageId'] = df['ImageId_ClassId'].apply(lambda x: x.split('_')[0])
        image_ids = df['ImageId'].unique()
    else:
        raise ValueError("CSV must have either 'ImageId' or 'ImageId_ClassId' column")
    
    return pd.DataFrame({'ImageId': image_ids})


def create_folds(df, n_folds=5, seed=42):
    """
    Create K-fold splits for cross-validation.
    
    Args:
        df: DataFrame with ImageId column
        n_folds: number of folds
        seed: random seed
        
    Returns:
        DataFrame with additional 'fold' column
    """
    from sklearn.model_selection import KFold
    
    # Get unique image IDs
    unique_images = df['ImageId'].unique()
    
    # Create folds
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    # Assign fold to each image
    image_to_fold = {}
    for fold_idx, (_, val_idx) in enumerate(kf.split(unique_images)):
        for idx in val_idx:
            image_to_fold[unique_images[idx]] = fold_idx
    
    # Add fold column to dataframe
    df['fold'] = df['ImageId'].map(image_to_fold)
    
    return df