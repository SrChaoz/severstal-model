import os
import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import cv2
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.config import *
from datasets.steel_dataset import SteelDataset, prepare_test_df
from models.unet_model import load_model
from utils.transforms import get_test_augmentation, get_tta_transforms
from utils.postprocess import postprocess_predictions, tta_merge
from utils.rle import rle_encode


class Predictor:
    """
    Predictor class for steel defect segmentation.
    """
    
    def __init__(self, checkpoint_path, use_tta=True):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_tta = use_tta
        
        print(f"Using device: {self.device}")
        print(f"Loading model from: {checkpoint_path}")
        
        # Load model
        self.model = load_model(checkpoint_path, device=self.device)
        self.model.eval()
        
        print("Model loaded successfully!")
    
    def prepare_data(self):
        """Prepare test dataloader."""
        # Load test dataframe
        df = prepare_test_df(TEST_CSV)
        
        print(f"Test images: {len(df)}")
        
        # Create dataset
        test_dataset = SteelDataset(
            df=df,
            images_dir=TEST_IMAGES_DIR,
            transform=get_test_augmentation(TRAINING_CONFIG['img_size']),
            mode='test'
        )
        
        # Create dataloader
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=TRAINING_CONFIG['batch_size'],
            shuffle=False,
            num_workers=TRAINING_CONFIG['num_workers'],
            pin_memory=True
        )
    
    def predict_batch(self, images):
        """
        Predict on a batch of images.
        
        Args:
            images: batch of images (B, C, H, W)
            
        Returns:
            predictions: (B, 4, H, W) probability masks
        """
        with torch.no_grad():
            outputs = self.model(images)
            probs = torch.sigmoid(outputs)
        
        return probs
    
    def predict_with_tta(self, image_path):
        """
        Predict with Test Time Augmentation.
        
        Args:
            image_path: path to image
            
        Returns:
            predictions: (4, H, W) probability masks
        """
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get TTA transforms
        tta_transforms = get_tta_transforms(TRAINING_CONFIG['img_size'])
        
        predictions_list = []
        
        for tta_name in TTA_CONFIG['tta_transforms']:
            transform = tta_transforms[tta_name]
            
            # Apply transform
            augmented = transform(image=image)
            img_tensor = augmented['image'].unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                output = self.model(img_tensor)
                prob = torch.sigmoid(output)
            
            # Convert to numpy
            pred = prob.cpu().numpy()[0]  # (4, H, W)
            
            # Reverse augmentation if needed
            if tta_name == 'horizontal_flip':
                pred = pred[:, :, ::-1].copy()
            
            predictions_list.append(pred)
        
        # Merge predictions
        merged_predictions = tta_merge(predictions_list, method='mean')
        
        return merged_predictions
    
    def predict(self):
        """Run prediction on test set."""
        self.prepare_data()
        
        predictions_dict = {}
        
        print("\nStarting prediction...")
        
        pbar = tqdm(self.test_loader, desc="Predicting")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                images = batch['image'].to(self.device)
                image_ids = batch['image_id']
                
                # Predict
                probs = self.predict_batch(images)
                
                # Convert to numpy
                probs_np = probs.cpu().numpy()  # (B, 4, H, W)
                
                # Store predictions
                for i, image_id in enumerate(image_ids):
                    predictions_dict[image_id] = probs_np[i]
                
                # Clear GPU memory periodically
                if batch_idx % 50 == 0 and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"\nError processing batch {batch_idx}: {e}")
                print(f"Image IDs in batch: {batch['image_id']}")
                # Continue with next batch instead of crashing
                continue
        
        return predictions_dict
    
    def create_submission(self, predictions_dict, output_path):
        """
        Create submission CSV from predictions.
        
        Args:
            predictions_dict: dict mapping image_id to predictions (4, H, W)
            output_path: path to save submission.csv
        """
        print("\nCreating submission file...")
        
        submission_rows = []
        
        for image_id, predictions in tqdm(predictions_dict.items(), desc="Encoding RLE"):
            # Post-process predictions
            processed_masks = postprocess_predictions(
                predictions,
                class_thresholds=CLASS_THRESHOLDS,
                min_area=POSTPROCESS_CONFIG['min_area_threshold'],
                use_connected_components=POSTPROCESS_CONFIG['use_connected_components']
            )
            
            # Encode each class
            for class_idx in range(4):
                class_id = class_idx + 1
                mask = processed_masks[class_idx]
                
                # Encode to RLE
                rle = rle_encode(mask)
                
                # Add to submission
                submission_rows.append({
                    'ImageId_ClassId': f'{image_id}_{class_id}',
                    'EncodedPixels': rle if rle else ''
                })
        
        # Create DataFrame
        submission_df = pd.DataFrame(submission_rows)
        
        # Save to CSV
        submission_df.to_csv(output_path, index=False)
        
        print(f"\nSubmission saved to: {output_path}")
        print(f"Total rows: {len(submission_df)}")
        
        # Print statistics
        non_empty = submission_df['EncodedPixels'].apply(lambda x: x != '').sum()
        print(f"Non-empty predictions: {non_empty} / {len(submission_df)} ({non_empty/len(submission_df)*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description='Predict steel defects and create submission')
    parser.add_argument('--checkpoint', type=str, default=None, 
                        help='Path to model checkpoint (default: best_model_fold0.pth)')
    parser.add_argument('--fold', type=int, default=0, 
                        help='Fold number to use if checkpoint not specified')
    parser.add_argument('--no-tta', action='store_true', 
                        help='Disable Test Time Augmentation')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for submission.csv (default: submission/submission.csv)')
    
    args = parser.parse_args()
    
    # Determine checkpoint path
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        checkpoint_path = CHECKPOINT_DIR / f'best_model_fold{args.fold}.pth'
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train a model first or specify a valid checkpoint path.")
        return
    
    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = SUBMISSION_DIR / 'submission.csv'
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create predictor
    predictor = Predictor(
        checkpoint_path=checkpoint_path,
        use_tta=not args.no_tta
    )
    
    # Run prediction
    predictions = predictor.predict()
    
    # Create submission
    predictor.create_submission(predictions, output_path)
    
    print("\nPrediction completed successfully!")


if __name__ == '__main__':
    main()