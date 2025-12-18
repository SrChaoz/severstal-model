import os
import sys
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.config import *
from datasets.steel_dataset import SteelDataset, prepare_train_df, create_folds
from models.unet_model import create_model, save_checkpoint
from utils.metrics import CombinedLoss, calculate_metrics
from utils.transforms import get_training_augmentation, get_validation_augmentation


class Trainer:
    """
    Trainer class for steel defect segmentation.
    """
    
    def __init__(self, fold=0, use_amp=True):
        self.fold = fold
        self.use_amp = use_amp
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        print(f"Training fold: {fold}")
        
        # Create model
        self.model = create_model().to(self.device)
        
        # Create loss function
        self.criterion = CombinedLoss(
            bce_weight=LOSS_CONFIG['bce_weight'],
            dice_weight=LOSS_CONFIG['dice_weight']
        )
        
        # Create optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=TRAINING_CONFIG['learning_rate'],
            weight_decay=TRAINING_CONFIG['weight_decay']
        )
        
        # Create scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=TRAINING_CONFIG['scheduler_patience'],
            factor=TRAINING_CONFIG['scheduler_factor']
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if use_amp else None
        

        
        # Best metric tracking
        self.best_dice = 0.0
        self.best_epoch = 0
        self.epochs_without_improvement = 0
    
    def prepare_data(self):
        """Prepare train and validation dataloaders."""
        # Load and prepare dataframe
        df = prepare_train_df(TRAIN_CSV)
        df = create_folds(df, n_folds=TRAINING_CONFIG['n_folds'], seed=TRAINING_CONFIG['seed'])
        
        # Split into train and validation
        train_df = df[df['fold'] != self.fold].reset_index(drop=True)
        val_df = df[df['fold'] == self.fold].reset_index(drop=True)
        
        print(f"Train images: {train_df['ImageId'].nunique()}")
        print(f"Val images: {val_df['ImageId'].nunique()}")
        
        # Create datasets
        train_dataset = SteelDataset(
            df=train_df,
            images_dir=TRAIN_IMAGES_DIR,
            transform=get_training_augmentation(TRAINING_CONFIG['img_size']),
            mode='train'
        )
        
        val_dataset = SteelDataset(
            df=val_df,
            images_dir=TRAIN_IMAGES_DIR,
            transform=get_validation_augmentation(TRAINING_CONFIG['img_size']),
            mode='train'
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=TRAINING_CONFIG['batch_size'],
            shuffle=True,
            num_workers=TRAINING_CONFIG['num_workers'],
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=TRAINING_CONFIG['batch_size'],
            shuffle=False,
            num_workers=TRAINING_CONFIG['num_workers'],
            pin_memory=True
        )
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        running_loss = 0.0
        running_bce = 0.0
        running_dice_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{TRAINING_CONFIG['epochs']} [Train]")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    outputs = self.model(images)
                    loss, bce_loss, dice_loss = self.criterion(outputs, masks)
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss, bce_loss, dice_loss = self.criterion(outputs, masks)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            # Update metrics
            running_loss += loss.item()
            running_bce += bce_loss.item()
            running_dice_loss += dice_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'bce': running_bce / (batch_idx + 1),
                'dice': running_dice_loss / (batch_idx + 1)
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_bce = running_bce / len(self.train_loader)
        epoch_dice_loss = running_dice_loss / len(self.train_loader)
        
        return {
            'loss': epoch_loss,
            'bce_loss': epoch_bce,
            'dice_loss': epoch_dice_loss
        }
    
    def validate_epoch(self, epoch):
        """Validate for one epoch."""
        self.model.eval()
        
        running_loss = 0.0
        running_dice = 0.0
        running_dice_per_class = np.zeros(4)
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1}/{TRAINING_CONFIG['epochs']} [Val]")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(pbar):
                images = batch['image'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss, _, _ = self.criterion(outputs, masks)
                
                # Calculate metrics
                probs = torch.sigmoid(outputs)
                metrics = calculate_metrics(probs, masks)
                
                running_loss += loss.item()
                running_dice += metrics['dice']
                running_dice_per_class[0] += metrics['dice_class_1']
                running_dice_per_class[1] += metrics['dice_class_2']
                running_dice_per_class[2] += metrics['dice_class_3']
                running_dice_per_class[3] += metrics['dice_class_4']
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': running_loss / (batch_idx + 1),
                    'dice': running_dice / (batch_idx + 1)
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_dice = running_dice / len(self.val_loader)
        epoch_dice_per_class = running_dice_per_class / len(self.val_loader)
        
        return {
            'loss': epoch_loss,
            'dice': epoch_dice,
            'dice_class_1': epoch_dice_per_class[0],
            'dice_class_2': epoch_dice_per_class[1],
            'dice_class_3': epoch_dice_per_class[2],
            'dice_class_4': epoch_dice_per_class[3],
        }
    
    def train(self):
        """Main training loop."""
        self.prepare_data()
        
        print("\nStarting training...")
        print("=" * 80)
        
        for epoch in range(TRAINING_CONFIG['epochs']):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate_epoch(epoch)
            
            # Update scheduler
            self.scheduler.step(val_metrics['loss'])
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{TRAINING_CONFIG['epochs']} Summary:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            print(f"  Val Dice: {val_metrics['dice']:.4f}")
            print(f"  Val Dice per class: "
                  f"[{val_metrics['dice_class_1']:.4f}, "
                  f"{val_metrics['dice_class_2']:.4f}, "
                  f"{val_metrics['dice_class_3']:.4f}, "
                  f"{val_metrics['dice_class_4']:.4f}]")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model
            if val_metrics['dice'] > self.best_dice:
                self.best_dice = val_metrics['dice']
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
                
                checkpoint_path = CHECKPOINT_DIR / f'best_model_fold{self.fold}.pth'
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch,
                    val_metrics['loss'],
                    val_metrics,
                    checkpoint_path
                )
                print(f"  ✓ New best model saved! Dice: {self.best_dice:.4f}")
            else:
                self.epochs_without_improvement += 1
            
            # Save last model
            last_checkpoint_path = CHECKPOINT_DIR / f'last_model_fold{self.fold}.pth'
            save_checkpoint(
                self.model,
                self.optimizer,
                self.scheduler,
                epoch,
                val_metrics['loss'],
                val_metrics,
                last_checkpoint_path
            )
            
            # Early stopping
            if self.epochs_without_improvement >= TRAINING_CONFIG['early_stopping_patience']:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"Best Dice: {self.best_dice:.4f} at epoch {self.best_epoch+1}")
                break
            
            print("=" * 80)
        
        print("\nTraining completed!")
        print(f"Best Dice: {self.best_dice:.4f} at epoch {self.best_epoch+1}")


def main():
    parser = argparse.ArgumentParser(description='Train steel defect segmentation model')
    parser.add_argument('--fold', type=int, default=0, help='Fold number for cross-validation')
    parser.add_argument('--no-amp', action='store_true', help='Disable mixed precision training')

    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(TRAINING_CONFIG['seed'])
    np.random.seed(TRAINING_CONFIG['seed'])
    
    # Create trainer and train
    trainer = Trainer(fold=args.fold, use_amp=not args.no_amp)
    trainer.train()


if __name__ == '__main__':
    main()
