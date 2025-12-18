import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.config import MODEL_CONFIG


class SteelUNet(nn.Module):
    """
    U-Net model for steel defect segmentation.
    """
    
    def __init__(self, encoder_name='efficientnet-b3', encoder_weights='imagenet', 
                 in_channels=3, classes=4, activation=None):
        super(SteelUNet, self).__init__()
        
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
    
    def forward(self, x):
        return self.model(x)


def create_model(config=None):
    """
    Create model from configuration.
    
    Args:
        config: model configuration dict, if None uses default from config.py
        
    Returns:
        SteelUNet model
    """
    if config is None:
        config = MODEL_CONFIG
    
    model = SteelUNet(
        encoder_name=config['encoder_name'],
        encoder_weights=config['encoder_weights'],
        in_channels=config['in_channels'],
        classes=config['classes'],
        activation=config['activation'],
    )
    
    return model


def load_model(checkpoint_path, device='cuda'):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: path to checkpoint file
        device: device to load model to
        
    Returns:
        Loaded model
    """
    model = create_model()
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model


def save_checkpoint(model, optimizer, scheduler, epoch, loss, metrics, filepath):
    """
    Save model checkpoint.
    
    Args:
        model: model to save
        optimizer: optimizer state
        scheduler: scheduler state
        epoch: current epoch
        loss: current loss
        metrics: current metrics dict
        filepath: path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
        'metrics': metrics,
    }
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")
