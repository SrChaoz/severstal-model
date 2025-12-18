import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice coefficient for binary masks.
    
    Args:
        pred: predicted mask (B, C, H, W) or (B, H, W)
        target: target mask (B, C, H, W) or (B, H, W)
        smooth: smoothing factor to avoid division by zero
        
    Returns:
        Dice coefficient
    """
    pred = pred.contiguous().view(-1)
    target = target.contiguous().view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    
    return dice


def dice_coefficient_per_class(pred, target, num_classes=4, smooth=1e-6):
    """
    Calculate Dice coefficient for each class separately.
    
    Args:
        pred: predicted mask (B, C, H, W)
        target: target mask (B, C, H, W)
        num_classes: number of classes
        smooth: smoothing factor
        
    Returns:
        List of Dice coefficients for each class
    """
    dice_scores = []
    
    for class_idx in range(num_classes):
        pred_class = pred[:, class_idx, :, :]
        target_class = target[:, class_idx, :, :]
        
        dice = dice_coefficient(pred_class, target_class, smooth)
        dice_scores.append(dice.item())
    
    return dice_scores


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: predicted mask (B, C, H, W) - logits
            target: target mask (B, C, H, W) - binary
        """
        pred = torch.sigmoid(pred)
        
        pred = pred.contiguous().view(pred.size(0), pred.size(1), -1)
        target = target.contiguous().view(target.size(0), target.size(1), -1)
        
        intersection = (pred * target).sum(dim=2)
        dice = (2. * intersection + self.smooth) / (pred.sum(dim=2) + target.sum(dim=2) + self.smooth)
        
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Combined BCE and Dice Loss.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, pred, target):
        """
        Args:
            pred: predicted mask (B, C, H, W) - logits
            target: target mask (B, C, H, W) - binary
        """
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        
        combined = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        
        return combined, bce_loss, dice_loss


def calculate_metrics(pred, target, threshold=0.5):
    """
    Calculate various metrics for evaluation.
    
    Args:
        pred: predicted mask (B, C, H, W) - probabilities after sigmoid
        target: target mask (B, C, H, W) - binary
        threshold: threshold for binarization
        
    Returns:
        Dictionary with metrics
    """
    pred_binary = (pred > threshold).float()
    
    # Overall Dice
    overall_dice = dice_coefficient(pred_binary, target)
    
    # Per-class Dice
    per_class_dice = dice_coefficient_per_class(pred_binary, target)
    
    metrics = {
        'dice': overall_dice.item(),
        'dice_class_1': per_class_dice[0],
        'dice_class_2': per_class_dice[1],
        'dice_class_3': per_class_dice[2],
        'dice_class_4': per_class_dice[3],
    }
    
    return metrics
