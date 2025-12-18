import numpy as np
import cv2
from scipy import ndimage


def apply_threshold(mask, threshold=0.5):
    """
    Apply threshold to probability mask.
    
    Args:
        mask: probability mask (H, W) or (C, H, W)
        threshold: threshold value
        
    Returns:
        Binary mask
    """
    return (mask > threshold).astype(np.uint8)


def remove_small_regions(mask, min_area=600):
    """
    Remove small connected components from binary mask.
    
    Args:
        mask: binary mask (H, W)
        min_area: minimum area in pixels
        
    Returns:
        Cleaned binary mask
    """
    if mask.sum() == 0:
        return mask
    
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    # Create output mask
    output_mask = np.zeros_like(mask)
    
    # Keep only components larger than min_area (skip background label 0)
    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            output_mask[labels == label_idx] = 1
    
    return output_mask


def morphological_cleanup(mask, kernel_size=3):
    """
    Apply morphological operations to clean up the mask.
    
    Args:
        mask: binary mask (H, W)
        kernel_size: size of morphological kernel
        
    Returns:
        Cleaned mask
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    # Opening: erosion followed by dilation (removes small noise)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # Closing: dilation followed by erosion (fills small holes)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


def postprocess_mask(mask, threshold=0.5, min_area=600, use_morphology=False, use_connected_components=True):
    """
    Complete post-processing pipeline for a single class mask.
    
    Args:
        mask: probability mask (H, W)
        threshold: threshold for binarization
        min_area: minimum area to keep
        use_morphology: whether to apply morphological operations
        use_connected_components: whether to remove small components
        
    Returns:
        Post-processed binary mask
    """
    # Apply threshold
    binary_mask = apply_threshold(mask, threshold)
    
    # Apply morphological operations if requested
    if use_morphology:
        binary_mask = morphological_cleanup(binary_mask)
    
    # Remove small regions if requested
    if use_connected_components:
        binary_mask = remove_small_regions(binary_mask, min_area)
    
    return binary_mask


def postprocess_predictions(predictions, class_thresholds, min_area=600, use_connected_components=True):
    """
    Post-process predictions for all classes.
    
    Args:
        predictions: probability masks (C, H, W) or (4, H, W)
        class_thresholds: dict with threshold for each class {1: 0.5, 2: 0.5, ...}
        min_area: minimum area threshold
        use_connected_components: whether to use connected components filtering
        
    Returns:
        Post-processed masks (C, H, W)
    """
    num_classes = predictions.shape[0]
    output_masks = np.zeros_like(predictions, dtype=np.uint8)
    
    for class_idx in range(num_classes):
        threshold = class_thresholds.get(class_idx + 1, 0.5)
        
        output_masks[class_idx] = postprocess_mask(
            predictions[class_idx],
            threshold=threshold,
            min_area=min_area,
            use_morphology=False,
            use_connected_components=use_connected_components
        )
    
    return output_masks


def tta_merge(predictions_list, method='mean'):
    """
    Merge predictions from Test Time Augmentation.
    
    Args:
        predictions_list: list of prediction arrays
        method: 'mean' or 'max'
        
    Returns:
        Merged predictions
    """
    if method == 'mean':
        return np.mean(predictions_list, axis=0)
    elif method == 'max':
        return np.max(predictions_list, axis=0)
    else:
        raise ValueError(f"Unknown merge method: {method}")
