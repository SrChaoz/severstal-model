import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


def get_training_augmentation(img_size=(256, 1600)):
    """
    Get training augmentation pipeline.
    
    Args:
        img_size: (height, width)
        
    Returns:
        Albumentations composition
    """
    train_transform = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(
            shift_limit=0.0625,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5
        ),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1),
        ], p=0.5),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1),
            A.GaussianBlur(blur_limit=(3, 7), p=1),
        ], p=0.3),
        A.CoarseDropout(
            max_holes=8,
            max_height=img_size[0] // 20,
            max_width=img_size[1] // 20,
            min_holes=5,
            fill_value=0,
            p=0.3
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])
    
    return train_transform


def get_validation_augmentation(img_size=(256, 1600)):
    """
    Get validation augmentation pipeline.
    
    Args:
        img_size: (height, width)
        
    Returns:
        Albumentations composition
    """
    val_transform = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ])
    
    return val_transform


def get_test_augmentation(img_size=(256, 1600)):
    """
    Get test/inference augmentation pipeline.
    
    Args:
        img_size: (height, width)
        
    Returns:
        Albumentations composition
    """
    return get_validation_augmentation(img_size)


def get_tta_transforms(img_size=(256, 1600)):
    """
    Get Test Time Augmentation transforms.
    
    Args:
        img_size: (height, width)
        
    Returns:
        Dictionary of TTA transforms
    """
    tta_transforms = {
        'original': A.Compose([
            A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
        'horizontal_flip': A.Compose([
            A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]),
    }
    
    return tta_transforms
