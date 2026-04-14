"""
SatVigil - Augmentations
========================

Albumentations pipelines for change detection training.
All transforms are synchronized across image A, image B, and label.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional

# ImageNet normalization (for pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_training_augmentations(
    img_size: int = 256,
    use_random_crop: bool = False,
    crop_size: int = 256,
) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Augmentations are applied identically to both images and the label
    to maintain spatial correspondence.
    
    Args:
        img_size: Target image size
        use_random_crop: Whether to apply random cropping (for large images)
        crop_size: Size of random crop
        
    Returns:
        Albumentations Compose pipeline
    """
    transforms = []
    
    # Random crop for large images
    if use_random_crop:
        transforms.append(A.RandomCrop(crop_size, crop_size))
    
    # Geometric augmentations
    transforms.extend([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ])
    
    # Color augmentations (only apply to images, not labels)
    transforms.extend([
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.3
        ),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
    ])
    
    # Normalization and tensor conversion
    transforms.extend([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    
    return A.Compose(
        transforms,
        additional_targets={'image_b': 'image'}
    )


def get_validation_augmentations(
    img_size: int = 256,
    use_center_crop: bool = False,
    crop_size: int = 256,
) -> A.Compose:
    """
    Get validation/test augmentation pipeline.
    
    Only applies normalization and optional center cropping.
    No random augmentations to ensure reproducibility.
    
    Args:
        img_size: Target image size
        use_center_crop: Whether to apply center cropping
        crop_size: Size of center crop
        
    Returns:
        Albumentations Compose pipeline
    """
    transforms = []
    
    # Center crop for large images
    if use_center_crop:
        transforms.append(A.CenterCrop(crop_size, crop_size))
    
    # Normalization and tensor conversion
    transforms.extend([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    
    return A.Compose(
        transforms,
        additional_targets={'image_b': 'image'}
    )


def get_inference_augmentations() -> A.Compose:
    """
    Get inference augmentation pipeline.
    
    Minimal transforms for production inference.
    Only normalization, no geometric changes.
    
    Returns:
        Albumentations Compose pipeline
    """
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ], additional_targets={'image_b': 'image'})


def get_heavy_augmentations(
    img_size: int = 256,
    crop_size: int = 256,
) -> A.Compose:
    """
    Heavy augmentation pipeline for when you have limited data.
    
    More aggressive transforms to increase data diversity.
    Use with caution - may hurt performance if data is already diverse.
    
    Args:
        img_size: Target image size
        crop_size: Size of random crop
        
    Returns:
        Albumentations Compose pipeline
    """
    return A.Compose([
        A.RandomCrop(crop_size, crop_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(
            scale=(0.8, 1.2),
            translate_percent=(-0.1, 0.1),
            rotate=(-45, 45),
            shear=(-10, 10),
            p=0.5
        ),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=1),
            A.GridDistortion(p=1),
            A.OpticalDistortion(distort_limit=0.5, p=1),
        ], p=0.3),
        A.RandomBrightnessContrast(p=0.5),
        A.HueSaturationValue(p=0.3),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
        A.GaussianBlur(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ], additional_targets={'image_b': 'image'})


# Quick test
if __name__ == "__main__":
    import numpy as np
    
    print("Testing augmentation pipelines...")
    
    # Dummy images
    img_a = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    img_b = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8).astype(np.float32)
    
    # Test each pipeline
    for name, aug_fn in [
        ("training", get_training_augmentations),
        ("validation", get_validation_augmentations),
        ("inference", get_inference_augmentations),
        ("heavy", get_heavy_augmentations),
    ]:
        aug = aug_fn()
        result = aug(image=img_a, image_b=img_b, mask=mask)
        print(f"  {name}: A={result['image'].shape}, B={result['image_b'].shape}, mask={result['mask'].shape}")
    
    print("\n✅ Augmentation test passed!")