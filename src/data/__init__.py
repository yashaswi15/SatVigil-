"""
SatVigil Data Module
====================

Dataset loaders and augmentation pipelines for change detection.
"""

from .dataset import (
    ChangeDetectionDataset,
    LEVIRCD256Dataset,
    LEVIRCDDataset,
    S2LookingDataset,
    get_dataloaders,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from .augmentations import (
    get_training_augmentations,
    get_validation_augmentations,
    get_inference_augmentations,
    get_heavy_augmentations,
)

__all__ = [
    # Datasets
    "ChangeDetectionDataset",
    "LEVIRCD256Dataset",
    "LEVIRCDDataset",
    "S2LookingDataset",
    "get_dataloaders",
    # Constants
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    # Augmentations
    "get_training_augmentations",
    "get_validation_augmentations",
    "get_inference_augmentations",
    "get_heavy_augmentations",
]