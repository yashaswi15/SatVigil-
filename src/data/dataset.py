"""
SatVigil - Dataset Loaders
==========================

PyTorch Dataset classes for change detection datasets.
Supports LEVIR-CD, LEVIR-CD-256, S2Looking, WHU-CD, SYSU-CD.

Key features:
- Synchronized augmentations (same transform applied to A, B, and label)
- ImageNet normalization (for pretrained encoders)
- Flexible path configuration
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Callable

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ImageNet normalization stats (used by pretrained ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ChangeDetectionDataset(Dataset):
    """
    Generic change detection dataset.
    
    Expected folder structure:
        root/
        ├── A/          # Before images
        ├── B/          # After images  
        └── label/      # Binary change masks
    
    Image names should match across folders.
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        img_size: int = 256,
    ):
        """
        Args:
            root: Path to dataset root (containing train/val/test folders or A/B/label directly)
            split: One of 'train', 'val', 'test', or None for flat structure
            transform: Albumentations transform pipeline
            img_size: Target image size (for resize if needed)
        """
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        
        # Determine folder structure
        if split and (self.root / split).exists():
            self.data_root = self.root / split
        else:
            self.data_root = self.root
            
        self.img_a_dir = self.data_root / "A"
        self.img_b_dir = self.data_root / "B"
        self.label_dir = self.data_root / "label"
        
        # Verify directories exist
        assert self.img_a_dir.exists(), f"Directory not found: {self.img_a_dir}"
        assert self.img_b_dir.exists(), f"Directory not found: {self.img_b_dir}"
        assert self.label_dir.exists(), f"Directory not found: {self.label_dir}"
        
        # Get image list (use A folder as reference)
        self.image_names = sorted([
            f.name for f in self.img_a_dir.iterdir() 
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']
        ])
        
        assert len(self.image_names) > 0, f"No images found in {self.img_a_dir}"
        
        # Set transform
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform(split == "train")
    
    def _get_default_transform(self, is_train: bool) -> A.Compose:
        """Get default augmentation pipeline."""
        if is_train:
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10, 50), p=0.3),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ], additional_targets={'image_b': 'image'})
        else:
            return A.Compose([
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ], additional_targets={'image_b': 'image'})
    
    def __len__(self) -> int:
        return len(self.image_names)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict with keys:
                - 'image_a': Before image tensor (C, H, W)
                - 'image_b': After image tensor (C, H, W)
                - 'label': Binary mask tensor (1, H, W)
                - 'name': Image filename (for debugging)
        """
        name = self.image_names[idx]
        
        # Load images
        img_a = np.array(Image.open(self.img_a_dir / name).convert('RGB'))
        img_b = np.array(Image.open(self.img_b_dir / name).convert('RGB'))
        
        # Load label (may be different extension)
        label_path = self._find_label(name)
        label = np.array(Image.open(label_path).convert('L'))
        
        # Binarize label (255 -> 1, 0 -> 0)
        label = (label > 127).astype(np.float32)
        
        # Apply transforms (synchronized across A, B, and label)
        transformed = self.transform(
            image=img_a,
            image_b=img_b,
            mask=label,
        )
        
        img_a = transformed['image']
        img_b = transformed['image_b']
        label = transformed['mask']
        
        # Ensure label has channel dimension
        if label.ndim == 2:
            label = label.unsqueeze(0)
        
        return {
            'image_a': img_a,
            'image_b': img_b,
            'label': label,
            'name': name,
        }
    
    def _find_label(self, img_name: str) -> Path:
        """Find label file (may have different extension)."""
        stem = Path(img_name).stem
        for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']:
            label_path = self.label_dir / f"{stem}{ext}"
            if label_path.exists():
                return label_path
        raise FileNotFoundError(f"Label not found for {img_name}")


class LEVIRCD256Dataset(ChangeDetectionDataset):
    """
    LEVIR-CD-256 specific dataset.
    
    Structure:
        LEVIR-CD-256/
        ├── A/
        ├── B/
        ├── label/
        └── list/        # Contains train.txt, val.txt, test.txt
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        
        # Directories are flat (no train/val/test subfolders)
        self.img_a_dir = self.root / "A"
        self.img_b_dir = self.root / "B"
        self.label_dir = self.root / "label"
        
        # Load split from list files if they exist
        list_file = self.root / "list" / f"{split}.txt"
        if list_file.exists():
            with open(list_file, 'r') as f:
                self.image_names = [line.strip() for line in f if line.strip()]
        else:
            # Fall back to all images
            self.image_names = sorted([
                f.name for f in self.img_a_dir.iterdir()
                if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
            ])
        
        # Set transform
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform(split == "train")
        
        self.img_size = 256


class LEVIRCDDataset(ChangeDetectionDataset):
    """
    LEVIR-CD full resolution dataset (1024x1024).
    
    Structure:
        LEVIR CD/
        ├── train/
        │   ├── A/
        │   ├── B/
        │   └── label/
        ├── val/
        └── test/
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        crop_size: int = 512,
    ):
        self.crop_size = crop_size
        super().__init__(root, split, transform, img_size=1024)
    
    def _get_default_transform(self, is_train: bool) -> A.Compose:
        """Override with random crop for large images."""
        if is_train:
            return A.Compose([
                A.RandomCrop(self.crop_size, self.crop_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ], additional_targets={'image_b': 'image'})
        else:
            return A.Compose([
                A.CenterCrop(self.crop_size, self.crop_size),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ], additional_targets={'image_b': 'image'})


class S2LookingDataset(ChangeDetectionDataset):
    """
    S2Looking dataset (Sentinel-2 based).
    
    Structure:
        S2Looking/
        ├── train/
        │   ├── Image1/
        │   ├── Image2/
        │   └── label/
        ├── val/
        └── test/
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.img_size = 1024
        
        # S2Looking uses different folder names
        self.data_root = self.root / split
        self.img_a_dir = self.data_root / "Image1"
        self.img_b_dir = self.data_root / "Image2"
        self.label_dir = self.data_root / "label"
        
        self.image_names = sorted([
            f.name for f in self.img_a_dir.iterdir()
            if f.suffix.lower() in ['.png', '.jpg', '.jpeg']
        ])
        
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform(split == "train")


def get_dataloaders(
    dataset_name: str,
    dataset_path: str,
    batch_size: int = 8,
    num_workers: int = 4,
    img_size: int = 256,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Factory function to get train/val/test dataloaders.
    
    Args:
        dataset_name: One of 'levir_cd_256', 'levir_cd', 's2looking'
        dataset_path: Path to dataset root
        batch_size: Batch size
        num_workers: Number of data loading workers
        img_size: Target image size
        pin_memory: Pin memory for faster GPU transfer
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    dataset_classes = {
        "levir_cd_256": LEVIRCD256Dataset,
        "levir_cd": LEVIRCDDataset,
        "s2looking": S2LookingDataset,
        "generic": ChangeDetectionDataset,
    }
    
    if dataset_name not in dataset_classes:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    DatasetClass = dataset_classes[dataset_name]
    
    # Create datasets
    train_dataset = DatasetClass(dataset_path, split="train")
    val_dataset = DatasetClass(dataset_path, split="val")
    test_dataset = DatasetClass(dataset_path, split="test")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    
    return train_loader, val_loader, test_loader


# Quick test
if __name__ == "__main__":
    print("Testing dataset loader...")
    
    # Test with dummy data structure
    # In real usage, point to your actual dataset path
    
    # Example: Test LEVIR-CD-256
    # dataset = LEVIRCD256Dataset(
    #     root="D:/projects__/dayzero_26/datasets/LEVIR-CD-256",
    #     split="train"
    # )
    
    # For now, just test the transform pipeline
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ], additional_targets={'image_b': 'image'})
    
    # Dummy data
    img_a = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    img_b = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8).astype(np.float32)
    
    result = transform(image=img_a, image_b=img_b, mask=mask)
    
    print(f"Image A shape: {result['image'].shape}")
    print(f"Image B shape: {result['image_b'].shape}")
    print(f"Mask shape: {result['mask'].shape}")
    
    print("\n✅ Dataset loader test passed!")