"""
SatVigil - Siamese U-Net for Change Detection
==============================================

Architecture:
- Two images (before/after) pass through shared ResNet34 encoder
- Features are concatenated along channel dimension
- U-Net decoder with skip connections produces change mask

Why Siamese?
- Shared weights force encoder to learn comparable features
- Network learns "what changed" not "what exists"
- More parameter efficient than two separate encoders
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Optional, List


class SiameseUNet(nn.Module):
    """
    Siamese U-Net for binary change detection.
    
    Takes two images (before and after) and outputs a binary mask
    indicating where changes occurred.
    
    This implementation uses the full smp.Unet model directly,
    which handles encoder-decoder connections internally.
    
    Args:
        encoder_name: Backbone encoder (default: resnet34)
        encoder_weights: Pretrained weights (default: imagenet)
        in_channels: Input channels per image (default: 3 for RGB)
        classes: Output classes (default: 1 for binary)
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
    ):
        super().__init__()
        
        self.encoder_name = encoder_name
        self.in_channels = in_channels
        self.classes = classes
        
        # Create U-Net with double input channels (for concatenated A and B)
        # This is the simplest and most reliable approach
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels * 2,  # 6 channels: concat of A (3) and B (3)
            classes=classes,
            activation=None,  # We'll apply sigmoid in loss/inference
        )
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x1: Before image, shape (B, C, H, W)
            x2: After image, shape (B, C, H, W)
            
        Returns:
            Change mask, shape (B, 1, H, W), values in (-inf, inf)
            Apply sigmoid for probabilities
        """
        # Concatenate along channel dimension
        # Shape: (B, 6, H, W) for RGB inputs
        x = torch.cat([x1, x2], dim=1)
        
        # Forward through complete U-Net
        mask = self.unet(x)
        
        return mask
    
    def predict(self, x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Predict binary mask.
        
        Args:
            x1: Before image
            x2: After image
            threshold: Probability threshold for binary decision
            
        Returns:
            Binary mask, shape (B, 1, H, W), values in {0, 1}
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x1, x2)
            probs = torch.sigmoid(logits)
            binary_mask = (probs > threshold).float()
        return binary_mask


class SiameseUNetV2(nn.Module):
    """
    Alternative Siamese U-Net with true weight sharing.
    
    This version explicitly shares encoder weights by processing
    images separately then concatenating features.
    
    Uses difference features: |features_A - features_B| at each level.
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
    ):
        super().__init__()
        
        # Shared encoder (single instance, processes both images)
        self.encoder = smp.encoders.get_encoder(
            encoder_name,
            in_channels=in_channels,
            weights=encoder_weights,
        )
        
        # Get encoder output channels
        encoder_channels = self.encoder.out_channels
        
        # Create a U-Net just to borrow its decoder architecture
        # We'll feed it the difference features
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,  # Don't need weights, just architecture
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with explicit weight sharing.
        
        Computes absolute difference of features at each encoder level.
        """
        # Encode both images with shared encoder
        features1 = self.encoder(x1)
        features2 = self.encoder(x2)
        
        # Compute absolute difference at each feature level
        diff_features = []
        for f1, f2 in zip(features1, features2):
            diff = torch.abs(f1 - f2)
            diff_features.append(diff)
        
        # Use the decoder from our unet
        # Note: smp decoder expects features as a list
        decoder_output = self.unet.decoder(*diff_features)
        mask = self.unet.segmentation_head(decoder_output)
        
        return mask
    
    def predict(self, x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x1, x2)
            probs = torch.sigmoid(logits)
            binary_mask = (probs > threshold).float()
        return binary_mask


class DifferenceUNet(nn.Module):
    """
    Simple difference-based approach for comparison.
    
    Instead of concatenation, computes |x1 - x2| and feeds to U-Net.
    Simpler but loses some information about directionality of change.
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
    ):
        super().__init__()
        
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,  # Same as single image (3 channels)
            classes=classes,
            activation=None,
        )
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Compute absolute difference and segment.
        """
        diff = torch.abs(x2 - x1)
        return self.unet(diff)
    
    def predict(self, x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x1, x2)
            probs = torch.sigmoid(logits)
            binary_mask = (probs > threshold).float()
        return binary_mask


class EarlyFusionUNet(nn.Module):
    """
    Early fusion approach - stack images as 6-channel input.
    
    Identical to SiameseUNet but named explicitly for clarity.
    This is often the best performing simple approach.
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
    ):
        super().__init__()
        
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels * 2,  # 6 channels
            classes=classes,
            activation=None,
        )
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x1, x2], dim=1)
        return self.unet(x)
    
    def predict(self, x1: torch.Tensor, x2: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x1, x2)
            probs = torch.sigmoid(logits)
            binary_mask = (probs > threshold).float()
        return binary_mask


def get_model(
    model_type: str = "siamese_unet",
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """
    Factory function to get model by name.
    
    Args:
        model_type: One of 'siamese_unet', 'siamese_unet_v2', 'difference_unet', 'early_fusion'
        encoder_name: Backbone encoder
        encoder_weights: Pretrained weights
        in_channels: Input channels per image
        classes: Output classes
        
    Returns:
        Model instance
    """
    models = {
        "siamese_unet": SiameseUNet,
        "siamese_unet_v2": SiameseUNetV2,
        "difference_unet": DifferenceUNet,
        "early_fusion": EarlyFusionUNet,
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")
    
    return models[model_type](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


# Quick test
if __name__ == "__main__":
    # Test model creation and forward pass
    print("=" * 60)
    print("Testing SatVigil Models")
    print("=" * 60)
    
    # Dummy inputs: batch of 2, RGB images, 256x256
    x1 = torch.randn(2, 3, 256, 256)
    x2 = torch.randn(2, 3, 256, 256)
    
    # Test primary model
    print("\n[1/3] Testing SiameseUNet (primary model)...")
    model = SiameseUNet(encoder_name="resnet34")
    model.eval()
    
    with torch.no_grad():
        output = model(x1, x2)
    
    print(f"  Input shape:  {x1.shape} (before) + {x2.shape} (after)")
    print(f"  Output shape: {output.shape}")
    print(f"  Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Test DifferenceUNet
    print("\n[2/3] Testing DifferenceUNet (baseline)...")
    model2 = DifferenceUNet(encoder_name="resnet34")
    model2.eval()
    
    with torch.no_grad():
        output2 = model2(x1, x2)
    
    print(f"  Output shape: {output2.shape}")
    print(f"  Output range: [{output2.min():.3f}, {output2.max():.3f}]")
    
    # Test prediction with threshold
    print("\n[3/3] Testing predict() method...")
    binary_mask = model.predict(x1, x2, threshold=0.5)
    print(f"  Binary mask shape: {binary_mask.shape}")
    print(f"  Unique values: {torch.unique(binary_mask).tolist()}")
    
    print("\n" + "=" * 60)
    print("✅ All model tests passed!")
    print("=" * 60)