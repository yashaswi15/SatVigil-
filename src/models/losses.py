"""
SatVigil - Loss Functions
=========================

Combined losses for binary change detection segmentation.
BCE handles pixel-wise accuracy, Dice handles class imbalance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice
    
    Good for imbalanced datasets where change pixels are rare.
    """
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model output, shape (B, 1, H, W), raw logits
            targets: Ground truth, shape (B, 1, H, W), values in {0, 1}
            
        Returns:
            Dice loss, scalar
        """
        probs = torch.sigmoid(logits)
        
        # Flatten
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        # Dice coefficient
        intersection = (probs_flat * targets_flat).sum()
        union = probs_flat.sum() + targets_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice Loss.
    
    BCE provides pixel-wise gradient signal.
    Dice handles class imbalance (few change pixels vs many no-change).
    
    Total = bce_weight * BCE + dice_weight * Dice
    """
    
    def __init__(
        self, 
        bce_weight: float = 0.5, 
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        
        # Optional: weight positive class higher if very imbalanced
        if pos_weight is not None:
            self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce_loss = nn.BCEWithLogitsLoss()
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model output, shape (B, 1, H, W)
            targets: Ground truth, shape (B, 1, H, W)
            
        Returns:
            Combined loss, scalar
        """
        bce = self.bce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        
        return self.bce_weight * bce + self.dice_weight * dice


class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance.
    
    FL = -α * (1 - p)^γ * log(p)
    
    Downweights easy examples, focuses on hard negatives.
    Useful if change pixels are < 5% of image.
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Model output, shape (B, 1, H, W)
            targets: Ground truth, shape (B, 1, H, W)
            
        Returns:
            Focal loss, scalar
        """
        probs = torch.sigmoid(logits)
        
        # Compute focal weight
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Compute BCE
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        # Apply focal weight and alpha
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        focal_loss = alpha_t * focal_weight * bce
        
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice.
    
    Allows tuning precision vs recall trade-off.
    alpha > beta: penalize false positives more (higher precision)
    alpha < beta: penalize false negatives more (higher recall)
    
    alpha = beta = 0.5 is equivalent to Dice loss.
    """
    
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha  # FP weight
        self.beta = beta    # FN weight
        self.smooth = smooth
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        # True positives, false positives, false negatives
        tp = (probs_flat * targets_flat).sum()
        fp = (probs_flat * (1 - targets_flat)).sum()
        fn = ((1 - probs_flat) * targets_flat).sum()
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1.0 - tversky


def get_loss(
    loss_type: str = "bce_dice",
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    **kwargs
) -> nn.Module:
    """
    Factory function to get loss by name.
    
    Args:
        loss_type: One of 'bce', 'dice', 'bce_dice', 'focal', 'tversky'
        bce_weight: Weight for BCE in combined loss
        dice_weight: Weight for Dice in combined loss
        **kwargs: Additional arguments for specific losses
        
    Returns:
        Loss function instance
    """
    losses = {
        "bce": nn.BCEWithLogitsLoss,
        "dice": DiceLoss,
        "bce_dice": lambda: BCEDiceLoss(bce_weight=bce_weight, dice_weight=dice_weight),
        "focal": FocalLoss,
        "tversky": TverskyLoss,
    }
    
    if loss_type not in losses:
        raise ValueError(f"Unknown loss type: {loss_type}. Choose from {list(losses.keys())}")
    
    return losses[loss_type]()


# Quick test
if __name__ == "__main__":
    print("Testing loss functions...")
    
    # Dummy data
    logits = torch.randn(2, 1, 256, 256)
    targets = torch.randint(0, 2, (2, 1, 256, 256)).float()
    
    # Test each loss
    for loss_name in ["bce", "dice", "bce_dice", "focal", "tversky"]:
        loss_fn = get_loss(loss_name)
        loss_val = loss_fn(logits, targets)
        print(f"{loss_name}: {loss_val.item():.4f}")
    
    print("\n✅ Loss functions test passed!")