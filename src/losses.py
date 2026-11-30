"""Loss functions for imbalanced binary oil-spill segmentation."""

import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy with Logits and Soft Dice Loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute weighted BCEWithLogits + Soft Dice loss in float32 for AMP stability."""
        logits_f = logits.float()
        targets_f = targets.float()

        bce_loss = self.bce(logits_f, targets_f)

        probs = torch.sigmoid(logits_f)
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets_f, dim=dims)
        cardinality = torch.sum(probs + targets_f, dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
