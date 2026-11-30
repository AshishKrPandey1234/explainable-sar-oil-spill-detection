"""Pixel-level segmentation metrics computed from accumulated confusion counts."""

from typing import Dict

import torch


class SegmentationMetrics:
    """Accumulates TP, FP, FN, TN across batches for exact dataset-level metrics."""

    def __init__(self, threshold: float = 0.5, eps: float = 1e-7) -> None:
        self.threshold = threshold
        self.eps = eps
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update confusion counts from raw logits [B, 1, H, W] and binary masks."""
        preds = (torch.sigmoid(logits) >= self.threshold).bool()
        truth = (targets >= 0.5).bool()

        self.tp += int((preds & truth).sum().item())
        self.fp += int((preds & ~truth).sum().item())
        self.fn += int((~preds & truth).sum().item())
        self.tn += int((~preds & ~truth).sum().item())

    def compute(self) -> Dict[str, float]:
        """Return Pixel Accuracy, IoU (Jaccard), Dice (F1), Precision, and Recall."""
        total = self.tp + self.fp + self.fn + self.tn
        accuracy = (self.tp + self.tn) / (total + self.eps)
        iou = self.tp / (self.tp + self.fp + self.fn + self.eps)
        dice = (2 * self.tp) / (2 * self.tp + self.fp + self.fn + self.eps)
        precision = self.tp / (self.tp + self.fp + self.eps)
        recall = self.tp / (self.tp + self.fn + self.eps)
        return {
            "accuracy": accuracy,
            "iou": iou,
            "dice": dice,
            "precision": precision,
            "recall": recall,
        }
