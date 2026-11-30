"""Segmentation model definition and checkpoint loading utilities."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_LOCAL_HF_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "huggingface"
if _LOCAL_HF_CACHE.exists():
    os.environ.setdefault("HF_HOME", str(_LOCAL_HF_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_model(
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Build a U-Net model with a pretrained backbone via segmentation_models_pytorch."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a trained model checkpoint and return (eval_model, metadata)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = build_model(
        encoder_name=config.get("encoder_name", "resnet34"),
        encoder_weights=None,
        in_channels=config.get("in_channels", 3),
        classes=config.get("classes", 1),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
