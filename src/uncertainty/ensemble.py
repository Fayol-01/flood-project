"""Deep Ensemble management and aggregation for flood depth prediction."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from src.surrogate.unet import FloodUNet

logger = logging.getLogger(__name__)


def load_ensemble(
    model_paths: List[Path],
    device: torch.device,
    in_channels: int = 5,
    out_channels: int = 1,
    base_features: int = 32,
) -> List[nn.Module]:
    """Load an ensemble of trained models."""
    models = []
    for p in model_paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"Ensemble member checkpoint not found: {p}")
        model = FloodUNet(in_channels=in_channels, out_channels=out_channels, base_features=base_features)
        model.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        model.to(device)
        model.eval()
        models.append(model)
    logger.info("Loaded %d ensemble models on %s", len(models), device)
    return models


def predict_ensemble(
    models: List[nn.Module],
    input_tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute pixel-wise mean and standard deviation across ensemble members.

    Args:
        models: List of trained models in eval mode.
        input_tensor: (B, C, H, W) float tensor

    Returns:
        mean: (B, 1, H, W)
        std: (B, 1, H, W)
    """
    preds = []
    with torch.no_grad():
        for m in models:
            pred = m(input_tensor)
            preds.append(pred)

    stacked = torch.stack(preds, dim=0)  # (K, B, 1, H, W)
    mean = torch.mean(stacked, dim=0)
    std = torch.std(stacked, dim=0)
    return mean, std


def generate_confidence_flags(
    std_depth: np.ndarray,
    threshold_m: float = 0.05,
) -> np.ndarray:
    """Generate binary confidence flags where 1 = low confidence / high uncertainty."""
    return (std_depth >= threshold_m).astype(np.uint8)


def compute_confidence_mask(
    std_depth: np.ndarray,
    max_std_threshold: float = 0.05,
) -> np.ndarray:
    """Generate boolean confidence mask where True = high confidence (std < threshold)."""
    return std_depth < max_std_threshold
