"""Monte Carlo Dropout uncertainty estimation baseline."""

from typing import Tuple
import numpy as np
import torch
import torch.nn as nn


def predict_mc_dropout(
    model: nn.Module,
    input_tensor: torch.Tensor,
    n_passes: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Perform Monte Carlo Dropout sampling at inference time.

    Enables dropout modules during forward pass while keeping batchnorm/groupnorm in eval mode.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout) or isinstance(m, nn.Dropout2d):
            m.train()

    preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            pred = model(input_tensor)
            preds.append(pred)

    stacked = torch.stack(preds, dim=0)
    mean = torch.mean(stacked, dim=0)
    std = torch.std(stacked, dim=0)
    return mean, std
