"""Interactive Planning Sandbox rollout engine."""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from src.uncertainty.ensemble import predict_ensemble

logger = logging.getLogger(__name__)


def run_whatif_rollout(
    edited_dem: np.ndarray,              # (H, W) in meters
    manning: np.ndarray,                 # (H, W)
    infiltration: np.ndarray,            # (H, W) in mm/hr
    rainfall_series: np.ndarray,         # (T, H, W) or (T,) in mm/hr
    models: List[nn.Module],             # Ensemble of surrogate models
    norm_stats: Dict[str, dict],
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Execute autoregressive surrogate rollout under modified terrain conditions.
    
    Returns
    -------
    mean_depths : ndarray of shape (T, H, W)
    std_depths : ndarray of shape (T, H, W)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H, W = edited_dem.shape
    T = len(rainfall_series)

    # Normalize static channels
    dem_mean = norm_stats["dem"]["mean"]
    dem_std = norm_stats["dem"]["std"]
    dem_norm = (edited_dem - dem_mean) / (dem_std + 1e-6)
    manning_norm = manning
    infil_norm = infiltration / 100.0

    rain_max = norm_stats.get("rainfall", {}).get("max", 100.0)

    mean_rollout = np.zeros((T, H, W), dtype=np.float32)
    std_rollout = np.zeros((T, H, W), dtype=np.float32)

    current_depth = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for t in range(T):
            rain_step = rainfall_series[t]
            if np.isscalar(rain_step):
                rain_grid = np.full((H, W), float(rain_step), dtype=np.float32)
            else:
                rain_grid = rain_step.astype(np.float32)

            rain_norm = rain_grid / (rain_max + 1e-6)

            inp_stack = np.stack(
                [dem_norm, manning_norm, infil_norm, rain_norm, current_depth],
                axis=0,
            )  # (5, H, W)

            inp_tensor = torch.from_numpy(inp_stack).unsqueeze(0).float().to(device)

            if len(models) == 1:
                pred = models[0](inp_tensor)
                step_mean = pred.squeeze().cpu().numpy()
                step_std = np.zeros_like(step_mean)
            else:
                mean_t, std_t = predict_ensemble(models, inp_tensor)
                step_mean = mean_t.squeeze().cpu().numpy()
                step_std = std_t.squeeze().cpu().numpy()

            # Ensure physical non-negativity
            step_mean = np.maximum(0.0, step_mean)

            mean_rollout[t] = step_mean
            std_rollout[t] = step_std
            current_depth = step_mean

    logger.info("What-if rollout completed for %d time steps.", T)
    return mean_rollout, std_rollout
