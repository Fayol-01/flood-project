"""Evaluation metrics and autoregressive rollout inference for flood surrogates."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_csi(pred_binary: np.ndarray, target_binary: np.ndarray) -> float:
    """Compute Critical Success Index (Threat Score) for binary flood extent.

    CSI = TP / (TP + FP + FN)
    """
    tp = np.logical_and(pred_binary, target_binary).sum()
    fp = np.logical_and(pred_binary, ~target_binary).sum()
    fn = np.logical_and(~pred_binary, target_binary).sum()
    denom = tp + fp + fn
    if denom == 0:
        return 1.0  # both completely dry
    return float(tp / denom)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    depth_thresholds: Tuple[float, ...] = (0.05, 0.15, 0.30),
) -> Dict[str, float]:
    """Evaluate surrogate model on a validation dataset.

    Returns:
        metrics: dict with rmse, mae, max_error, and csi at various depth thresholds
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets, _ in dataloader:
            inputs = inputs.to(device)
            preds = model(inputs).cpu().numpy()
            targets = targets.numpy()
            all_preds.append(preds)
            all_targets.append(targets)

    if not all_preds:
        return {"rmse": 0.0, "mae": 0.0}

    y_pred = np.concatenate(all_preds, axis=0).flatten()
    y_true = np.concatenate(all_targets, axis=0).flatten()

    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "max_error": max_err,
    }

    # Compute CSI at thresholds
    for th in depth_thresholds:
        p_bin = y_pred >= th
        t_bin = y_true >= th
        csi = compute_csi(p_bin, t_bin)
        metrics[f"csi_{int(th * 100):02d}cm"] = csi

    return metrics


def autoregressive_rollout(
    model: nn.Module,
    dem: np.ndarray,            # (H, W)
    manning: np.ndarray,        # (H, W)
    infiltration: np.ndarray,   # (H, W)
    rainfall_series: np.ndarray,# (T, H, W)
    norm_stats: Optional[Dict] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Run full autoregressive rollout from t=0 (dry domain) to t=T.

    Returns:
        predicted_depths: (T, H, W) float32 numpy array
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    n_steps, H, W = rainfall_series.shape

    # Normalize static grids
    if norm_stats:
        dem_norm = (dem - norm_stats["dem"]["mean"]) / (norm_stats["dem"]["std"] + 1e-6)
        man_norm = (manning - norm_stats["manning"]["mean"]) / (norm_stats["manning"]["std"] + 1e-6)
        inf_norm = (infiltration - norm_stats["infiltration"]["mean"]) / (norm_stats["infiltration"]["std"] + 1e-6)
        rain_scale = norm_stats.get("rainfall", {}).get("max", 100.0)
    else:
        dem_norm = (dem - np.mean(dem)) / (np.std(dem) + 1e-6)
        man_norm = manning
        inf_norm = infiltration / 100.0
        rain_scale = 100.0

    predicted_depths = np.zeros((n_steps, H, W), dtype=np.float32)
    current_depth = np.zeros((H, W), dtype=np.float32)

    with torch.no_grad():
        for t in range(1, n_steps):
            rain_norm = rainfall_series[t] / (rain_scale + 1e-6)
            inp = np.stack([dem_norm, man_norm, inf_norm, rain_norm, current_depth], axis=0)
            inp_t = torch.from_numpy(inp).unsqueeze(0).float().to(device)  # (1, 5, H, W)

            pred_t = model(inp_t).squeeze(0).squeeze(0).cpu().numpy()  # (H, W)
            pred_t = np.maximum(0.0, pred_t)
            predicted_depths[t] = pred_t
            current_depth = pred_t

    return predicted_depths
