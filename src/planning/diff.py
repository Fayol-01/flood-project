"""Diff analysis comparing baseline vs planning intervention flood outcomes."""

from typing import Any, Dict
import numpy as np


def compute_flood_diff(
    baseline_depth: np.ndarray,
    edited_depth: np.ndarray,
    cell_size_m: float = 30.0,
    inundation_threshold_m: float = 0.05,
) -> Dict[str, Any]:
    """Compute spatial and aggregate impact diffs between baseline and intervention.
    
    Parameters
    ----------
    baseline_depth : ndarray
        (H, W) or (T, H, W) water depth array from baseline scenario.
    edited_depth : ndarray
        (H, W) or (T, H, W) water depth array after intervention rollout.
    cell_size_m : float
        Grid cell resolution in meters (e.g. 30m).
    inundation_threshold_m : float
        Threshold for classifying a cell as flooded.
        
    Returns
    -------
    dict containing:
      - 'delta_depth': ndarray (negative indicates flood reduction)
      - 'max_reduction_m': float (positive peak depth saved)
      - 'mean_reduction_inundated_m': float
      - 'baseline_inundated_ha': float
      - 'edited_inundated_ha': float
      - 'spared_area_ha': float
      - 'percent_area_reduction': float
    """
    delta_depth = edited_depth - baseline_depth
    cell_area_ha = (cell_size_m * cell_size_m) / 10000.0

    # Max depth over time if multi-temporal
    if baseline_depth.ndim == 3:
        base_peak = np.max(baseline_depth, axis=0)
        edit_peak = np.max(edited_depth, axis=0)
    else:
        base_peak = baseline_depth
        edit_peak = edited_depth

    base_inun_mask = base_peak >= inundation_threshold_m
    edit_inun_mask = edit_peak >= inundation_threshold_m

    base_ha = float(np.sum(base_inun_mask) * cell_area_ha)
    edit_ha = float(np.sum(edit_inun_mask) * cell_area_ha)
    spared_ha = max(0.0, base_ha - edit_ha)

    pct_reduction = (spared_ha / max(base_ha, 1e-4)) * 100.0

    # Where flood was reduced
    reduction_mask = delta_depth < -1e-4
    max_reduction = float(np.max(-delta_depth)) if np.any(reduction_mask) else 0.0
    mean_reduction = float(np.mean(-delta_depth[reduction_mask])) if np.any(reduction_mask) else 0.0

    return {
        "delta_depth": delta_depth,
        "max_reduction_m": round(max_reduction, 4),
        "mean_reduction_inundated_m": round(mean_reduction, 4),
        "baseline_inundated_ha": round(base_ha, 2),
        "edited_inundated_ha": round(edit_ha, 2),
        "spared_area_ha": round(spared_ha, 2),
        "percent_area_reduction": round(pct_reduction, 2),
    }
