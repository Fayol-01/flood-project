"""Vehicle passability assessment under flood conditions."""

from pathlib import Path
from typing import Dict, Optional, Union
import numpy as np
import yaml

DEFAULT_THRESHOLDS = {
    "sedan": {"max_passable_depth_m": 0.20, "warning_depth_m": 0.12, "speed_reduction_factor": 0.50},
    "suv": {"max_passable_depth_m": 0.35, "warning_depth_m": 0.22, "speed_reduction_factor": 0.65},
    "truck": {"max_passable_depth_m": 0.50, "warning_depth_m": 0.35, "speed_reduction_factor": 0.75},
    "emergency": {"max_passable_depth_m": 0.45, "warning_depth_m": 0.30, "speed_reduction_factor": 0.70},
    "autorickshaw": {"max_passable_depth_m": 0.18, "warning_depth_m": 0.10, "speed_reduction_factor": 0.40},
}


def load_vehicle_thresholds(config_path: Optional[Union[str, Path]] = None) -> Dict[str, dict]:
    """Load vehicle threshold configuration from YAML, or return defaults."""
    if config_path is not None:
        p = Path(config_path)
        if p.exists():
            with open(p, "r") as f:
                return yaml.safe_load(f)
    return DEFAULT_THRESHOLDS


def check_vehicle_passability(
    depth: Union[float, np.ndarray],
    vehicle_class: str = "emergency",
    thresholds: Optional[Dict[str, dict]] = None,
    use_conservative: bool = False,
    upper_depth: Optional[Union[float, np.ndarray]] = None,
) -> Dict[str, Union[bool, float, np.ndarray]]:
    """Determine passability and speed reduction factor for a vehicle class.
    
    Parameters
    ----------
    depth : float or ndarray
        Nominal water depth along segment (m) (e.g. p95_depth).
    vehicle_class : str
        One of 'sedan', 'suv', 'truck', 'emergency', 'autorickshaw'.
    thresholds : dict, optional
        Vehicle threshold definitions.
    use_conservative : bool
        If True and upper_depth is provided, uses upper_depth (conformal upper bound)
        for safety-critical passability decisions.
    upper_depth : float or ndarray, optional
        Upper bound depth (e.g. 90% conformal interval).
        
    Returns
    -------
    dict with:
      - 'passable': bool or boolean ndarray
      - 'speed_factor': float or ndarray in [0.0, 1.0]
      - 'effective_depth': float or ndarray used
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    v_cfg = thresholds.get(vehicle_class.lower(), thresholds["emergency"])
    max_d = v_cfg["max_passable_depth_m"]
    warn_d = v_cfg["warning_depth_m"]
    min_factor = v_cfg["speed_reduction_factor"]

    eff_d = depth
    if use_conservative and upper_depth is not None:
        eff_d = np.maximum(depth, upper_depth)

    is_scalar = np.isscalar(eff_d)
    d = np.atleast_1d(np.asarray(eff_d, dtype=np.float32))

    passable = d <= max_d

    # Speed factor calculation:
    # d <= warn_d: 1.0 (no degradation)
    # warn_d < d <= max_d: linear degradation from 1.0 down to min_factor
    # d > max_d: 0.0 (blocked)
    speed_factor = np.ones_like(d)
    
    w_mask = (d > warn_d) & (d <= max_d)
    span = max_d - warn_d
    if span > 1e-6:
        ratio = (d[w_mask] - warn_d) / span
        speed_factor[w_mask] = 1.0 - ratio * (1.0 - min_factor)
    else:
        speed_factor[w_mask] = min_factor

    speed_factor[~passable] = 0.0

    if is_scalar:
        return {
            "passable": bool(passable[0]),
            "speed_factor": float(speed_factor[0]),
            "effective_depth": float(d[0]),
        }
    else:
        return {
            "passable": passable,
            "speed_factor": speed_factor,
            "effective_depth": d,
        }
