"""Danger score computation for road segments based on flood depth and prediction uncertainty."""

import numpy as np
from typing import Union


def depth_to_subscore(depth: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Piecewise nonlinear mapping of water depth (meters) to base risk [0.0, 1.0].
    
    Curve:
      - depth <= 0.05: negligible danger (0.0)
      - 0.05 < depth <= 0.15: low danger (0.0 to 0.30)
      - 0.15 < depth <= 0.30: moderate danger, sedan impassable (0.30 to 0.70)
      - 0.30 < depth <= 0.50: high danger, SUV/truck impassable (0.70 to 0.95)
      - depth > 0.50: critical danger, all conventional vehicles impassable (1.0)
    """
    is_scalar = np.isscalar(depth)
    d = np.atleast_1d(np.asarray(depth, dtype=np.float32))
    score = np.zeros_like(d)

    m1 = (d > 0.05) & (d <= 0.15)
    score[m1] = 0.0 + (d[m1] - 0.05) / 0.10 * 0.30

    m2 = (d > 0.15) & (d <= 0.30)
    score[m2] = 0.30 + (d[m2] - 0.15) / 0.15 * 0.40

    m3 = (d > 0.30) & (d <= 0.50)
    score[m3] = 0.70 + (d[m3] - 0.30) / 0.20 * 0.25

    m4 = d > 0.50
    score[m4] = 1.0

    return float(score[0]) if is_scalar else score


def compute_danger_score(
    max_depth: Union[float, np.ndarray],
    mean_depth: Union[float, np.ndarray],
    is_confident: Union[bool, np.ndarray] = True,
    uncertainty_penalty: float = 0.10,
) -> Union[float, np.ndarray]:
    """Compute composite road danger score in [0.0, 1.0].
    
    Composite weighting:
      Base Score = 0.70 * Risk(max_depth) + 0.30 * Risk(mean_depth)
    Uncertainty adjustment:
      If prediction confidence is False (wide conformal interval / high model variance),
      an epistemic caution penalty is added to avoid routing into uncertain hazard.
    """
    is_scalar = np.isscalar(max_depth) and np.isscalar(mean_depth)
    max_d = np.atleast_1d(np.asarray(max_depth, dtype=np.float32))
    mean_d = np.atleast_1d(np.asarray(mean_depth, dtype=np.float32))
    conf = np.atleast_1d(np.asarray(is_confident, dtype=bool))
    if len(conf) == 1 and len(max_d) > 1:
        conf = np.repeat(conf, len(max_d))

    score_max = depth_to_subscore(max_d)
    score_mean = depth_to_subscore(mean_d)

    composite = 0.70 * score_max + 0.30 * score_mean

    # Epistemic penalty where confidence is lacking
    penalty = np.where(~conf, uncertainty_penalty, 0.0)
    final_score = np.clip(composite + penalty, 0.0, 1.0)

    return float(final_score[0]) if is_scalar else final_score
