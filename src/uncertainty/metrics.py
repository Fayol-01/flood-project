"""Uncertainty quantification validation metrics: empirical coverage, interval width, and CRPS."""

from typing import Dict
import numpy as np


def compute_coverage_and_width(
    y_true: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
) -> Dict[str, float]:
    """Calculate empirical coverage rate and mean interval width."""
    y = y_true.flatten()
    lo = lower_bound.flatten()
    hi = upper_bound.flatten()

    covered = np.logical_and(y >= lo, y <= hi)
    coverage_rate = float(np.mean(covered))
    mean_width = float(np.mean(hi - lo))

    return {
        "empirical_coverage": coverage_rate,
        "mean_interval_width_m": mean_width,
    }


def compute_crps_gaussian(
    y_true: np.ndarray,
    mean_pred: np.ndarray,
    std_pred: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Continuous Ranked Probability Score (CRPS) for Gaussian predictive distribution."""
    from scipy.stats import norm

    y = y_true.flatten()
    m = mean_pred.flatten()
    s = np.maximum(std_pred.flatten(), eps)

    z = (y - m) / s
    crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))
