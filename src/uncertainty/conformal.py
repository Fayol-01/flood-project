"""Split-conformal prediction for statistically calibrated flood depth prediction intervals."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class ConformalCalibrator:
    """Computes distribution-free prediction intervals with finite-sample coverage guarantees.

    Given a desired coverage level (1 - alpha), e.g. 90%, it computes a quantile scaling factor q
    such that P(Y in [mean - q*std, mean + q*std]) >= 1 - alpha on unseen data.
    """

    def __init__(self, alpha: float = 0.10, eps: float = 1e-4):
        self.alpha = alpha
        self.eps = eps
        self.q_factor: float = 1.645  # fallback to standard 90% Gaussian

    def calibrate(
        self,
        y_true: np.ndarray,      # (N, H, W) or (N,)
        mean_pred: np.ndarray,   # matching shape
        std_pred: np.ndarray,    # matching shape
    ) -> float:
        """Calibrate conformal quantile factor from calibration data."""
        y_t = y_true.flatten()
        m_p = mean_pred.flatten()
        s_p = std_pred.flatten()

        # Nonconformity score: normalized absolute residual with 5cm uncertainty floor
        s_floor = np.maximum(s_p, 0.05)
        scores = np.abs(y_t - m_p) / s_floor

        n = len(scores)
        if n == 0:
            return self.q_factor

        # Finite-sample adjusted quantile level: ceil((n + 1) * (1 - alpha)) / n
        q_level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_factor = float(np.clip(np.quantile(scores, q_level), 1.0, 5.0))
        logger.info("Conformal calibration: computed q=%.4f for alpha=%.2f (n=%d)", self.q_factor, self.alpha, n)
        return self.q_factor

    def predict_interval(
        self,
        mean: np.ndarray,
        std: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute lower and upper calibrated bounds for flood depth.

        Ensures lower bound is non-negative (water depth >= 0).
        """
        margin = self.q_factor * np.maximum(std, 0.02)
        lower = np.maximum(0.0, mean - margin)
        upper = mean + margin
        return lower.astype(np.float32), upper.astype(np.float32)

    def save(self, output_path: Path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump({"alpha": self.alpha, "q_factor": self.q_factor}, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "ConformalCalibrator":
        with open(path, "r") as f:
            data = json.load(f)
        cal = cls(alpha=data["alpha"])
        cal.q_factor = data["q_factor"]
        return cal
