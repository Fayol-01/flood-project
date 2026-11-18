"""Tests for Uncertainty Quantification module (Ensemble & Conformal Calibration)."""

import json
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.uncertainty.conformal import ConformalCalibrator
from src.uncertainty.dropout import predict_mc_dropout
from src.uncertainty.ensemble import compute_confidence_mask, load_ensemble, predict_ensemble
from src.uncertainty.metrics import compute_coverage_and_width, compute_crps_gaussian


def test_conformal_calibrator_guarantee():
    np.random.seed(42)
    N = 1000
    y_true = np.random.normal(loc=1.0, scale=0.2, size=N)
    y_pred = np.ones(N) * 1.0
    y_std = np.ones(N) * 0.2

    calibrator = ConformalCalibrator(alpha=0.10)
    q = calibrator.calibrate(y_true, y_pred, y_std)
    assert q > 0

    lower, upper = calibrator.predict_interval(y_pred, y_std)
    metrics = compute_coverage_and_width(y_true, lower, upper)
    # Empirical coverage should be approximately >= 1 - alpha (90%)
    assert metrics["empirical_coverage"] >= 0.88


def test_conformal_save_load(tmp_path):
    calibrator = ConformalCalibrator(alpha=0.05)
    calibrator.q_factor = 2.45
    p = tmp_path / "calibrator.json"
    calibrator.save(p)
    assert p.exists()

    loaded = ConformalCalibrator.load(p)
    assert loaded.alpha == 0.05
    assert loaded.q_factor == 2.45


def test_confidence_mask():
    std_map = np.array([[0.05, 0.25], [0.10, 0.40]], dtype=np.float32)
    # Threshold at 0.20
    mask = compute_confidence_mask(std_map, max_std_threshold=0.20)
    assert mask[0, 0] == True
    assert mask[0, 1] == False
    assert mask[1, 0] == True
    assert mask[1, 1] == False


def test_crps_gaussian():
    y_true = np.array([1.0, 2.0])
    y_mean = np.array([1.0, 2.0])
    y_std = np.array([0.1, 0.1])
    crps = compute_crps_gaussian(y_true, y_mean, y_std)
    assert crps >= 0.0
    assert crps < 0.1  # Very low error for perfect mean


def test_mc_dropout():
    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.Dropout(0.5),
        nn.Linear(20, 1)
    )
    x = torch.randn(2, 10)
    mean, std = predict_mc_dropout(model, x, n_passes=5)
    assert mean.shape == (2, 1)
    assert std.shape == (2, 1)
