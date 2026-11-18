import numpy as np
import pytest
import torch

from src.surrogate.fno import FloodFNO2d
from src.surrogate.loss import DataLoss, MassBalanceLoss, PhysicsInformedLoss
from src.surrogate.predict import compute_csi
from src.surrogate.unet import FloodUNet


def test_unet_forward_shape():
    model = FloodUNet(in_channels=5, out_channels=1, base_features=16)
    x = torch.randn(2, 5, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)
    # Output non-negative (ReLU head)
    assert (out >= 0.0).all()


def test_fno_forward_shape():
    model = FloodFNO2d(in_channels=5, out_channels=1, modes1=8, modes2=8, width=16)
    x = torch.randn(2, 5, 64, 64)
    out = model(x)
    assert out.shape == (2, 1, 64, 64)
    # Output non-negative
    assert (out >= 0.0).all()


def test_losses():
    pred = torch.tensor([[[[0.5, 0.2], [0.1, 0.0]]]], requires_grad=True)
    target = torch.tensor([[[[0.4, 0.2], [0.0, 0.0]]]])
    prev = torch.tensor([[[[0.0, 0.0], [0.0, 0.0]]]])
    rain = torch.tensor([[[[50.0, 50.0], [50.0, 50.0]]]])
    infil = torch.tensor([[[[10.0, 10.0], [10.0, 10.0]]]])

    loss_fn = PhysicsInformedLoss(alpha_data=1.0, alpha_mass=0.1)
    loss, breakdown = loss_fn(pred, target, prev, rain, infil)

    assert loss > 0.0
    assert "loss_data" in breakdown
    assert "loss_mass" in breakdown
    loss.backward()
    assert pred.grad is not None


def test_csi_metric():
    pred = np.array([True, True, False, False])
    true = np.array([True, False, True, False])
    # TP=1, FP=1, FN=1 -> 1 / 3 = 0.3333
    csi = compute_csi(pred, true)
    assert pytest.approx(csi, 0.01) == 0.3333
