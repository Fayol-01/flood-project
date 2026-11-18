"""Physics-informed loss functions for flood surrogate neural network.

Combines standard data fidelity (MSE/Huber) with physical mass conservation.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DataLoss(nn.Module):
    """Data fidelity loss with optional Huber/SmoothL1 weighting."""

    def __init__(self, loss_type: str = "mse", beta: float = 0.05):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.beta = beta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "huber" or self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred, target, beta=self.beta)
        return F.mse_loss(pred, target)


class MassBalanceLoss(nn.Module):
    """Mass conservation penalty ensuring domain volume change matches net rainfall-infiltration.

    Delta_V_predicted = sum(h_t - h_{t-1}) * dx * dy
    Delta_V_expected  = sum(max(0, R_t - I_t)) * dx * dy * dt
    """

    def __init__(self, cell_size_m: float = 30.0, dt_seconds: float = 300.0, eps: float = 1.0):
        super().__init__()
        self.cell_area = cell_size_m * cell_size_m
        self.dt_seconds = dt_seconds
        self.eps = eps

    def forward(
        self,
        pred_depth: torch.Tensor,       # (B, 1, H, W)
        prev_depth: torch.Tensor,       # (B, 1, H, W)
        rain_rate_mm_hr: torch.Tensor,  # (B, 1, H, W)
        infil_rate_mm_hr: torch.Tensor, # (B, 1, H, W)
    ) -> torch.Tensor:
        # Depth change in meters
        delta_h = pred_depth - prev_depth  # (B, 1, H, W)
        delta_vol_pred = torch.sum(delta_h, dim=(-2, -1)) * self.cell_area  # (B, 1)

        # Net rain rate in m/s: (mm/hr) / (1000 * 3600)
        net_rate_m_s = torch.clamp(rain_rate_mm_hr - infil_rate_mm_hr, min=0.0) / 3.6e6
        # Expected volume added over time step dt (m^3)
        delta_vol_expected = torch.sum(net_rate_m_s, dim=(-2, -1)) * self.cell_area * self.dt_seconds

        # Relative discrepancy
        discrepancy = torch.abs(delta_vol_pred - delta_vol_expected) / (torch.abs(delta_vol_expected) + self.eps)
        return torch.mean(discrepancy)


class PhysicsInformedLoss(nn.Module):
    """Combined loss function for surrogate training."""

    def __init__(
        self,
        alpha_data: float = 1.0,
        alpha_mass: float = 0.1,
        loss_type: str = "mse",
        cell_size_m: float = 30.0,
        dt_seconds: float = 300.0,
    ):
        super().__init__()
        self.alpha_data = alpha_data
        self.alpha_mass = alpha_mass
        self.data_loss_fn = DataLoss(loss_type=loss_type)
        self.mass_loss_fn = MassBalanceLoss(cell_size_m=cell_size_m, dt_seconds=dt_seconds)

    def forward(
        self,
        pred_depth: torch.Tensor,
        target_depth: torch.Tensor,
        prev_depth: Optional[torch.Tensor] = None,
        rain_rate: Optional[torch.Tensor] = None,
        infil_rate: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_data = self.data_loss_fn(pred_depth, target_depth)

        if (
            self.alpha_mass > 0.0
            and prev_depth is not None
            and rain_rate is not None
            and infil_rate is not None
        ):
            loss_mass = self.mass_loss_fn(pred_depth, prev_depth, rain_rate, infil_rate)
        else:
            loss_mass = torch.tensor(0.0, device=pred_depth.device)

        total_loss = self.alpha_data * loss_data + self.alpha_mass * loss_mass
        breakdown = {
            "loss_total": float(total_loss.item()),
            "loss_data": float(loss_data.item()),
            "loss_mass": float(loss_mass.item()),
        }
        return total_loss, breakdown
