"""Tests for Planning Sandbox Module."""

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString
import torch
import torch.nn as nn

from src.planning.diff import compute_flood_diff
from src.planning.edits import add_drain_basin, add_flood_barrier, raise_road_embankment
from src.planning.sandbox import run_whatif_rollout


@pytest.fixture
def base_terrain():
    # 20x20 DEM at 10m resolution, origin (0, 200)
    affine = from_origin(0.0, 200.0, 10.0, 10.0)
    dem = np.full((20, 20), 10.0, dtype=np.float32)
    return dem, affine


def test_add_drain_basin(base_terrain):
    dem, affine = base_terrain
    # Excavate bbox between (50, 50) and (100, 100)
    edited = add_drain_basin(dem, bounds=(50, 50, 100, 100), affine_transform=affine, depression_depth_m=2.0)
    assert np.min(edited) == 8.0
    assert np.max(edited) == 10.0
    assert np.sum(edited < 10.0) > 0


def test_raise_road_embankment(base_terrain):
    dem, affine = base_terrain
    road = LineString([(20, 100), (180, 100)])
    edited = raise_road_embankment(dem, road, affine_transform=affine, raise_height_m=1.0)
    assert np.max(edited) == 11.0
    assert np.min(edited) == 10.0


def test_add_flood_barrier(base_terrain):
    dem, affine = base_terrain
    barrier = LineString([(100, 20), (100, 180)])
    edited = add_flood_barrier(dem, barrier, affine_transform=affine, barrier_height_m=1.5)
    assert np.max(edited) == 11.5


def test_compute_flood_diff():
    base = np.full((10, 10), 0.20, dtype=np.float32)
    edit = np.full((10, 10), 0.10, dtype=np.float32)

    diff = compute_flood_diff(base, edit, cell_size_m=30.0)
    assert diff["max_reduction_m"] == pytest.approx(0.10, abs=1e-4)
    assert diff["mean_reduction_inundated_m"] == pytest.approx(0.10, abs=1e-4)
    assert diff["spared_area_ha"] >= 0.0


def test_run_whatif_rollout():
    # Simple toy conv model
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(5, 1, kernel_size=1)
        def forward(self, x):
            return torch.relu(self.conv(x))

    model = ToyModel()
    model.eval()

    dem = np.full((10, 10), 5.0, dtype=np.float32)
    manning = np.full((10, 10), 0.03, dtype=np.float32)
    infil = np.full((10, 10), 10.0, dtype=np.float32)
    rain = np.array([20.0, 30.0, 10.0], dtype=np.float32)

    norm_stats = {
        "dem": {"mean": 5.0, "std": 1.0},
        "rainfall": {"max": 100.0},
    }

    mean_roll, std_roll = run_whatif_rollout(
        edited_dem=dem,
        manning=manning,
        infiltration=infil,
        rainfall_series=rain,
        models=[model],
        norm_stats=norm_stats,
        device=torch.device("cpu"),
    )

    assert mean_roll.shape == (3, 10, 10)
    assert np.all(mean_roll >= 0.0)
