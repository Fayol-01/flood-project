"""Tests for Road Risk & Vehicle Passability Module."""

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString

from src.road_risk.danger import compute_danger_score, depth_to_subscore
from src.road_risk.passability import check_vehicle_passability, load_vehicle_thresholds
from src.road_risk.pipeline import evaluate_road_risk
from src.road_risk.sampler import sample_road_depths


def test_depth_to_subscore():
    assert depth_to_subscore(0.0) == 0.0
    assert depth_to_subscore(0.04) == 0.0
    assert depth_to_subscore(0.10) > 0.0
    assert depth_to_subscore(0.20) > 0.30
    assert depth_to_subscore(0.60) == 1.0

    # Vectorized check
    arr = np.array([0.02, 0.10, 0.25, 0.40, 0.80])
    res = depth_to_subscore(arr)
    assert len(res) == 5
    assert np.all(np.diff(res) >= 0)  # Monotonically increasing


def test_compute_danger_score():
    score_dry = compute_danger_score(0.0, 0.0, is_confident=True)
    assert score_dry == 0.0

    score_wet = compute_danger_score(0.30, 0.20, is_confident=True)
    assert score_wet > 0.3

    # Epistemic penalty when not confident
    score_unconfident = compute_danger_score(0.30, 0.20, is_confident=False, uncertainty_penalty=0.10)
    assert pytest.approx(score_unconfident, abs=1e-4) == min(1.0, score_wet + 0.10)


def test_vehicle_passability():
    # Sedan threshold is 0.20m
    sedan_pass = check_vehicle_passability(0.15, vehicle_class="sedan")
    assert sedan_pass["passable"] is True
    assert 0.0 < sedan_pass["speed_factor"] <= 1.0

    sedan_fail = check_vehicle_passability(0.25, vehicle_class="sedan")
    assert sedan_fail["passable"] is False
    assert sedan_fail["speed_factor"] == 0.0

    # Emergency threshold is 0.45m -> should pass 0.25m
    emg_pass = check_vehicle_passability(0.25, vehicle_class="emergency")
    assert emg_pass["passable"] is True


def test_sample_road_depths_and_pipeline():
    # 10x10 raster, origin (100, 100), pixel size 10m
    affine = from_origin(100.0, 100.0, 10.0, 10.0)
    depth_grid = np.zeros((10, 10), dtype=np.float32)
    # Put water in center (row 4, col 4)
    depth_grid[4, 4] = 0.30

    line = LineString([(105.0, 95.0), (145.0, 55.0)])  # passes across the center
    gdf = gpd.GeoDataFrame({"id": [1], "geometry": [line]}, crs="EPSG:32643")

    sampled = sample_road_depths(gdf, depth_grid, affine_transform=affine, sample_spacing_m=10.0)
    assert "mean_depth" in sampled.columns
    assert "max_depth" in sampled.columns
    assert sampled["max_depth"].iloc[0] > 0.0

    # Full pipeline
    enriched = evaluate_road_risk(gdf, depth_grid, affine_transform=affine)
    assert "danger_score" in enriched.columns
    assert "passable_sedan" in enriched.columns
    assert "passable_emergency" in enriched.columns
