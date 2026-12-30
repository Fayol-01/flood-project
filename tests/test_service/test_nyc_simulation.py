"""Simulation & API integration tests for Lower Manhattan, NYC (2m LiDAR) and multi-city switching."""

import pytest
from fastapi.testclient import TestClient

from src.service.api import app


@pytest.fixture(scope="module")
def nyc_client():
    with TestClient(app) as client:
        yield client
        # Restore default TVM state cleanly after module tests
        client.post("/api/city/select", json={"city_id": "thiruvananthapuram_central"})


def test_cities_registry_includes_tvm_and_nyc(nyc_client):
    resp = nyc_client.get("/api/cities")
    assert resp.status_code == 200
    data = resp.json()
    ids = [c["city_id"] for c in data["cities"]]
    assert "thiruvananthapuram_central" in ids
    assert "nyc_lower_manhattan" in ids


def test_switch_to_nyc_lower_manhattan(nyc_client):
    resp = nyc_client.post("/api/city/select", json={"city_id": "nyc_lower_manhattan"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["city_id"] == "nyc_lower_manhattan"
    assert data["crs"] == "EPSG:32618"
    assert data["cell_size_m"] == 2.0
    assert data["width"] == 512
    assert data["height"] == 512
    assert data["forecast_meta"]["peak_depth_m"] >= 0.0


def test_nyc_simulation_presets_and_monotonic_severity(nyc_client):
    nyc_client.post("/api/city/select", json={"city_id": "nyc_lower_manhattan"})

    r_10 = nyc_client.post("/api/forecast", json={"mode": "simulation", "scenario_preset": "10yr"})
    assert r_10.status_code == 200
    d_10 = r_10.json()
    assert d_10["city_id"] == "nyc_lower_manhattan"
    assert d_10["time_steps"] == 12
    assert d_10["step_minutes"] == 5

    r_100 = nyc_client.post("/api/forecast", json={"mode": "simulation", "scenario_preset": "100yr"})
    assert r_100.status_code == 200
    d_100 = r_100.json()
    assert d_100["peak_depth_m"] > 0.0
    assert d_100["peak_depth_m"] >= d_10["peak_depth_m"]
    assert d_100["inundated_area_ha"] > 0.0
    assert d_100["peak_depth_m"] > 0.2
    assert d_100["inundated_area_ha"] >= d_10["inundated_area_ha"]

    r_ida = nyc_client.post("/api/forecast", json={"mode": "simulation", "scenario_preset": "ida2021"})
    assert r_ida.status_code == 200
    assert r_ida.json()["peak_depth_m"] > 0.2


def test_nyc_terrain_3d_grid_and_bbox(nyc_client):
    resp = nyc_client.get("/api/terrain/3d")
    assert resp.status_code == 200
    d = resp.json()
    assert d["city_id"] == "nyc_lower_manhattan"
    assert d["width"] == 512
    assert d["height"] == 512
    assert d["cell_size_m"] == 2.0
    min_lon, min_lat, max_lon, max_lat = d["bbox"]
    assert -74.03 < min_lon < max_lon < -73.99
    assert 40.69 < min_lat < max_lat < 40.72
    assert len(d["depth_series"]) == d["time_steps"]


def test_nyc_roads_facilities_routing_and_planning(nyc_client):
    # Road risk
    r_risk = nyc_client.get("/api/risk/3?vehicle_class=emergency")
    assert r_risk.status_code == 200
    risk_data = r_risk.json()
    assert risk_data["type"] == "FeatureCollection"
    assert len(risk_data["features"]) > 50

    # Facility isolation
    r_iso = nyc_client.get("/api/isolation/3?vehicle_class=emergency")
    assert r_iso.status_code == 200
    iso_data = r_iso.json()
    assert iso_data["type"] == "FeatureCollection"
    assert len(iso_data["features"]) >= 10

    # Safe emergency route at onset step 0 inside Lower Manhattan
    r_route = nyc_client.post(
        "/api/route",
        json={
            "origin": [-74.0130, 40.7045],
            "destination": [-74.0075, 40.7075],
            "vehicle_class": "emergency",
            "time_step": 0,
        },
    )
    assert r_route.status_code == 200
    route = r_route.json()
    assert route["success"] is True
    assert route["travel_time_min"] > 0
    assert route["geometry"]["type"] == "LineString"

    # What-if planning drain basin inside Lower Manhattan
    r_plan = nyc_client.post(
        "/api/planning/edit",
        json={
            "intervention_type": "drain",
            "bounds": [-74.013, 40.704, -74.008, 40.708],
            "magnitude_m": 2.0,
            "rainfall_mm_hr": [0.0, 40.0, 90.0, 40.0],
        },
    )
    assert r_plan.status_code == 200
    plan = r_plan.json()
    assert "spared_area_ha" in plan
    assert "percent_area_reduction" in plan
