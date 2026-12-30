"""Tests for FastAPI Service and Endpoints."""

import pytest
from fastapi.testclient import TestClient
from src.service.api import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert data["study_area"] == "thiruvananthapuram_central"


def test_dashboard_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "FloodAI Twin" in resp.text


def test_forecast_endpoint(client):
    payload = {"rainfall_mm_hr": [0.0, 10.0, 30.0, 10.0]}
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["time_steps"] == 4
    assert data["step_minutes"] == 5
    assert "peak_depth_m" in data


def test_road_risk_endpoint(client):
    resp = client.get("/api/risk/1?vehicle_class=emergency")
    assert resp.status_code == 200
    data = resp.json()
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) > 0


def test_facility_isolation_endpoint(client):
    resp = client.get("/api/isolation/1?vehicle_class=emergency")
    assert resp.status_code == 200
    data = resp.json()
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) > 0


def test_isochrone_endpoint(client):
    resp = client.get("/api/isochrone?cutoffs=300,600")
    assert resp.status_code == 200
    data = resp.json()
    assert data["type"] == "FeatureCollection"


def test_planning_edit_endpoint(client):
    payload = {
        "intervention_type": "drain",
        "bounds": [76.940, 8.495, 76.955, 8.510],
        "magnitude_m": 2.0,
        "rainfall_mm_hr": [0.0, 30.0, 50.0],
    }
    resp = client.post("/api/planning/edit", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "spared_area_ha" in data
    assert "percent_area_reduction" in data


def test_list_scenarios_endpoint(client):
    resp = client.get("/api/scenarios")
    assert resp.status_code == 200
    data = resp.json()
    assert "live" in data
    assert "50yr" in data
    assert "august2018" in data


def test_forecast_scenario_preset(client):
    payload = {"mode": "simulation", "scenario_preset": "10yr"}
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "Scenario Simulation"
    assert data["step_minutes"] == 5
    assert "peak_depth_m" in data


def test_3d_terrain_endpoint(client):
    resp = client.get("/api/terrain/3d")
    assert resp.status_code == 200
    data = resp.json()
    assert data["width"] == 150
    assert data["height"] == 150
    assert "elevation" in data
    assert "depth_series" in data
    assert len(data["depth_series"]) > 0
