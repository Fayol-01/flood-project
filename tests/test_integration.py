"""End-to-end integration test: rainfall -> surrogate rollout -> road risk -> emergency routing -> API."""

import pytest
from fastapi.testclient import TestClient
from src.service.api import app


def test_end_to_end_pipeline():
    with TestClient(app) as client:
        # 1. Check health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "online"

        # 2. Trigger a 4-hour severe convective rainfall forecast
        storm_payload = {
            "rainfall_mm_hr": [5.0, 35.0, 85.0, 40.0],
            "use_live_openmeteo": False,
        }
        forecast_resp = client.post("/api/forecast", json=storm_payload)
        assert forecast_resp.status_code == 200
        forecast_data = forecast_resp.json()
        assert forecast_data["time_steps"] == 4
        assert forecast_data["peak_depth_m"] > 0

        # 3. Fetch road risk for peak storm step (T+2)
        risk_resp = client.get("/api/risk/2?vehicle_class=emergency")
        assert risk_resp.status_code == 200
        risk_geojson = risk_resp.json()
        assert risk_geojson["type"] == "FeatureCollection"
        assert len(risk_geojson["features"]) > 0

        # Check road properties
        first_road = risk_geojson["features"][0]["properties"]
        assert "danger_score" in first_road
        assert "passable_emergency" in first_road

        # 4. Check critical facility isolation
        iso_resp = client.get("/api/isolation/2?vehicle_class=emergency")
        assert iso_resp.status_code == 200
        iso_geojson = iso_resp.json()
        assert iso_geojson["type"] == "FeatureCollection"

        # 5. Compute emergency route between two points in central Trivandrum (test dry/onset step 0)
        route_payload = {
            "origin": [76.945, 8.490],       # Central station
            "destination": [76.955, 8.510],  # Hospital area
            "vehicle_class": "emergency",
            "time_step": 0,
        }
        route_resp = client.post("/api/route", json=route_payload)
        assert route_resp.status_code == 200
        route_data = route_resp.json()
        assert route_data["success"] is True
        assert route_data["travel_time_min"] > 0
        assert route_data["geometry"]["type"] == "LineString"

        # 6. Apply what-if planning intervention (excavate retention pond)
        plan_payload = {
            "intervention_type": "drain",
            "bounds": [76.940, 8.495, 76.955, 8.510],
            "magnitude_m": 2.0,
            "rainfall_mm_hr": [0.0, 40.0, 70.0, 30.0],
        }
        plan_resp = client.post("/api/planning/edit", json=plan_payload)
        assert plan_resp.status_code == 200
        plan_data = plan_resp.json()
        assert "spared_area_ha" in plan_data
        assert "percent_area_reduction" in plan_data
