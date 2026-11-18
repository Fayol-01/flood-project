"""Tests for Emergency Access & Routing Module."""

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from shapely.geometry import LineString, Point

from src.emergency.graph import (
    apply_flood_to_graph,
    build_road_graph,
    find_nearest_node,
    find_safe_route,
)
from src.emergency.isochrone import compute_isochrones
from src.emergency.isolation import detect_facility_isolation, identify_boundary_entry_nodes


@pytest.fixture
def toy_network():
    # 4 nodes in a square: (0,0), (100,0), (100,100), (0,100)
    # Edge 0: (0,0) -> (100,0)
    # Edge 1: (100,0) -> (100,100)
    # Edge 2: (0,0) -> (0,100)
    # Edge 3: (0,100) -> (100,100)
    lines = [
        LineString([(0, 0), (100, 0)]),
        LineString([(100, 0), (100, 100)]),
        LineString([(0, 0), (0, 100)]),
        LineString([(0, 100), (100, 100)]),
    ]
    gdf = gpd.GeoDataFrame(
        {
            "u": ["N1", "N2", "N1", "N4"],
            "v": ["N2", "N3", "N4", "N3"],
            "highway": ["primary", "secondary", "residential", "residential"],
            "length": [100.0, 100.0, 100.0, 100.0],
            "geometry": lines,
            "oneway": [False, False, False, False],
        },
        crs="EPSG:32643",
    )
    return gdf


def test_build_road_graph(toy_network):
    G = build_road_graph(toy_network)
    assert G.number_of_nodes() == 4
    # Bidirectional 4 edges = 8 directed edges
    assert G.number_of_edges() == 8

    # Check travel time
    edge_data = G.get_edge_data("N1", "N2")
    assert edge_data["travel_time"] > 0
    assert edge_data["free_speed_mps"] > 0


def test_find_safe_route(toy_network):
    G = build_road_graph(toy_network)
    route = find_safe_route(G, "N1", "N3")
    assert route is not None
    assert route["path"][0] == "N1"
    assert route["path"][-1] == "N3"
    assert route["travel_time_sec"] > 0
    assert route["geometry"] is not None


def test_apply_flood_and_rerouting(toy_network):
    G = build_road_graph(toy_network)
    # Mark edge 0 (N1-N2) impassable
    enriched = toy_network.copy()
    enriched["passable_emergency"] = [False, True, True, True]
    enriched["speed_factor_emergency"] = [0.0, 1.0, 1.0, 1.0]
    enriched["danger_score"] = [0.95, 0.05, 0.05, 0.05]

    G_flood = apply_flood_to_graph(G, enriched, vehicle_class="emergency")
    # Impassable edge removed
    assert not G_flood.has_edge("N1", "N2")

    # Route should now detour via N4: N1 -> N4 -> N3
    route = find_safe_route(G_flood, "N1", "N3")
    assert route is not None
    assert route["path"] == ["N1", "N4", "N3"]


def test_detect_facility_isolation(toy_network):
    G = build_road_graph(toy_network)
    # Facility near N3
    facilities = gpd.GeoDataFrame(
        {"name": ["City Hospital"], "geometry": [Point(100, 100)]},
        crs="EPSG:32643",
    )

    # In dry network, reachable from entry node N1
    res_dry = detect_facility_isolation(G, facilities, entry_nodes=["N1"])
    assert res_dry["is_isolated"].iloc[0] == False
    assert res_dry["access_time_sec"].iloc[0] > 0

    # In completely severed network (all edges to N3 cut)
    G_cut = G.copy()
    G_cut.remove_edge("N2", "N3")
    G_cut.remove_edge("N4", "N3")
    res_cut = detect_facility_isolation(G_cut, facilities, entry_nodes=["N1"])
    assert res_cut["is_isolated"].iloc[0] == True


def test_compute_isochrones(toy_network):
    G = build_road_graph(toy_network)
    isochrones = compute_isochrones(G, origin_node="N1", cutoffs_sec=[30, 60])
    assert len(isochrones) > 0
    for cutoff, poly in isochrones.items():
        assert poly.is_valid
        assert poly.area > 0
