"""Graph modeling and flood-aware routing for emergency access."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge

logger = logging.getLogger(__name__)

# Default free-flow speeds by OpenStreetMap highway classification (km/h -> m/s)
DEFAULT_SPEEDS_KMH: Dict[str, float] = {
    "motorway": 80.0,
    "trunk": 60.0,
    "primary": 50.0,
    "secondary": 40.0,
    "tertiary": 30.0,
    "residential": 25.0,
    "unclassified": 25.0,
    "living_street": 15.0,
    "service": 15.0,
}


def highway_to_speed_mps(highway: Any) -> float:
    """Convert highway tag to speed in meters per second."""
    if isinstance(highway, list) and highway:
        highway = highway[0]
    hw = str(highway).lower()
    kmh = DEFAULT_SPEEDS_KMH.get(hw, 25.0)
    return kmh * (1000.0 / 3600.0)


def build_road_graph(roads_gdf: gpd.GeoDataFrame) -> nx.DiGraph:
    """Construct a directed NetworkX graph from a roads GeoDataFrame.
    
    Nodes store:
      - x, y: coordinate in projected CRS
    Edges store:
      - length: length in meters
      - highway: OSM highway type
      - free_speed_mps: speed in m/s
      - travel_time: length / free_speed_mps (seconds)
      - geometry: Shapely LineString
      - u, v, key: OSM identifier tuple
    """
    G = nx.DiGraph()

    for idx, row in roads_gdf.iterrows():
        u = row.get("u")
        v = row.get("v")
        geom = row.geometry

        if geom is None or geom.is_empty:
            continue

        coords = list(geom.coords)
        u_pt = coords[0]
        v_pt = coords[-1]

        # Use u and v if available; otherwise use coordinate tuples
        u_id = u if u is not None and not (isinstance(u, float) and np.isnan(u)) else f"{u_pt[0]:.2f}_{u_pt[1]:.2f}"
        v_id = v if v is not None and not (isinstance(v, float) and np.isnan(v)) else f"{v_pt[0]:.2f}_{v_pt[1]:.2f}"

        if u_id not in G:
            G.add_node(u_id, x=u_pt[0], y=u_pt[1])
        if v_id not in G:
            G.add_node(v_id, x=v_pt[0], y=v_pt[1])

        length = float(row.get("length", geom.length))
        if length <= 0:
            length = geom.length

        speed_mps = highway_to_speed_mps(row.get("highway", "residential"))
        travel_time = length / max(speed_mps, 0.5)

        edge_attrs = {
            "index": idx,
            "length": length,
            "highway": str(row.get("highway", "residential")),
            "free_speed_mps": speed_mps,
            "travel_time": travel_time,
            "danger_score": float(row.get("danger_score", 0.0)),
            "geometry": geom,
        }

        # Add directed edge u -> v (and reverse v -> u for undirected/non-OSMnx road layers)
        G.add_edge(u_id, v_id, **edge_attrs)
        if u is None or (isinstance(u, float) and np.isnan(u)):
            G.add_edge(v_id, u_id, **edge_attrs)

        # Check if bidirectional (oneway is False or 0)
        oneway = row.get("oneway", False)
        if oneway in (False, 0, "0", "false", "False", "no"):
            rev_attrs = dict(edge_attrs)
            rev_attrs["geometry"] = LineString(coords[::-1])
            G.add_edge(v_id, u_id, **rev_attrs)

    logger.info("Constructed road graph with %d nodes and %d edges.", G.number_of_nodes(), G.number_of_edges())
    return G


def apply_flood_to_graph(
    G: nx.DiGraph,
    enriched_roads_gdf: gpd.GeoDataFrame,
    vehicle_class: str = "emergency",
    danger_penalty_weight: float = 100.0,
) -> nx.DiGraph:
    """Create a flood-penalized graph for a specific vehicle class.
    
    Impassable edges are removed.
    Passable edges have travel times penalized by degraded speeds and danger scores:
      travel_time_flood = (travel_time / speed_factor) + (danger_score * danger_penalty_weight)
    """
    G_flood = G.copy()

    pass_col = f"passable_{vehicle_class.lower()}"
    speed_col = f"speed_factor_{vehicle_class.lower()}"

    # Build lookup by original row index
    if pass_col not in enriched_roads_gdf.columns:
        logger.warning("Passability column %s not found in roads GeoDataFrame.", pass_col)
        return G_flood

    pass_dict = enriched_roads_gdf[pass_col].to_dict()
    speed_dict = enriched_roads_gdf[speed_col].to_dict() if speed_col in enriched_roads_gdf.columns else {}
    danger_dict = enriched_roads_gdf["danger_score"].to_dict() if "danger_score" in enriched_roads_gdf.columns else {}

    edges_to_remove = []
    for u, v, data in G_flood.edges(data=True):
        idx = data.get("index")
        if idx is not None and idx in pass_dict:
            is_passable = pass_dict[idx]
            if not is_passable:
                edges_to_remove.append((u, v))
                continue

            speed_factor = float(speed_dict.get(idx, 1.0))
            danger = float(danger_dict.get(idx, 0.0))

            base_time = data.get("travel_time", 1.0)
            degraded_time = base_time / max(speed_factor, 0.05)
            # Add routing penalty to strongly prefer lower danger roads
            penalized_time = degraded_time + (danger * danger_penalty_weight)

            data["travel_time"] = penalized_time
            data["flood_speed_factor"] = speed_factor
            data["danger_score"] = danger

    G_flood.remove_edges_from(edges_to_remove)
    logger.info(
        "Applied flood conditions (%s): removed %d impassable edges, %d edges remain.",
        vehicle_class,
        len(edges_to_remove),
        G_flood.number_of_edges(),
    )
    return G_flood


def find_nearest_node(G: nx.DiGraph, point: Point) -> Any:
    """Find the nearest graph node to a given Shapely Point (x, y)."""
    best_node = None
    min_dist_sq = float("inf")
    px, py = point.x, point.y

    for n, data in G.nodes(data=True):
        nx_val = data.get("x", 0.0)
        ny_val = data.get("y", 0.0)
        d2 = (px - nx_val) ** 2 + (py - ny_val) ** 2
        if d2 < min_dist_sq:
            min_dist_sq = d2
            best_node = n

    return best_node


def find_safe_route(
    G: nx.DiGraph,
    origin_node: Any,
    dest_node: Any,
    weight: str = "travel_time",
) -> Optional[Dict[str, Any]]:
    """Compute optimal safe path between two nodes using Dijkstra's algorithm.
    
    Returns
    -------
    dict with:
      - 'path': list of node IDs
      - 'travel_time_sec': total travel time
      - 'total_length_m': total distance
      - 'geometry': LineString of the complete path
    or None if unreachable.
    """
    if origin_node not in G or dest_node not in G:
        return None

    try:
        path = nx.shortest_path(G, source=origin_node, target=dest_node, weight=weight)
        travel_time = nx.shortest_path_length(G, source=origin_node, target=dest_node, weight=weight)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

    # Reconstruct route geometry and total physical distance
    geom_parts = []
    total_length = 0.0

    for i in range(len(path) - 1):
        u = path[i]
        v = path[i + 1]
        edge_data = G.get_edge_data(u, v)
        if edge_data:
            total_length += edge_data.get("length", 0.0)
            if "geometry" in edge_data:
                geom_parts.append(edge_data["geometry"])
            else:
                u_d = G.nodes[u]
                v_d = G.nodes[v]
                geom_parts.append(LineString([(u_d["x"], u_d["y"]), (v_d["x"], v_d["y"])]))

    if geom_parts:
        merged = linemerge(geom_parts)
        if isinstance(merged, MultiLineString):
            # Take longest or collect all coordinates
            all_coords = []
            for line in merged.geoms:
                all_coords.extend(list(line.coords))
            route_geom = LineString(all_coords) if len(all_coords) >= 2 else geom_parts[0]
        else:
            route_geom = merged
    else:
        route_geom = None

    return {
        "path": path,
        "travel_time_sec": travel_time,
        "total_length_m": total_length,
        "geometry": route_geom,
    }
