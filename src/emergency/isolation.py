"""Facility isolation detection under flood-induced road closures."""

import logging
from typing import Any, List, Optional
import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import Point

from src.emergency.graph import find_nearest_node

logger = logging.getLogger(__name__)


def identify_boundary_entry_nodes(G: nx.DiGraph, margin_ratio: float = 0.05) -> List[Any]:
    """Identify gateway/entry nodes lying along the boundary perimeter of the network."""
    xs = [d["x"] for _, d in G.nodes(data=True) if "x" in d]
    ys = [d["y"] for _, d in G.nodes(data=True) if "y" in d]

    if not xs or not ys:
        return list(G.nodes())

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    dx = (max_x - min_x) * margin_ratio
    dy = (max_y - min_y) * margin_ratio

    entry_nodes = []
    for n, d in G.nodes(data=True):
        x, y = d.get("x", 0.0), d.get("y", 0.0)
        if x <= min_x + dx or x >= max_x - dx or y <= min_y + dy or y >= max_y - dy:
            entry_nodes.append(n)

    logger.info("Identified %d boundary entry nodes for catchment.", len(entry_nodes))
    return entry_nodes


def detect_facility_isolation(
    G_flood: nx.DiGraph,
    facilities_gdf: gpd.GeoDataFrame,
    entry_nodes: Optional[List[Any]] = None,
    weight: str = "travel_time",
) -> gpd.GeoDataFrame:
    """Assess whether critical emergency facilities (hospitals, fire stations, police)
    are accessible from exterior entry points or cut off by floodwaters.
    
    Parameters
    ----------
    G_flood : nx.DiGraph
        Flood-penalized network with impassable edges removed.
    facilities_gdf : GeoDataFrame
        Point locations of emergency facilities in matching projected CRS.
    entry_nodes : list, optional
        List of entry gateway nodes. If None, automatically derived from boundary.
    weight : str
        Edge weight attribute for travel time calculation.
        
    Returns
    -------
    GeoDataFrame with added columns:
      - is_isolated: bool
      - access_time_sec: float (inf if isolated)
      - nearest_node: node ID
      - best_entry_node: node ID or None
    """
    res_gdf = facilities_gdf.copy()

    if entry_nodes is None or len(entry_nodes) == 0:
        entry_nodes = identify_boundary_entry_nodes(G_flood)

    # Compute multi-source shortest paths from all entry nodes simultaneously
    # nx.multi_source_dijkstra_path_length computes distance from ANY node in entry_nodes
    valid_entries = [e for e in entry_nodes if e in G_flood]

    if not valid_entries:
        logger.warning("No valid entry nodes found in flood graph! All facilities will be marked isolated.")
        distances_from_entries = {}
    else:
        try:
            distances_from_entries = nx.multi_source_dijkstra_path_length(
                G_flood, sources=valid_entries, weight=weight
            )
        except Exception as ex:
            logger.warning("Multi-source Dijkstra failed: %s", ex)
            distances_from_entries = {}

    is_isolated_list = []
    access_time_list = []
    nearest_nodes_list = []

    for geom in res_gdf.geometry:
        if geom is None or geom.is_empty:
            is_isolated_list.append(True)
            access_time_list.append(float("inf"))
            nearest_nodes_list.append(None)
            continue

        pt = geom if isinstance(geom, Point) else geom.centroid
        near_node = find_nearest_node(G_flood, pt)

        if near_node is None or near_node not in G_flood:
            is_isolated_list.append(True)
            access_time_list.append(float("inf"))
            nearest_nodes_list.append(None)
        elif near_node in distances_from_entries:
            time_val = float(distances_from_entries[near_node])
            is_isolated_list.append(False)
            access_time_list.append(round(time_val, 2))
            nearest_nodes_list.append(near_node)
        else:
            is_isolated_list.append(True)
            access_time_list.append(float("inf"))
            nearest_nodes_list.append(near_node)

    res_gdf["is_isolated"] = is_isolated_list
    res_gdf["access_time_sec"] = access_time_list
    res_gdf["nearest_node"] = nearest_nodes_list

    num_iso = sum(is_isolated_list)
    logger.info("Facility isolation analysis complete: %d/%d isolated.", num_iso, len(res_gdf))
    return res_gdf
