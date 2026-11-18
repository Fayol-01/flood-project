"""Emergency service catchment isochrone polygon computation."""

import logging
from typing import Any, Dict, List, Optional
import networkx as nx
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union

logger = logging.getLogger(__name__)


def compute_isochrones(
    G: nx.DiGraph,
    origin_node: Any,
    cutoffs_sec: List[int] = [300, 600, 900],  # 5, 10, 15 minutes
    weight: str = "travel_time",
    buffer_distance_m: float = 50.0,
) -> Dict[int, Polygon]:
    """Compute reachability isochrone polygons around an emergency origin node.
    
    Parameters
    ----------
    G : nx.DiGraph
        Road network graph (optionally flood-penalized).
    origin_node : Any
        Starting node ID (e.g. hospital or ambulance station).
    cutoffs_sec : list of int
        Travel time cutoffs in seconds (e.g. [300, 600, 900]).
    weight : str
        Edge attribute to use as cost.
    buffer_distance_m : float
        Buffer around reachable nodes to form continuous polygon area.
        
    Returns
    -------
    dict mapping cutoff_sec -> Shapely Polygon
    """
    if origin_node not in G:
        logger.warning("Origin node %s not in graph.", origin_node)
        return {}

    max_cutoff = max(cutoffs_sec)
    try:
        travel_times = nx.single_source_dijkstra_path_length(
            G, source=origin_node, cutoff=max_cutoff, weight=weight
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return {}

    isochrones: Dict[int, Polygon] = {}

    for cutoff in sorted(cutoffs_sec):
        reachable_nodes = [n for n, t in travel_times.items() if t <= cutoff]
        if not reachable_nodes:
            continue

        pts = []
        for n in reachable_nodes:
            d = G.nodes[n]
            if "x" in d and "y" in d:
                pts.append(Point(d["x"], d["y"]))

        if not pts:
            continue

        # Buffer each reachable point and take unary union for smooth realistic catchment
        buffered_pts = [p.buffer(buffer_distance_m) for p in pts]
        poly = unary_union(buffered_pts)

        if isinstance(poly, Polygon):
            isochrones[cutoff] = poly
        else:
            # MultiPolygon: take convex hull or keep largest
            isochrones[cutoff] = poly.convex_hull

    return isochrones
