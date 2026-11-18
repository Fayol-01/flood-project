"""Sample flood depth along vector road network geometries."""

import logging
from typing import Dict, List, Optional, Tuple
import geopandas as gpd
import numpy as np
from rasterio.transform import Affine
from shapely.geometry import LineString, Point

logger = logging.getLogger(__name__)


def sample_road_depths(
    roads_gdf: gpd.GeoDataFrame,
    depth_grid: np.ndarray,      # (H, W) in meters
    affine_transform: Affine,
    sample_spacing_m: float = 15.0,
) -> gpd.GeoDataFrame:
    """Sample flood depth values along each road segment geometry.

    Computes:
      - mean_depth: average depth along road (m)
      - max_depth: worst-case depth along road (m)
      - p95_depth: 95th percentile depth along road (m)
    """
    H, W = depth_grid.shape
    inv_transform = ~affine_transform

    mean_depths = []
    max_depths = []
    p95_depths = []

    for geom in roads_gdf.geometry:
        if geom is None or geom.is_empty:
            mean_depths.append(0.0)
            max_depths.append(0.0)
            p95_depths.append(0.0)
            continue

        length = geom.length
        if length <= sample_spacing_m:
            distances = [length / 2.0]
        else:
            distances = np.arange(0, length, sample_spacing_m).tolist()
            if distances[-1] != length:
                distances.append(length)

        sampled_vals = []
        for d in distances:
            pt = geom.interpolate(d)
            # Convert map coordinates (x, y) to raster pixel (col, row)
            col, row = inv_transform @ (pt.x, pt.y)
            c, r = int(round(col)), int(round(row))
            if 0 <= r < H and 0 <= c < W:
                v = float(depth_grid[r, c])
                sampled_vals.append(max(0.0, v))
            else:
                sampled_vals.append(0.0)

        if not sampled_vals:
            mean_depths.append(0.0)
            max_depths.append(0.0)
            p95_depths.append(0.0)
        else:
            arr = np.array(sampled_vals, dtype=np.float32)
            mean_depths.append(float(np.mean(arr)))
            max_depths.append(float(np.max(arr)))
            p95_depths.append(float(np.percentile(arr, 95)))

    res_gdf = roads_gdf.copy()
    res_gdf["mean_depth"] = np.round(mean_depths, 4)
    res_gdf["max_depth"] = np.round(max_depths, 4)
    res_gdf["p95_depth"] = np.round(p95_depths, 4)

    return res_gdf
