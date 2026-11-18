"""Road risk batch pipeline: processes flood depth grids and enriches road vector network."""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import geopandas as gpd
import numpy as np
from rasterio.transform import Affine

from src.road_risk.danger import compute_danger_score
from src.road_risk.passability import check_vehicle_passability, load_vehicle_thresholds
from src.road_risk.sampler import sample_road_depths

logger = logging.getLogger(__name__)


def evaluate_road_risk(
    roads_gdf: gpd.GeoDataFrame,
    depth_grid: np.ndarray,
    affine_transform: Affine,
    upper_depth_grid: Optional[np.ndarray] = None,
    confidence_mask: Optional[np.ndarray] = None,
    vehicle_thresholds_path: Optional[Union[str, Path]] = None,
    sample_spacing_m: float = 15.0,
) -> gpd.GeoDataFrame:
    """Enrich road segments with sampled depths, danger scores, and vehicle passability flags.
    
    Parameters
    ----------
    roads_gdf : GeoDataFrame
        Road network layer in local projected CRS (e.g. EPSG:32643).
    depth_grid : ndarray
        (H, W) mean water depth raster in meters.
    affine_transform : Affine
        Affine mapping raster pixel coords to projected coordinates.
    upper_depth_grid : ndarray, optional
        (H, W) upper conformal interval water depth raster.
    confidence_mask : ndarray, optional
        (H, W) boolean mask (True = high confidence, False = wide interval).
    vehicle_thresholds_path : path, optional
        Path to vehicle_thresholds.yaml config.
        
    Returns
    -------
    GeoDataFrame with added columns:
      - mean_depth, max_depth, p95_depth
      - danger_score [0..1]
      - passable_sedan, passable_suv, passable_truck, passable_emergency, passable_autorickshaw
      - speed_factor_emergency, speed_factor_sedan
    """
    v_thresh = load_vehicle_thresholds(vehicle_thresholds_path)

    # 1. Sample nominal depths
    res_gdf = sample_road_depths(
        roads_gdf,
        depth_grid=depth_grid,
        affine_transform=affine_transform,
        sample_spacing_m=sample_spacing_m,
    )

    # 2. Sample upper depth if provided (for conservative safety clearance)
    if upper_depth_grid is not None:
        upper_sampled = sample_road_depths(
            roads_gdf,
            depth_grid=upper_depth_grid,
            affine_transform=affine_transform,
            sample_spacing_m=sample_spacing_m,
        )
        res_gdf["upper_max_depth"] = upper_sampled["max_depth"]
        res_gdf["upper_p95_depth"] = upper_sampled["p95_depth"]
    else:
        res_gdf["upper_max_depth"] = res_gdf["max_depth"]
        res_gdf["upper_p95_depth"] = res_gdf["p95_depth"]

    # 3. Sample confidence mask if provided
    if confidence_mask is not None:
        # Sample confidence boolean (1.0 = true, 0.0 = false)
        conf_sampled = sample_road_depths(
            roads_gdf,
            depth_grid=confidence_mask.astype(np.float32),
            affine_transform=affine_transform,
            sample_spacing_m=sample_spacing_m,
        )
        # Segment is considered confident if average confidence along line >= 0.8
        is_confident = conf_sampled["mean_depth"].values >= 0.8
    else:
        is_confident = np.ones(len(res_gdf), dtype=bool)

    res_gdf["is_confident"] = is_confident

    # 4. Compute danger scores
    res_gdf["danger_score"] = np.round(
        compute_danger_score(
            max_depth=res_gdf["max_depth"].values,
            mean_depth=res_gdf["mean_depth"].values,
            is_confident=is_confident,
        ),
        4,
    )

    # 5. Vehicle passability and speed reduction factors
    for v_class in ["sedan", "suv", "truck", "emergency", "autorickshaw"]:
        pass_res = check_vehicle_passability(
            depth=res_gdf["p95_depth"].values,
            vehicle_class=v_class,
            thresholds=v_thresh,
            use_conservative=False,
            upper_depth=res_gdf["upper_p95_depth"].values,
        )
        res_gdf[f"passable_{v_class}"] = pass_res["passable"]
        res_gdf[f"speed_factor_{v_class}"] = np.round(pass_res["speed_factor"], 3)

    return res_gdf
