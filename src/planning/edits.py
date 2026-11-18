"""Terrain and hydraulic intervention edit operators for the planning sandbox."""

import logging
from typing import Tuple, Union
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry import LineString, Polygon, box

logger = logging.getLogger(__name__)


def add_drain_basin(
    dem: np.ndarray,
    bounds: Tuple[float, float, float, float],  # (minx, miny, maxx, maxy) in projected coords
    affine_transform: Affine,
    depression_depth_m: float = 2.0,
) -> np.ndarray:
    """Excavate a retention pond / drainage basin into the DEM.
    
    Lowers ground elevation by `depression_depth_m` within the specified bounding box.
    """
    edited_dem = dem.copy()
    minx, miny, maxx, maxy = bounds
    poly = box(minx, miny, maxx, maxy)

    mask = rasterize(
        [(poly, 1)],
        out_shape=dem.shape,
        transform=affine_transform,
        fill=0,
        dtype=np.uint8,
    )

    edited_dem[mask == 1] -= depression_depth_m
    logger.info("Excavated drainage basin (%d cells affected, -%.2f m).", np.sum(mask), depression_depth_m)
    return edited_dem


def raise_road_embankment(
    dem: np.ndarray,
    road_geom: Union[LineString, Polygon],
    affine_transform: Affine,
    raise_height_m: float = 0.50,
    buffer_width_m: float = 10.0,
) -> np.ndarray:
    """Elevate a road corridor to prevent overtopping during floods."""
    edited_dem = dem.copy()
    corridor = road_geom.buffer(buffer_width_m / 2.0)

    mask = rasterize(
        [(corridor, 1)],
        out_shape=dem.shape,
        transform=affine_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )

    edited_dem[mask == 1] += raise_height_m
    logger.info("Raised road embankment (%d cells affected, +%.2f m).", np.sum(mask), raise_height_m)
    return edited_dem


def add_flood_barrier(
    dem: np.ndarray,
    barrier_line: LineString,
    affine_transform: Affine,
    barrier_height_m: float = 1.50,
    thickness_m: float = 6.0,
) -> np.ndarray:
    """Install a flood defense levee / barrier wall along a river or perimeter."""
    edited_dem = dem.copy()
    wall = barrier_line.buffer(thickness_m / 2.0)

    mask = rasterize(
        [(wall, 1)],
        out_shape=dem.shape,
        transform=affine_transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )

    edited_dem[mask == 1] += barrier_height_m
    logger.info("Installed flood barrier wall (%d cells affected, +%.2f m).", np.sum(mask), barrier_height_m)
    return edited_dem
