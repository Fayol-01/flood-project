#!/usr/bin/env python3
"""Download and process USGS 3DEP LiDAR DEM + OSM roads/facilities for Lower Manhattan, NYC."""

import json
import logging
from pathlib import Path
import sys
import urllib.parse
import urllib.request

import geopandas as gpd
import numpy as np
import osmnx as ox
import pyproj
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.preprocess import write_esri_ascii

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_nyc_data")

# Lower Manhattan Financial District / Battery Park / WTC / Seaport
CENTER_LON = -74.0105
CENTER_LAT = 40.7065
TARGET_CRS = "EPSG:32618"  # WGS 84 / UTM Zone 18N
CELL_SIZE_M = 2.0          # 2m high-res grid sampled from USGS 3DEP 1m LiDAR
GRID_SIZE = 512            # 512 x 512 = 1024m x 1024m (divisible by 16 for U-Net)


def main():
    out_dir = Path("data/processed/nyc_lower_manhattan")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute exact metric bounding box in EPSG:32618
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    to_wgs = pyproj.Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)

    cx, cy = to_utm.transform(CENTER_LON, CENTER_LAT)
    half_span = (GRID_SIZE * CELL_SIZE_M) / 2.0  # 512m
    xmin = round(cx - half_span)
    ymin = round(cy - half_span)
    xmax = xmin + GRID_SIZE * CELL_SIZE_M
    ymax = ymin + GRID_SIZE * CELL_SIZE_M

    min_lon, min_lat = to_wgs.transform(xmin, ymin)
    max_lon, max_lat = to_wgs.transform(xmax, ymax)
    logger.info("NYC Lower Manhattan UTM18N bbox: [%.1f, %.1f, %.1f, %.1f]", xmin, ymin, xmax, ymax)
    logger.info("NYC Lower Manhattan WGS84 bbox: [%.5f, %.5f, %.5f, %.5f]", min_lon, min_lat, max_lon, max_lat)

    # 1. Fetch USGS 3DEP Elevation GeoTIFF (sampled from 1m LiDAR)
    dem_tif = out_dir / "dem_lidar.tif"
    params = urllib.parse.urlencode({
        "bbox": f"{xmin},{ymin},{xmax},{ymax}",
        "bboxSR": "32618",
        "imageSR": "32618",
        "size": f"{GRID_SIZE},{GRID_SIZE}",
        "format": "tiff",
        "pixelType": "F32",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    })
    url = f"https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?{params}"
    logger.info("Downloading USGS 3DEP LiDAR DEM (%dx%d @ %.1fm)...", GRID_SIZE, GRID_SIZE, CELL_SIZE_M)
    req = urllib.request.Request(url, headers={"User-Agent": "FloodSimulationResearch/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_bytes = resp.read()
    raw_tif = out_dir / "dem_raw_3dep.tif"
    raw_tif.write_bytes(raw_bytes)

    with rasterio.open(raw_tif) as src:
        dem = src.read(1).astype(np.float32)

    # Clamp ocean/river bathymetry to 0.0m sea level, NaN -> 0.0
    dem = np.where(np.isfinite(dem) & (dem > 0.0), dem, 0.0).astype(np.float32)
    logger.info("DEM loaded: shape=%s, min=%.2fm, max=%.2fm", dem.shape, float(np.min(dem)), float(np.max(dem)))

    transform = from_origin(xmin, ymax, CELL_SIZE_M, CELL_SIZE_M)
    profile = {
        "driver": "GTiff",
        "height": GRID_SIZE,
        "width": GRID_SIZE,
        "count": 1,
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": -9999.0,
    }

    with rasterio.open(dem_tif, "w", **profile) as dst:
        dst.write(dem, 1)

    # Urban impervious Manning's n (0.025 for paved streets/plazas, 0.045 for parks) and low urban infiltration (5 mm/hr)
    manning = np.full((GRID_SIZE, GRID_SIZE), 0.025, dtype=np.float32)
    infil = np.full((GRID_SIZE, GRID_SIZE), 5.0, dtype=np.float32)

    with rasterio.open(out_dir / "manning_n.tif", "w", **profile) as dst:
        dst.write(manning, 1)
    with rasterio.open(out_dir / "infiltration.tif", "w", **profile) as dst:
        dst.write(infil, 1)

    # Export ESRI ASCII grids for LISFLOOD-FP
    write_esri_ascii(out_dir / "dem.asc", dem, xmin, ymin, CELL_SIZE_M)
    write_esri_ascii(out_dir / "manning.asc", manning, xmin, ymin, CELL_SIZE_M)
    write_esri_ascii(out_dir / "infiltration.asc", infil, xmin, ymin, CELL_SIZE_M)
    raw_tif.unlink(missing_ok=True)
    logger.info("Saved GeoTIFF and ESRI ASCII rasters to %s", out_dir)

    # 2. Download OSM Road Network & Facilities (with Overpass mirror fallback)
    logger.info("Downloading OSM road network for Lower Manhattan...")
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 60
    overpass_mirrors = [
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass-api.de/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    G = None
    for mirror in overpass_mirrors:
        try:
            ox.settings.overpass_url = mirror
            logger.info("Trying Overpass mirror: %s", mirror)
            G = ox.graph_from_bbox(
                bbox=(min_lon - 0.001, min_lat - 0.001, max_lon + 0.001, max_lat + 0.001),
                network_type="drive",
                simplify=True,
            )
            break
        except Exception as exc:
            logger.warning("Overpass mirror %s failed: %s", mirror, exc)
    if G is None:
        raise RuntimeError("All Overpass mirrors failed while downloading Lower Manhattan roads.")
    _, edges = ox.graph_to_gdfs(G)
    edges_utm = edges.to_crs(TARGET_CRS)
    keep_cols = [c for c in ["name", "highway", "length", "maxspeed", "geometry"] if c in edges_utm.columns]
    edges_utm = edges_utm[keep_cols].copy()
    if "name" in edges_utm.columns:
        edges_utm["name"] = edges_utm["name"].astype(str)
    if "highway" in edges_utm.columns:
        edges_utm["highway"] = edges_utm["highway"].astype(str)
    edges_utm.to_file(out_dir / "roads.gpkg", driver="GPKG")
    logger.info("Saved %d road segments to roads.gpkg", len(edges_utm))

    logger.info("Downloading OSM critical facilities for Lower Manhattan...")
    tags = {"amenity": ["hospital", "clinic", "fire_station", "police", "school", "shelter", "pharmacy"]}
    pois = gpd.GeoDataFrame()
    for mirror in overpass_mirrors:
        try:
            ox.settings.overpass_url = mirror
            pois = ox.features_from_bbox(
                bbox=(min_lon - 0.002, min_lat - 0.002, max_lon + 0.002, max_lat + 0.002),
                tags=tags,
            )
            break
        except Exception as exc:
            logger.warning("Overpass mirror %s failed for facilities: %s", mirror, exc)
    if len(pois) > 0:
        pois_utm = pois.to_crs(TARGET_CRS).copy()
        pois_utm["geometry"] = pois_utm.geometry.centroid
        for col in ["name", "amenity"]:
            if col not in pois_utm.columns:
                pois_utm[col] = "Emergency Facility"
            else:
                pois_utm[col] = pois_utm[col].fillna("Emergency Facility").astype(str)
        pois_utm[["name", "amenity", "geometry"]].to_file(out_dir / "facilities.gpkg", driver="GPKG")
        logger.info("Saved %d critical facilities to facilities.gpkg", len(pois_utm))
    else:
        empty_gdf = gpd.GeoDataFrame(columns=["name", "amenity", "geometry"], crs=TARGET_CRS)
        empty_gdf.to_file(out_dir / "facilities.gpkg", driver="GPKG")

    # 3. Save city metadata
    meta = {
        "city_id": "nyc_lower_manhattan",
        "name": "New York — Lower Manhattan (2m LiDAR)",
        "crs": TARGET_CRS,
        "cell_size_m": CELL_SIZE_M,
        "width": GRID_SIZE,
        "height": GRID_SIZE,
        "center_lat": CENTER_LAT,
        "center_lon": CENTER_LON,
        "bbox_wgs84": [round(min_lon, 5), round(min_lat, 5), round(max_lon, 5), round(max_lat, 5)],
        "dem_file": "dem_lidar.tif",
    }
    (out_dir / "city_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Done! Lower Manhattan dataset ready at %s", out_dir)


if __name__ == "__main__":
    main()
