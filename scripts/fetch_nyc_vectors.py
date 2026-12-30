#!/usr/bin/env python3
"""Fetch Lower Manhattan road network (Census TIGERweb) and facilities (NYC OpenData)."""

import json
import logging
from pathlib import Path
import urllib.parse
import urllib.request

import geopandas as gpd
import pyproj
from shapely.geometry import box
from shapely.ops import unary_union

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fetch_nyc_vectors")

CENTER_LON = -74.0105
CENTER_LAT = 40.7065
TARGET_CRS = "EPSG:32618"
CELL_SIZE_M = 2.0
GRID_SIZE = 512


def fetch_geojson(url: str) -> gpd.GeoDataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "FloodSimulationResearch/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    features = data.get("features", [])
    if not features:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")


def main():
    out_dir = Path("data/processed/nyc_lower_manhattan")
    out_dir.mkdir(parents=True, exist_ok=True)

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", TARGET_CRS, always_xy=True)
    to_wgs = pyproj.Transformer.from_crs(TARGET_CRS, "EPSG:4326", always_xy=True)

    cx, cy = to_utm.transform(CENTER_LON, CENTER_LAT)
    half_span = (GRID_SIZE * CELL_SIZE_M) / 2.0
    xmin = round(cx - half_span)
    ymin = round(cy - half_span)
    xmax = xmin + GRID_SIZE * CELL_SIZE_M
    ymax = ymin + GRID_SIZE * CELL_SIZE_M

    min_lon, min_lat = to_wgs.transform(xmin, ymin)
    max_lon, max_lat = to_wgs.transform(xmax, ymax)

    # 1. Fetch roads from US Census TIGERweb (Layers: 2=Primary, 6=Secondary, 8=Local)
    road_gdfs = []
    for layer_id, hw_type in [(2, "primary"), (6, "secondary"), (8, "residential")]:
        params = urllib.parse.urlencode({
            "geometry": f"{min_lon - 0.002},{min_lat - 0.002},{max_lon + 0.002},{max_lat + 0.002}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "outSR": "4326",
            "outFields": "NAME,MTFCC",
            "f": "geojson",
        })
        url = f"https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer/{layer_id}/query?{params}"
        try:
            gdf = fetch_geojson(url)
            if len(gdf) > 0:
                gdf["highway"] = hw_type
                road_gdfs.append(gdf)
                logger.info("TIGERweb layer %d (%s): %d features", layer_id, hw_type, len(gdf))
        except Exception as e:
            logger.warning("TIGERweb layer %d failed: %s", layer_id, e)

    if not road_gdfs:
        raise RuntimeError("No roads downloaded from TIGERweb")

    roads = gpd.GeoDataFrame(gpd.pd.concat(road_gdfs, ignore_index=True), crs="EPSG:4326")
    roads_utm = roads.to_crs(TARGET_CRS)
    clip_box = box(xmin - 50, ymin - 50, xmax + 50, ymax + 50)
    roads_utm = gpd.clip(roads_utm, clip_box)
    roads_utm = roads_utm.explode(index_parts=False).reset_index(drop=True)
    # Split lines at intersections so the road graph is connected at every cross street
    noded = unary_union(roads_utm.geometry.tolist())
    noded_gdf = gpd.GeoDataFrame(geometry=[noded], crs=TARGET_CRS).explode(index_parts=False).reset_index(drop=True)
    joined = gpd.sjoin(noded_gdf, roads_utm[["NAME", "highway", "geometry"]], how="left", predicate="intersects")
    joined = joined[~joined.index.duplicated(keep="first")].copy()
    joined["name"] = joined.get("NAME", "Manhattan Street").fillna("Manhattan Street").astype(str)
    joined["highway"] = joined["highway"].fillna("residential").astype(str)
    joined["length"] = joined.geometry.length
    roads_utm = joined[joined["length"] > 1.0][["name", "highway", "length", "geometry"]].copy()
    roads_utm.to_file(out_dir / "roads.gpkg", driver="GPKG")
    logger.info("Saved %d intersection-split road segments to %s/roads.gpkg", len(roads_utm), out_dir)

    # 2. Fetch Critical Facilities from NYC OpenData (ji82-xba5)
    where_clause = f"within_box(the_geom, {max_lat + 0.003:.6f}, {min_lon - 0.003:.6f}, {min_lat - 0.003:.6f}, {max_lon + 0.003:.6f})"
    fac_params = urllib.parse.urlencode({"$where": where_clause, "$limit": "200"})
    fac_url = f"https://data.cityofnewyork.us/resource/ji82-xba5.geojson?{fac_params}"
    try:
        fac_gdf = fetch_geojson(fac_url)
    except Exception as e:
        logger.warning("NYC OpenData facilities failed: %s", e)
        fac_gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    if len(fac_gdf) > 0:
        fac_utm = fac_gdf.to_crs(TARGET_CRS).copy()
        fac_utm["name"] = fac_utm.get("facname", "NYC Facility").fillna("NYC Facility").astype(str)
        fac_utm["amenity"] = fac_utm.get("facsubgrp", fac_utm.get("facgroup", "facility")).fillna("facility").astype(str)
        # Prioritize emergency, health, schools, transport
        fac_utm = fac_utm[["name", "amenity", "geometry"]].copy()
        fac_utm.to_file(out_dir / "facilities.gpkg", driver="GPKG")
        logger.info("Saved %d facilities to %s/facilities.gpkg", len(fac_utm), out_dir)
    else:
        gpd.GeoDataFrame(columns=["name", "amenity", "geometry"], crs=TARGET_CRS).to_file(out_dir / "facilities.gpkg", driver="GPKG")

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
    logger.info("Saved city_meta.json")


if __name__ == "__main__":
    main()
