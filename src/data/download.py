import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import geopandas as gpd
import httpx
import osmnx as ox
import rasterio
from rasterio.windows import from_bounds
from shapely.geometry import Point

from src.data.schemas import StudyAreaConfig

logger = logging.getLogger(__name__)

# Public open AWS Cloud-Optimized GeoTIFF endpoints (free, no credentials required)
COPERNICUS_DEM_COG_URL_DEFAULT = (
    "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/"
    "Copernicus_DSM_COG_10_N08_00_E076_00_DEM/Copernicus_DSM_COG_10_N08_00_E076_00_DEM.tif"
)
WORLDCOVER_COG_URL_DEFAULT = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_N06E075_Map.tif"
)


def download_dem(
    config: StudyAreaConfig,
    output_path: Path,
    cog_url: str = COPERNICUS_DEM_COG_URL_DEFAULT,
    buffer_deg: float = 0.02,
) -> Path:
    """Stream DEM window from Cloud-Optimized GeoTIFF and save locally as GeoTIFF.

    If local FABDEM is found in data/raw/fabdem, it can be passed or prioritized.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Streaming DEM window from %s for area %s", cog_url, config.name)

    min_lon = config.bbox_wgs84.min_lon - buffer_deg
    min_lat = config.bbox_wgs84.min_lat - buffer_deg
    max_lon = config.bbox_wgs84.max_lon + buffer_deg
    max_lat = config.bbox_wgs84.max_lat + buffer_deg

    with rasterio.open(cog_url) as src:
        window = from_bounds(min_lon, min_lat, max_lon, max_lat, transform=src.transform)
        data = src.read(1, window=window)
        win_transform = src.window_transform(window)

        profile = src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "height": data.shape[0],
                "width": data.shape[1],
                "transform": win_transform,
                "compress": "lzw",
            }
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data, 1)

    logger.info("Saved raw clipped DEM to %s (shape %s)", output_path, data.shape)
    return output_path


def download_worldcover(
    config: StudyAreaConfig,
    output_path: Path,
    cog_url: str = WORLDCOVER_COG_URL_DEFAULT,
    buffer_deg: float = 0.02,
) -> Path:
    """Stream land cover window from ESA WorldCover 10m COG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Streaming ESA WorldCover window from %s", cog_url)

    min_lon = config.bbox_wgs84.min_lon - buffer_deg
    min_lat = config.bbox_wgs84.min_lat - buffer_deg
    max_lon = config.bbox_wgs84.max_lon + buffer_deg
    max_lat = config.bbox_wgs84.max_lat + buffer_deg

    with rasterio.open(cog_url) as src:
        window = from_bounds(min_lon, min_lat, max_lon, max_lat, transform=src.transform)
        data = src.read(1, window=window)
        win_transform = src.window_transform(window)

        profile = src.profile.copy()
        profile.update(
            {
                "driver": "GTiff",
                "height": data.shape[0],
                "width": data.shape[1],
                "transform": win_transform,
                "compress": "lzw",
            }
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data, 1)

    logger.info("Saved raw clipped WorldCover to %s (shape %s)", output_path, data.shape)
    return output_path


OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
]


def download_roads(
    config: StudyAreaConfig,
    output_path: Path,
    network_type: str = "drive",
) -> Path:
    """Download road network from OpenStreetMap via OSMnx and save as GeoPackage in target CRS."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ox.settings.user_agent = "FloodSimulationResearch/1.0"
    ox.settings.requests_timeout = 60

    bbox = config.bbox_wgs84.osmnx_bbox  # (left, bottom, right, top)
    logger.info("Fetching street network (%s) for bbox %s", network_type, bbox)

    graph = None
    last_err = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            ox.settings.overpass_endpoint = f"{endpoint}/interpreter"
            logger.info("Querying Overpass endpoint: %s", ox.settings.overpass_endpoint)
            graph = ox.graph_from_bbox(bbox=bbox, network_type=network_type, simplify=True)
            if graph is not None:
                break
        except Exception as e:
            last_err = e
            logger.warning("Overpass endpoint %s failed: %s. Trying next...", endpoint, e)

    if graph is None:
        raise RuntimeError(f"All Overpass endpoints failed to fetch road network: {last_err}")

    nodes, edges = ox.graph_to_gdfs(graph)

    # Reproject to target metric CRS (EPSG:32643)
    edges_proj = edges.to_crs(config.crs)

    # Standardize edge attributes
    if "length" not in edges_proj.columns:
        edges_proj["length"] = edges_proj.geometry.length

    # Save to GeoPackage
    edges_proj.to_file(output_path, layer="roads", driver="GPKG")
    logger.info("Saved %d road segments to %s in %s", len(edges_proj), output_path, config.crs)
    return output_path


def download_facilities(
    config: StudyAreaConfig,
    output_path: Path,
    tags: Optional[Dict[str, Any]] = None,
) -> Path:
    """Download healthcare and emergency facilities from OSM and save as GeoPackage in target CRS."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ox.settings.user_agent = "FloodSimulationResearch/1.0"
    ox.settings.requests_timeout = 60

    if tags is None:
        tags = {"amenity": ["hospital", "clinic", "fire_station", "police"]}

    bbox = config.bbox_wgs84.osmnx_bbox
    logger.info("Fetching emergency facilities with tags %s", tags)

    gdf = None
    last_err = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            ox.settings.overpass_endpoint = f"{endpoint}/interpreter"
            logger.info("Querying Overpass endpoint for facilities: %s", ox.settings.overpass_endpoint)
            gdf = ox.features_from_bbox(bbox=bbox, tags=tags)
            if gdf is not None:
                break
        except Exception as e:
            last_err = e
            logger.warning("Overpass endpoint %s failed: %s. Trying next...", endpoint, e)

    if gdf is None:
        raise RuntimeError(f"All Overpass endpoints failed to fetch facilities: {last_err}")

    if gdf.empty:
        logger.warning("No facilities returned for bbox %s", bbox)
        empty_gdf = gpd.GeoDataFrame(
            columns=["name", "amenity", "geometry"],
            geometry="geometry",
            crs=config.crs,
        )
        empty_gdf.to_file(output_path, layer="facilities", driver="GPKG")
        return output_path

    # Standardize geometries: if polygon/multipolygon, take centroid for point-based facility routing
    points = []
    for geom in gdf.geometry:
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            points.append(geom.centroid)
        else:
            points.append(geom)

    gdf_pts = gdf.copy()
    gdf_pts["geometry"] = points
    gdf_pts = gdf_pts.to_crs(config.crs)

    # Keep key attributes
    keep_cols = ["name", "amenity", "geometry"]
    for col in ["emergency", "healthcare", "operator"]:
        if col in gdf_pts.columns:
            keep_cols.append(col)

    avail_cols = [c for c in keep_cols if c in gdf_pts.columns]
    gdf_pts = gdf_pts[avail_cols]

    gdf_pts.to_file(output_path, layer="facilities", driver="GPKG")
    logger.info("Saved %d facilities to %s in %s", len(gdf_pts), output_path, config.crs)
    return output_path


def fetch_open_meteo_forecast(
    lat: float = 8.505,
    lon: float = 76.950,
    hours: int = 24,
) -> Dict[str, Any]:
    """Fetch live / upcoming precipitation forecast from Open-Meteo REST API (free, open)."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&hourly=precipitation,rain&timezone=Asia%2FKolkata"
    )
    logger.info("Calling Open-Meteo API: %s", url)
    response = httpx.get(url, timeout=15.0)
    response.raise_for_status()
    data = response.json()

    hourly = data.get("hourly", {})
    timestamps = hourly.get("time", [])[:hours]
    precipitation = hourly.get("precipitation", [])[:hours]
    rain = hourly.get("rain", [])[:hours]

    return {
        "latitude": lat,
        "longitude": lon,
        "timestamps": timestamps,
        "precipitation_mm": precipitation,
        "rain_mm": rain,
    }
