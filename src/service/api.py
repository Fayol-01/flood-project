"""FastAPI service for Urban Flood Simulation, Road Risk, Emergency Access, and Planning."""

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
import geopandas as gpd

load_dotenv()

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel
import pyproj
import rasterio
from shapely.geometry import LineString, Point, Polygon, mapping
from shapely.ops import transform
import torch

from src.emergency.graph import (/

    apply_flood_to_graph,
    build_road_graph,
    find_nearest_node,
    find_safe_route,
)
from src.emergency.isochrone import compute_isochrones
from src.emergency.isolation import detect_facility_isolation, identify_boundary_entry_nodes
from src.planning.diff import compute_flood_diff
from src.planning.edits import add_drain_basin, add_flood_barrier, raise_road_embankment
from src.planning.sandbox import run_whatif_rollout
from src.road_risk.pipeline import evaluate_road_risk
from src.service.scheduler import DEFAULT_LAT, DEFAULT_LON, fetch_openmeteo_forecast
from src.uncertainty.conformal import ConformalCalibrator
from src.uncertainty.ensemble import load_ensemble, predict_ensemble

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("flood_api")

# Simulation temporal resolution (matches surrogate dt = 300s)
SIMULATION_STEP_MINUTES = 5

# CRS Transformers (default WGS84 EPSG:4326 <-> UTM Zone 43N EPSG:32643)
to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform
to_wgs84 = pyproj.Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform

CITY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "thiruvananthapuram_central": {
        "city_id": "thiruvananthapuram_central",
        "name": "Thiruvananthapuram Central (30m FABDEM)",
        "crs": "EPSG:32643",
        "cell_size_m": 30.0,
        "center_lat": 8.5050,
        "center_lon": 76.9500,
        "dem_file": "dem_fabdem.tif",
        "model_dir": "models/ensemble",
    },
    "nyc_lower_manhattan": {
        "city_id": "nyc_lower_manhattan",
        "name": "New York — Lower Manhattan (2m LiDAR)",
        "crs": "EPSG:32618",
        "cell_size_m": 2.0,
        "center_lat": 40.7065,
        "center_lon": -74.0105,
        "dem_file": "dem_lidar.tif",
        "model_dir": "models/ensemble_nyc",
    },
}


class AppState:
    """In-memory cache for models, rasters, and road network graphs."""
    _dev_env = os.getenv("FLOOD_DEVICE", "auto").lower()
    if _dev_env == "cpu":
        device: torch.device = torch.device("cpu")
    else:
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    city_id: str = "thiruvananthapuram_central"
    city_name: str = "Thiruvananthapuram Central (30m FABDEM)"
    cell_size_m: float = 30.0
    center_lat: float = 8.5050
    center_lon: float = 76.9500
    to_utm: Any = to_utm
    to_wgs84: Any = to_wgs84

    models: List[Any] = []
    norm_stats: Dict[str, dict] = {}
    conformal_calibrator: Optional[ConformalCalibrator] = None

    dem: np.ndarray = None
    manning: np.ndarray = None
    infiltration: np.ndarray = None
    affine_transform: Any = None
    crs: str = "EPSG:32643"

    roads_gdf: gpd.GeoDataFrame = None
    facilities_gdf: gpd.GeoDataFrame = None
    road_graph: Any = None
    entry_nodes: List[Any] = []

    # Current forecast / simulation depth cache
    current_depth_series: np.ndarray = None       # (T, H, W)
    current_upper_depth_series: np.ndarray = None # (T, H, W)
    current_confidence_masks: np.ndarray = None   # (T, H, W)
    forecast_meta: Dict[str, Any] = {}


state = AppState()


def load_city_into_state(city_id: str) -> Dict[str, Any]:
    """Load rasters, road network, facilities, and ensemble models for the given city."""
    if city_id not in CITY_REGISTRY:
        raise KeyError(f"Unknown city_id: {city_id}")

    cfg = CITY_REGISTRY[city_id]
    base_dir = Path(__file__).resolve().parent.parent.parent
    proc_dir = base_dir / "data" / "processed" / city_id
    if not proc_dir.exists():
        raise FileNotFoundError(f"Processed data directory not found: {proc_dir}")

    state.city_id = city_id
    state.city_name = cfg["name"]
    state.crs = cfg["crs"]
    state.cell_size_m = float(cfg["cell_size_m"])
    state.center_lat = float(cfg["center_lat"])
    state.center_lon = float(cfg["center_lon"])
    state.to_utm = pyproj.Transformer.from_crs("EPSG:4326", state.crs, always_xy=True).transform
    state.to_wgs84 = pyproj.Transformer.from_crs(state.crs, "EPSG:4326", always_xy=True).transform

    # 1. Load rasters
    dem_path = proc_dir / cfg["dem_file"]
    man_path = proc_dir / "manning_n.tif"
    inf_path = proc_dir / "infiltration.tif"

    if dem_path.exists():
        with rasterio.open(dem_path) as src:
            state.dem = src.read(1).astype(np.float32)
            state.affine_transform = src.transform
        with rasterio.open(man_path) as src:
            state.manning = src.read(1).astype(np.float32)
        with rasterio.open(inf_path) as src:
            state.infiltration = src.read(1).astype(np.float32)
        logger.info("Loaded [%s] rasters: shape %s @ %.1fm", city_id, state.dem.shape, state.cell_size_m)

    # 2. Load road network & facilities
    roads_path = proc_dir / "roads.gpkg"
    fac_path = proc_dir / "facilities.gpkg"

    if roads_path.exists():
        state.roads_gdf = gpd.read_file(roads_path)
        logger.info("Loaded %d road segments for %s.", len(state.roads_gdf), city_id)
        state.road_graph = build_road_graph(state.roads_gdf)
        state.entry_nodes = identify_boundary_entry_nodes(state.road_graph)

    if fac_path.exists():
        state.facilities_gdf = gpd.read_file(fac_path)
        logger.info("Loaded %d facilities for %s.", len(state.facilities_gdf), city_id)

    # 3. Load city-specific ensemble (fallback to default models/ensemble)
    ensemble_dir = base_dir / cfg["model_dir"]
    if not list(ensemble_dir.glob("member_*/best.pt")):
        ensemble_dir = base_dir / "models" / "ensemble"

    cal_path = ensemble_dir / "conformal_calibrator.json"
    state.conformal_calibrator = ConformalCalibrator.load(cal_path) if cal_path.exists() else None

    member_paths = sorted(ensemble_dir.glob("member_*/best.pt"))
    if not member_paths:
        single_best = base_dir / "models" / "surrogate" / "unet" / "best.pt"
        if single_best.exists():
            member_paths = [single_best]

    if member_paths:
        try:
            state.models = load_ensemble(member_paths, device=state.device)
            stats_p = member_paths[0].parent / "norm_stats.json"
            if not stats_p.exists():
                stats_p = base_dir / "models" / "surrogate" / "unet" / "norm_stats.json"
            if stats_p.exists():
                with open(stats_p, "r") as f:
                    state.norm_stats = json.load(f)
            logger.info("Loaded %d ensemble members from %s.", len(state.models), ensemble_dir)
        except Exception as e:
            logger.warning("Failed to load ensemble: %s", e)

    # 4. Initialize baseline 1-hour design storm rollout (5-min steps)
    init_rain = np.array([0.0, 5.0, 15.0, 30.0, 55.0, 90.0, 75.0, 50.0, 30.0, 18.0, 10.0, 4.0], dtype=np.float32)
    if state.dem is not None and state.models and state.norm_stats:
        mean_r, std_r = run_whatif_rollout(
            edited_dem=state.dem,
            manning=state.manning,
            infiltration=state.infiltration,
            rainfall_series=init_rain,
            models=state.models,
            norm_stats=state.norm_stats,
            device=state.device,
        )
        state.current_depth_series = mean_r
        if state.conformal_calibrator:
            _, upper = state.conformal_calibrator.predict_interval(mean_r, std_r)
            state.current_upper_depth_series = upper
        else:
            state.current_upper_depth_series = mean_r + 1.645 * std_r
        state.current_confidence_masks = std_r < 0.10
        cell_area_ha = (state.cell_size_m ** 2) / 10000.0
        state.forecast_meta = {
            "city_id": city_id,
            "mode": "Scenario Simulation",
            "source": f"Default 1-hour Design Storm ({cfg['name']}, 5-min steps)",
            "time_steps": len(init_rain),
            "step_minutes": SIMULATION_STEP_MINUTES,
            "rainfall_values": [float(v) for v in init_rain],
            "peak_depth_m": float(np.max(mean_r)),
            "inundated_area_ha": float(np.sum(np.max(mean_r, axis=0) >= 0.05) * cell_area_ha),
        }

    H, W = state.dem.shape
    min_lon, min_lat = state.to_wgs84(state.affine_transform.c, state.affine_transform.f + H * state.affine_transform.e)
    max_lon, max_lat = state.to_wgs84(state.affine_transform.c + W * state.affine_transform.a, state.affine_transform.f)
    return {
        "city_id": city_id,
        "name": cfg["name"],
        "crs": state.crs,
        "cell_size_m": state.cell_size_m,
        "center_lat": state.center_lat,
        "center_lon": state.center_lon,
        "bbox": [round(float(min_lon), 5), round(float(min_lat), 5), round(float(max_lon), 5), round(float(max_lat), 5)],
        "width": W,
        "height": H,
        "forecast_meta": state.forecast_meta,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, datasets, and road network graphs at startup."""
    logger.info("Initializing Flood AI Service on %s...", state.device)
    load_city_into_state("thiruvananthapuram_central")
    logger.info("Default baseline forecast rollout initialized.")
    yield
    logger.info("Shutting down Flood AI Service.")


app = FastAPI(
    title="Urban Flood AI Digital Twin Service",
    description="High-resolution Physics-AI Urban Flood Risk and Emergency Logistics API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Static files mount
static_dir = Path(__file__).resolve().parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/health")
def health_check():
    """Service health & operational capability inspection."""
    return {
        "status": "online",
        "study_area": "thiruvananthapuram_central",
        "device": str(state.device),
        "ensemble_members": len(state.models),
        "road_segments": len(state.roads_gdf) if state.roads_gdf is not None else 0,
        "facilities": len(state.facilities_gdf) if state.facilities_gdf is not None else 0,
        "grid_shape": list(state.dem.shape) if state.dem is not None else [],
        "active_forecast_steps": len(state.current_depth_series) if state.current_depth_series is not None else 0,
    }


class ForecastRequest(BaseModel):
    mode: str = "simulation"             # 'realtime' or 'simulation'
    scenario_preset: Optional[str] = None # 'august2018', '10yr', '50yr', '100yr', 'live'
    rainfall_mm_hr: Optional[List[float]] = None
    use_live_openmeteo: bool = False


SCENARIO_PRESETS = {
    "live": {
        "name": "Real-Time Open-Meteo Nowcast",
        "description": "Live satellite & numerical weather prediction forecast (5-min interpolated steps)",
        "type": "realtime",
        "peak_mm_hr": "Dynamic (Live)",
    },
    "august2018": {
        "name": "August 2018 Kerala Mega-Flood (GPM IMERG)",
        "description": "NASA satellite-measured convective cloudburst from August 15-18, 2018 historical disaster (5-min steps)",
        "type": "historical",
        "city": "thiruvananthapuram_central",
        "hyetograph": [2.0, 4.2, 8.5, 11.5, 19.0, 26.8, 38.4, 33.5, 29.1, 21.0, 14.2, 8.5],
        "peak_mm_hr": 38.4,
    },
    "ida2021": {
        "name": "Hurricane Ida (Sep 2021 NYC Record Cloudburst)",
        "description": "NOAA Central Park record 80 mm/hr (3.15 in/hr) urban flash flood event (5-min steps)",
        "type": "historical",
        "city": "nyc_lower_manhattan",
        "hyetograph": [5.0, 12.0, 22.0, 38.0, 58.0, 80.0, 68.0, 52.0, 42.0, 28.0, 16.0, 8.0],
        "peak_mm_hr": 80.0,
    },
    "sandy2012": {
        "name": "Hurricane Sandy (Oct 2012 NYC Extreme Deluge)",
        "description": "Severe coastal storm forcing across Lower Manhattan waterfront (5-min steps)",
        "type": "historical",
        "city": "nyc_lower_manhattan",
        "hyetograph": [10.0, 20.0, 35.0, 52.0, 72.0, 95.0, 115.0, 90.0, 65.0, 45.0, 28.0, 15.0],
        "peak_mm_hr": 115.0,
    },
    "10yr": {
        "name": "10-Year Return Period Storm",
        "description": "Standard monsoon heavy rainfall event (moderate urban waterlogging, 5-min steps)",
        "type": "design_storm",
        "hyetograph": [0.0, 4.0, 10.0, 18.0, 30.0, 45.0, 36.0, 26.0, 20.0, 12.0, 7.0, 3.0],
        "peak_mm_hr": 45.0,
    },
    "50yr": {
        "name": "50-Year Extreme Cloudburst",
        "description": "Severe tropical convective storm overwhelming urban storm drains (5-min steps)",
        "type": "design_storm",
        "hyetograph": [0.0, 5.0, 15.0, 30.0, 55.0, 90.0, 75.0, 50.0, 30.0, 18.0, 10.0, 4.0],
        "peak_mm_hr": 90.0,
    },
    "100yr": {
        "name": "100-Year Catastrophic Deluge",
        "description": "Extreme 100-year disaster benchmark across low-lying floodplains (5-min steps)",
        "type": "design_storm",
        "hyetograph": [0.0, 10.0, 25.0, 50.0, 95.0, 150.0, 125.0, 85.0, 55.0, 32.0, 18.0, 8.0],
        "peak_mm_hr": 150.0,
    },
}


class CitySelectRequest(BaseModel):
    city_id: str


@app.get("/api/cities")
def list_cities():
    """List available study areas/cities with their active state."""
    base_dir = Path(__file__).resolve().parent.parent.parent
    available = []
    for cid, cfg in CITY_REGISTRY.items():
        if (base_dir / "data" / "processed" / cid).exists():
            available.append({
                "city_id": cid,
                "name": cfg["name"],
                "cell_size_m": cfg["cell_size_m"],
                "center_lat": cfg["center_lat"],
                "center_lon": cfg["center_lon"],
            })
    return {"active_city_id": state.city_id, "cities": available}


@app.post("/api/city/select")
def select_city(req: CitySelectRequest):
    """Switch active study area/city and initialize baseline forecast."""
    if req.city_id not in CITY_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown city_id: {req.city_id}")
    try:
        return load_city_into_state(req.city_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/scenarios")
def list_simulation_scenarios():
    """List available simulation presets and real-time forecast capabilities."""
    return SCENARIO_PRESETS


@app.post("/api/forecast")
async def trigger_forecast(req: ForecastRequest):
    """Run neural surrogate ensemble rollout for custom, preset scenario, or live Open-Meteo rainfall."""
    if state.dem is None or not state.models:
        raise HTTPException(status_code=503, detail="Simulation models or raster data not loaded.")

    preset = (req.scenario_preset or "").lower()

    if req.mode == "realtime" or req.use_live_openmeteo or preset == "live":
        om_data = await fetch_openmeteo_forecast(lat=state.center_lat, lon=state.center_lon)
        hourly_precip = [float(p) for p in om_data.get("precipitation_mm_hr", [])[:2]]
        if not hourly_precip:
        res_min = int(om_data.get("resolution_minutes", 60))
        raw_precip = [float(p) for p in om_data.get("precipitation_mm_hr", [])]
        if res_min == 15 and len(raw_precip) >= 2:
            # 4 x 15-min steps = 1 hour -> interpolate to 12 x 5-min steps
            window = raw_precip[:4]
            rain = np.interp(
                np.linspace(0.0, len(window) - 1, 12),
                np.arange(len(window), dtype=np.float32),
                np.array(window, dtype=np.float32),
            ).astype(np.float32)
        elif len(raw_precip) >= 2:
            window = raw_precip[:2]
            rain = np.interp(np.linspace(0.0, 1.0, 12), [0.0, 1.0], window).astype(np.float32)
        elif len(raw_precip) == 1:
            rain = np.full(12, raw_precip[0], dtype=np.float32)
        else:
            rain = np.zeros(12, dtype=np.float32)
        elif len(hourly_precip) == 1:
            rain = np.full(12, hourly_precip[0], dtype=np.float32)
        else:
            # Interpolate hourly Open-Meteo rates to 12 five-minute steps (1 hour)
            rain = np.interp(np.linspace(0.0, 1.0, 12), [0.0, 1.0], hourly_precip[:2]).astype(np.float32)
        mean_rain = float(np.mean(rain))
        if not om_data.get("live", True):
            source = f"Real-Time Open-Meteo Unreachable (Dry Fallback @ {state.center_lat:.2f}N, {state.center_lon:.2f}E)"
        elif float(np.sum(rain)) == 0.0:
            source = f"Real-Time Open-Meteo (Dry / 0.0 mm/hr @ {state.center_lat:.2f}N, {state.center_lon:.2f}E)"
        else:
            source = f"Real-Time Open-Meteo Live ({mean_rain:.1f} mm/hr avg, 5-min steps @ {state.center_lat:.2f}N, {state.center_lon:.2f}E)"
        sim_mode = "Real-Time Forecast"
    elif preset in SCENARIO_PRESETS and "hyetograph" in SCENARIO_PRESETS[preset]:
        rain = np.array(SCENARIO_PRESETS[preset]["hyetograph"], dtype=np.float32)
        source = SCENARIO_PRESETS[preset]["name"]
        sim_mode = "Scenario Simulation"
    elif req.rainfall_mm_hr and len(req.rainfall_mm_hr) > 0:
        rain = np.array(req.rainfall_mm_hr, dtype=np.float32)
        source = "Custom User Storm Hyetograph"
        sim_mode = "Custom Simulation"
    else:
        # Default 50yr cloudburst
        rain = np.array(SCENARIO_PRESETS["50yr"]["hyetograph"], dtype=np.float32)
        source = SCENARIO_PRESETS["50yr"]["name"]
        sim_mode = "Scenario Simulation"

    if float(np.sum(rain)) <= 0.0:
        mean_r = np.zeros((len(rain), *state.dem.shape), dtype=np.float32)
        std_r = np.zeros_like(mean_r)
    else:
        mean_r, std_r = run_whatif_rollout(
            edited_dem=state.dem,
            manning=state.manning,
            infiltration=state.infiltration,
            rainfall_series=rain,
            models=state.models,
            norm_stats=state.norm_stats,
            device=state.device,
        )

    state.current_depth_series = mean_r
    if state.conformal_calibrator:
        _, upper = state.conformal_calibrator.predict_interval(mean_r, std_r)
        state.current_upper_depth_series = upper
    else:
        state.current_upper_depth_series = mean_r + 1.645 * std_r
    state.current_confidence_masks = std_r < 0.10

    cell_area_ha = (state.cell_size_m ** 2) / 10000.0
    state.forecast_meta = {
        "city_id": state.city_id,
        "mode": sim_mode,
        "source": source,
        "time_steps": len(rain),
        "step_minutes": SIMULATION_STEP_MINUTES,
        "rainfall_values": [float(v) for v in rain],
        "peak_depth_m": float(np.max(mean_r)),
        "inundated_area_ha": float(np.sum(np.max(mean_r, axis=0) >= 0.05) * cell_area_ha),
    }

    return state.forecast_meta


@app.get("/api/risk/{time_step}")
def get_road_risk(time_step: int = 0, vehicle_class: str = "emergency"):
    """Get road network GeoJSON enriched with depth, danger scores, and vehicle passability."""
    if state.roads_gdf is None or state.current_depth_series is None:
        raise HTTPException(status_code=503, detail="Roads or flood predictions unavailable.")

    if time_step < 0 or time_step >= len(state.current_depth_series):
        time_step = min(max(0, time_step), len(state.current_depth_series) - 1)

    depth_grid = state.current_depth_series[time_step]
    upper_depth_grid = state.current_upper_depth_series[time_step] if state.current_upper_depth_series is not None else None
    conf_mask = state.current_confidence_masks[time_step] if state.current_confidence_masks is not None else None

    enriched = evaluate_road_risk(
        roads_gdf=state.roads_gdf,
        depth_grid=depth_grid,
        affine_transform=state.affine_transform,
        upper_depth_grid=upper_depth_grid,
        confidence_mask=conf_mask,
    )

    # Convert to WGS84 GeoJSON for interactive browser mapping
    enriched_wgs84 = enriched.to_crs(epsg=4326)

    # Filter to lightweight columns
    cols = [
        "name", "highway", "length", "mean_depth", "max_depth", "danger_score",
        f"passable_{vehicle_class.lower()}", f"speed_factor_{vehicle_class.lower()}",
        "geometry",
    ]
    avail_cols = [c for c in cols if c in enriched_wgs84.columns]
    geojson_str = enriched_wgs84[avail_cols].to_json()
    return JSONResponse(content=json.loads(geojson_str))


class RouteRequest(BaseModel):
    origin: List[float]       # [lon, lat] WGS84
    destination: List[float]  # [lon, lat] WGS84
    vehicle_class: str = "emergency"
    time_step: int = 0


@app.post("/api/route")
def compute_route(req: RouteRequest):
    """Compute safe shortest path avoiding flood hazards for requested vehicle type."""
    if state.road_graph is None or state.current_depth_series is None:
        raise HTTPException(status_code=503, detail="Road network or forecast not available.")

    # Reproject WGS84 to active city UTM
    o_x, o_y = state.to_utm(req.origin[0], req.origin[1])
    d_x, d_y = state.to_utm(req.destination[0], req.destination[1])

    t_idx = min(max(0, req.time_step), len(state.current_depth_series) - 1)
    depth_grid = state.current_depth_series[t_idx]
    upper_depth_grid = state.current_upper_depth_series[t_idx] if state.current_upper_depth_series is not None else None

    # Evaluate roads at this step
    enriched = evaluate_road_risk(
        roads_gdf=state.roads_gdf,
        depth_grid=depth_grid,
        affine_transform=state.affine_transform,
        upper_depth_grid=upper_depth_grid,
    )

    # Flood-penalize graph
    G_flood = apply_flood_to_graph(state.road_graph, enriched, vehicle_class=req.vehicle_class)

    # Find nearest nodes
    u_orig = find_nearest_node(G_flood, Point(o_x, o_y))
    v_dest = find_nearest_node(G_flood, Point(d_x, d_y))

    if u_orig is None or v_dest is None:
        raise HTTPException(status_code=404, detail="Could not snap origin/destination to road network.")

    route_res = find_safe_route(G_flood, u_orig, v_dest, weight="travel_time")
    if route_res is None or route_res["geometry"] is None:
        raise HTTPException(status_code=404, detail="No passable route found: corridor blocked by floodwaters.")

    # Reproject route geometry back to WGS84 for mapping
    geom_utm = route_res["geometry"]
    geom_wgs84 = transform(state.to_wgs84, geom_utm)

    return {
        "success": True,
        "travel_time_sec": round(route_res["travel_time_sec"], 1),
        "travel_time_min": round(route_res["travel_time_sec"] / 60.0, 1),
        "distance_m": round(route_res["total_length_m"], 1),
        "vehicle_class": req.vehicle_class,
        "geometry": mapping(geom_wgs84),
    }


@app.get("/api/isolation/{time_step}")
def get_facility_isolation(time_step: int = 0, vehicle_class: str = "emergency"):
    """Get critical emergency facilities (hospitals, fire, police) with isolation status."""
    if state.facilities_gdf is None or state.road_graph is None or state.current_depth_series is None:
        raise HTTPException(status_code=503, detail="Facilities or flood predictions unavailable.")

    t_idx = min(max(0, time_step), len(state.current_depth_series) - 1)
    depth_grid = state.current_depth_series[t_idx]
    upper_depth_grid = state.current_upper_depth_series[t_idx] if state.current_upper_depth_series is not None else None

    enriched_roads = evaluate_road_risk(
        roads_gdf=state.roads_gdf,
        depth_grid=depth_grid,
        affine_transform=state.affine_transform,
        upper_depth_grid=upper_depth_grid,
    )

    G_flood = apply_flood_to_graph(state.road_graph, enriched_roads, vehicle_class=vehicle_class)
    isolated_fac = detect_facility_isolation(G_flood, state.facilities_gdf, entry_nodes=state.entry_nodes)

    fac_wgs84 = isolated_fac.to_crs(epsg=4326)
    # Replace inf with -1.0 for valid JSON serialization
    fac_wgs84["access_time_sec"] = fac_wgs84["access_time_sec"].replace([float("inf"), np.inf], -1.0)
    cols = ["name", "amenity", "is_isolated", "access_time_sec", "geometry"]
    avail = [c for c in cols if c in fac_wgs84.columns]
    return JSONResponse(content=json.loads(fac_wgs84[avail].to_json()))


@app.get("/api/isochrone")
def get_facility_isochrone(facility_name: Optional[str] = None, cutoffs: str = "300,600,900", time_step: int = 0):
    """Compute reachability isochrone polygons around a hospital or center."""
    if state.facilities_gdf is None or state.road_graph is None:
        raise HTTPException(status_code=503, detail="Data layers unavailable.")

    cut_list = [int(c.strip()) for c in cutoffs.split(",") if c.strip().isdigit()]
    if not cut_list:
        cut_list = [300, 600, 900]

    # Target facility or default to first hospital
    target_geom = None
    if facility_name:
        sub = state.facilities_gdf[state.facilities_gdf["name"].str.contains(facility_name, case=False, na=False)]
        if not sub.empty:
            target_geom = sub.geometry.iloc[0]

    if target_geom is None:
        idx = 1 if len(state.facilities_gdf) > 1 else 0
        target_geom = state.facilities_gdf.geometry.iloc[idx]

    pt = target_geom if isinstance(target_geom, Point) else target_geom.centroid
    node = find_nearest_node(state.road_graph, pt)
    if node is None:
        raise HTTPException(status_code=404, detail="Facility node not found.")

    isochrones = compute_isochrones(state.road_graph, origin_node=node, cutoffs_sec=cut_list)

    # Format as GeoJSON FeatureCollection in WGS84
    features = []
    for cutoff, poly in isochrones.items():
        poly_wgs84 = transform(state.to_wgs84, poly)
        features.append({
            "type": "Feature",
            "properties": {"cutoff_sec": cutoff, "cutoff_min": cutoff // 60},
            "geometry": mapping(poly_wgs84),
        })

    return {"type": "FeatureCollection", "features": features}


class PlanningEditRequest(BaseModel):
    intervention_type: str              # 'drain', 'barrier', 'embankment'
    bounds: Optional[List[float]] = None  # [minx, miny, maxx, maxy] in WGS84 for drain
    line: Optional[List[List[float]]] = None # [[lon, lat], ...] for barrier/embankment
    magnitude_m: float = 1.50
    rainfall_mm_hr: Optional[List[float]] = None


@app.post("/api/planning/edit")
def apply_planning_intervention(req: PlanningEditRequest):
    """Execute what-if terrain edit rollout and compute spatial diff impact."""
    if state.dem is None or not state.models:
        raise HTTPException(status_code=503, detail="Baseline simulation environment not ready.")

    edited_dem = state.dem.copy()

    if req.intervention_type == "drain" and req.bounds and len(req.bounds) == 4:
        # Convert WGS84 bounds to UTM
        minx_u, miny_u = state.to_utm(req.bounds[0], req.bounds[1])
        maxx_u, maxy_u = state.to_utm(req.bounds[2], req.bounds[3])
        edited_dem = add_drain_basin(
            edited_dem,
            bounds=(minx_u, miny_u, maxx_u, maxy_u),
            affine_transform=state.affine_transform,
            depression_depth_m=req.magnitude_m,
        )
    elif req.intervention_type in ("barrier", "embankment") and req.line and len(req.line) >= 2:
        utm_pts = [state.to_utm(pt[0], pt[1]) for pt in req.line]
        line_geom = LineString(utm_pts)
        if req.intervention_type == "barrier":
            edited_dem = add_flood_barrier(
                edited_dem,
                line_geom,
                affine_transform=state.affine_transform,
                barrier_height_m=req.magnitude_m,
            )
        else:
            edited_dem = raise_road_embankment(
                edited_dem,
                line_geom,
                affine_transform=state.affine_transform,
                raise_height_m=req.magnitude_m,
            )
    else:
        raise HTTPException(status_code=400, detail="Invalid intervention geometry or type.")

    rain = np.array(req.rainfall_mm_hr if req.rainfall_mm_hr else [0.0, 20.0, 60.0, 30.0], dtype=np.float32)

    mean_edited, _ = run_whatif_rollout(
        edited_dem=edited_dem,
        manning=state.manning,
        infiltration=state.infiltration,
        rainfall_series=rain,
        models=state.models,
        norm_stats=state.norm_stats,
        device=state.device,
    )

    baseline = state.current_depth_series[:len(rain)] if state.current_depth_series is not None else np.zeros_like(mean_edited)
    diff = compute_flood_diff(baseline_depth=baseline, edited_depth=mean_edited, cell_size_m=state.cell_size_m)

    # Clean out ndarray for JSON response
    del diff["delta_depth"]
    diff["intervention_type"] = req.intervention_type
    diff["magnitude_m"] = req.magnitude_m
    return diff


@app.get("/api/terrain/3d")
def get_3d_terrain_simulation():
    """Return elevation geometry and multi-temporal water depth arrays for 3D WebGL rendering."""
    if state.dem is None:
        raise HTTPException(status_code=503, detail="DEM not loaded.")

    H, W = state.dem.shape
    min_elev = float(np.min(state.dem))
    max_elev = float(np.max(state.dem))

    # Relative elevation so base is grounded at 0
    relative_dem = np.round(state.dem - min_elev, 2).tolist()

    # Dynamic water depths for all forecast steps
    depth_series = []
    if state.current_depth_series is not None:
        for t in range(len(state.current_depth_series)):
            d_grid = np.round(state.current_depth_series[t], 3).tolist()
            depth_series.append(d_grid)
    else:
        depth_series.append(np.zeros((H, W), dtype=np.float32).tolist())

    # Map critical facilities to local 3D coordinates
    fac_list = []
    if state.facilities_gdf is not None:
        inv_tf = ~state.affine_transform
        for _, row in state.facilities_gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            pt = geom if isinstance(geom, Point) else geom.centroid
            col, r = inv_tf @ (pt.x, pt.y)
            c_int, r_int = int(round(col)), int(round(r))
            if 0 <= r_int < H and 0 <= c_int < W:
                fac_list.append({
                    "name": str(row.get("name", "Emergency Facility")),
                    "amenity": str(row.get("amenity", "facility")),
                    "col": c_int,
                    "row": r_int,
                    "elev": round(float(state.dem[r_int, c_int] - min_elev), 2),
                })

    min_lon, min_lat = state.to_wgs84(state.affine_transform.c, state.affine_transform.f + H * state.affine_transform.e)
    max_lon, max_lat = state.to_wgs84(state.affine_transform.c + W * state.affine_transform.a, state.affine_transform.f)

    return {
        "city_id": state.city_id,
        "name": state.city_name,
        "width": W,
        "height": H,
        "cell_size_m": state.cell_size_m,
        "center_lat": state.center_lat,
        "center_lon": state.center_lon,
        "bbox": [round(float(min_lon), 5), round(float(min_lat), 5), round(float(max_lon), 5), round(float(max_lat), 5)],
        "min_elevation_m": round(min_elev, 2),
        "max_elevation_m": round(max_elev, 2),
        "elevation": relative_dem,
        "depth_series": depth_series,
        "time_steps": len(depth_series),
        "step_minutes": state.forecast_meta.get("step_minutes", SIMULATION_STEP_MINUTES),
        "facilities": fac_list[:30],
    }


@app.get("/api/config")
def get_client_config():
    """Return non-secret or client-scoped runtime configuration from .env."""
    return {
        "cesium_token": os.getenv("CESIUM_ION_TOKEN", ""),
    }


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """Serve interactive web dashboard."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>Flood AI Digital Twin Service</h1><p>Visit /docs for API documentation.</p>"
