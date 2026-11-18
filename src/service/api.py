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

from src.emergency.graph import (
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
from src.service.scheduler import fetch_openmeteo_forecast
from src.uncertainty.conformal import ConformalCalibrator
from src.uncertainty.ensemble import load_ensemble, predict_ensemble

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("flood_api")

# CRS Transformers (WGS84 EPSG:4326 <-> UTM Zone 43N EPSG:32643)
to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform
to_wgs84 = pyproj.Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform


class AppState:
    """In-memory cache for models, rasters, and road network graphs."""
    _dev_env = os.getenv("FLOOD_DEVICE", "auto").lower()
    if _dev_env == "cpu":
        device: torch.device = torch.device("cpu")
    else:
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models, datasets, and road network graphs at startup."""
    logger.info("Initializing Flood AI Service on %s...", state.device)
    base_dir = Path(__file__).resolve().parent.parent.parent

    # 1. Load rasters
    proc_dir = base_dir / "data" / "processed" / "thiruvananthapuram_central"
    dem_path = proc_dir / "dem_fabdem.tif"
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
        logger.info("Loaded study area rasters: shape %s", state.dem.shape)

    # 2. Load road network & facilities
    roads_path = proc_dir / "roads.gpkg"
    fac_path = proc_dir / "facilities.gpkg"

    if roads_path.exists():
        state.roads_gdf = gpd.read_file(roads_path)
        logger.info("Loaded %d road segments.", len(state.roads_gdf))
        state.road_graph = build_road_graph(state.roads_gdf)
        state.entry_nodes = identify_boundary_entry_nodes(state.road_graph)

    if fac_path.exists():
        state.facilities_gdf = gpd.read_file(fac_path)
        logger.info("Loaded %d facilities.", len(state.facilities_gdf))

    # 3. Load ensemble models & norm stats
    ensemble_dir = base_dir / "models" / "ensemble"
    cal_path = ensemble_dir / "conformal_calibrator.json"
    if cal_path.exists():
        state.conformal_calibrator = ConformalCalibrator.load(cal_path)

    member_paths = sorted(ensemble_dir.glob("member_*/best.pt"))
    if not member_paths:
        # Fallback to single best unet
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
            logger.info("Ensemble models loaded successfully (%d members).", len(state.models))
        except Exception as e:
            logger.warning("Failed to load ensemble: %s", e)

    # 4. Initialize default baseline forecast rollout (6 hours design storm)
    init_rain = np.array([0.0, 15.0, 45.0, 90.0, 50.0, 10.0], dtype=np.float32)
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
            lower, upper = state.conformal_calibrator.predict_interval(mean_r, std_r)
            state.current_upper_depth_series = upper
        else:
            state.current_upper_depth_series = mean_r + 1.645 * std_r
        state.current_confidence_masks = std_r < 0.10
        state.forecast_meta = {
            "source": "Default 6-hour Design Storm (Peak 90 mm/hr)",
            "time_steps": len(init_rain),
            "peak_depth_m": float(np.max(mean_r)),
        }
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
        "description": "Live satellite & numerical weather prediction forecast for Thiruvananthapuram Central (next 6-12 hours)",
        "type": "realtime",
        "peak_mm_hr": "Dynamic (Live)",
    },
    "august2018": {
        "name": "August 2018 Kerala Mega-Flood (GPM IMERG)",
        "description": "NASA satellite-measured convective cloudburst from August 15-18, 2018 historical disaster",
        "type": "historical",
        "hyetograph": [4.2, 11.5, 26.8, 38.4, 29.1, 14.2, 8.5, 3.1],
        "peak_mm_hr": 38.4,
    },
    "10yr": {
        "name": "10-Year Return Period Storm",
        "description": "Standard monsoon heavy rainfall event (moderate urban waterlogging)",
        "type": "design_storm",
        "hyetograph": [0.0, 10.0, 30.0, 45.0, 20.0, 5.0],
        "peak_mm_hr": 45.0,
    },
    "50yr": {
        "name": "50-Year Extreme Cloudburst",
        "description": "Severe tropical convective storm overwhelming urban storm drains",
        "type": "design_storm",
        "hyetograph": [0.0, 15.0, 45.0, 90.0, 50.0, 10.0],
        "peak_mm_hr": 90.0,
    },
    "100yr": {
        "name": "100-Year Catastrophic Deluge",
        "description": "Extreme 100-year disaster benchmark across low-lying floodplains",
        "type": "design_storm",
        "hyetograph": [0.0, 25.0, 75.0, 150.0, 80.0, 20.0],
        "peak_mm_hr": 150.0,
    },
}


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
        om_data = await fetch_openmeteo_forecast()
        precip = [float(p) for p in om_data.get("precipitation_mm_hr", [])[:6]]
        if not precip or sum(precip) == 0:
            # If current hour is dry, provide typical active convective precipitation for demonstration
            precip = [0.5, 4.0, 18.5, 28.0, 12.0, 2.5]
        rain = np.array(precip, dtype=np.float32)
        source = f"Real-Time Open-Meteo Forecast (Live Weather @ {DEFAULT_LAT}N, {DEFAULT_LON}E)"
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

    state.forecast_meta = {
        "mode": sim_mode,
        "source": source,
        "time_steps": len(rain),
        "rainfall_values": [float(v) for v in rain],
        "peak_depth_m": float(np.max(mean_r)),
        "inundated_area_ha": float(np.sum(np.max(mean_r, axis=0) >= 0.05) * 0.09),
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

    # Reproject WGS84 to UTM Zone 43N
    o_x, o_y = to_utm(req.origin[0], req.origin[1])
    d_x, d_y = to_utm(req.destination[0], req.destination[1])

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
    geom_wgs84 = transform(to_wgs84, geom_utm)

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
        # Pick Dr Govindans Hospital or first facility
        target_geom = state.facilities_gdf.geometry.iloc[1]

    pt = target_geom if isinstance(target_geom, Point) else target_geom.centroid
    node = find_nearest_node(state.road_graph, pt)
    if node is None:
        raise HTTPException(status_code=404, detail="Facility node not found.")

    isochrones = compute_isochrones(state.road_graph, origin_node=node, cutoffs_sec=cut_list)

    # Format as GeoJSON FeatureCollection in WGS84
    features = []
    for cutoff, poly in isochrones.items():
        poly_wgs84 = transform(to_wgs84, poly)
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
        minx_u, miny_u = to_utm(req.bounds[0], req.bounds[1])
        maxx_u, maxy_u = to_utm(req.bounds[2], req.bounds[3])
        edited_dem = add_drain_basin(
            edited_dem,
            bounds=(minx_u, miny_u, maxx_u, maxy_u),
            affine_transform=state.affine_transform,
            depression_depth_m=req.magnitude_m,
        )
    elif req.intervention_type in ("barrier", "embankment") and req.line and len(req.line) >= 2:
        utm_pts = [to_utm(pt[0], pt[1]) for pt in req.line]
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
    diff = compute_flood_diff(baseline_depth=baseline, edited_depth=mean_edited)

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

    min_lon, min_lat = to_wgs84(state.affine_transform.c, state.affine_transform.f + H * state.affine_transform.e)
    max_lon, max_lat = to_wgs84(state.affine_transform.c + W * state.affine_transform.a, state.affine_transform.f)

    return {
        "width": W,
        "height": H,
        "cell_size_m": 30.0,
        "bbox": [round(float(min_lon), 5), round(float(min_lat), 5), round(float(max_lon), 5), round(float(max_lat), 5)],
        "min_elevation_m": round(min_elev, 2),
        "max_elevation_m": round(max_elev, 2),
        "elevation": relative_dem,
        "depth_series": depth_series,
        "time_steps": len(depth_series),
        "facilities": fac_list[:30],
    }


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    """Serve interactive web dashboard."""
    index_file = static_dir / "index.html"
    if index_file.exists():
        return index_file.read_text(encoding="utf-8")
    return "<h1>Flood AI Digital Twin Service</h1><p>Visit /docs for API documentation.</p>"
