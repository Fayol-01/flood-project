"""Scenario generation and Latin Hypercube Sampling for flood simulations."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.stats import qmc

from src.data.rainfall import (
    create_lisflood_rain_netcdf,
    export_lisflood_uniform_ascii,
    generate_chicago_storm,
)
from src.data.schemas import StudyAreaConfig
from src.simulation.templater import write_par

logger = logging.getLogger(__name__)

DEFAULT_BOUNDS = {
    "duration_hours": (1.0, 4.0),
    "peak_intensity_mm_hr": (25.0, 120.0),
    "total_depth_mm": (30.0, 140.0),
    "r_factor": (0.2, 0.65),
    "manning_scale": (0.85, 1.15),
    "infil_scale": (0.80, 1.20),
}


def sample_scenarios(
    n: int,
    seed: int = 42,
    bounds: Optional[Dict[str, tuple]] = None,
    id_prefix: str = "sim",
) -> pd.DataFrame:
    """Generate space-filling rainfall scenarios using Latin Hypercube Sampling.

    Args:
        n: Number of scenarios to sample.
        seed: Random seed for reproducibility.
        bounds: Dictionary mapping parameter names to (min, max) tuples.
        id_prefix: Prefix for generated scenario IDs.

    Returns:
        DataFrame containing scenario parameters with columns:
        [scenario_id, duration_hours, peak_intensity_mm_hr, total_depth_mm,
         r_factor, manning_scale, infil_scale]
    """
    param_bounds = bounds or DEFAULT_BOUNDS
    param_names = list(param_bounds.keys())
    d = len(param_names)

    sampler = qmc.LatinHypercube(d=d, seed=seed)
    sample_unit = sampler.random(n=n)

    lower_bounds = np.array([param_bounds[p][0] for p in param_names])
    upper_bounds = np.array([param_bounds[p][1] for p in param_names])

    scaled_samples = qmc.scale(sample_unit, lower_bounds, upper_bounds)

    data: Dict[str, Any] = {
        "scenario_id": [f"{id_prefix}_{i+1:04d}" for i in range(n)],
    }
    for idx, name in enumerate(param_names):
        data[name] = scaled_samples[:, idx]

    df = pd.DataFrame(data)
    # Ensure reasonable rounded values
    df["duration_hours"] = df["duration_hours"].round(2)
    df["peak_intensity_mm_hr"] = df["peak_intensity_mm_hr"].round(1)
    df["total_depth_mm"] = df["total_depth_mm"].round(1)
    df["r_factor"] = df["r_factor"].round(3)
    df["manning_scale"] = df["manning_scale"].round(3)
    df["infil_scale"] = df["infil_scale"].round(3)

    return df


def build_scenario_files(
    scenario: Dict[str, Any],
    base_processed_dir: Path,
    scenario_dir: Path,
    dt_rain_minutes: float = 5.0,
    saveint_seconds: float = 300.0,
    massint_seconds: float = 300.0,
    use_dynamic_rain: bool = False,
    study_area_config: Optional[StudyAreaConfig] = None,
) -> Path:
    """Build all input files (.par, .rain/.nc, DEM/Manning/Infil) for a single scenario.

    Args:
        scenario: Dictionary of scenario parameters.
        base_processed_dir: Directory containing processed base rasters (dem.asc, manning.asc, infiltration.asc).
        scenario_dir: Target directory for this scenario.
        dt_rain_minutes: Time resolution for rain profile.
        saveint_seconds: Output raster save interval (seconds).
        massint_seconds: Mass balance log interval (seconds).
        use_dynamic_rain: If True, generate dynamicrainfile NetCDF. Otherwise uniform .rain.
        study_area_config: StudyAreaConfig if use_dynamic_rain is True.

    Returns:
        Path to the generated .par file.
    """
    scenario_dir.mkdir(parents=True, exist_ok=True)
    results_dir = scenario_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    duration_hrs = float(scenario["duration_hours"])
    total_depth_mm = float(scenario["total_depth_mm"])
    r_factor = float(scenario.get("r_factor", 0.35))
    sim_time = duration_hrs * 3600.0

    # 1. Base input grids
    dem_src = base_processed_dir / "dem.asc"
    manning_src = base_processed_dir / "manning.asc"
    infil_src = base_processed_dir / "infiltration.asc"

    if not dem_src.exists():
        raise FileNotFoundError(f"Base DEM file not found at {dem_src}")

    # Scale infiltration and manning if scalers differ from 1.0
    m_scale = float(scenario.get("manning_scale", 1.0))
    i_scale = float(scenario.get("infil_scale", 1.0))

    manning_path = _scale_asc_if_needed(manning_src, scenario_dir / "manning.asc", m_scale)
    infil_path = _scale_asc_if_needed(infil_src, scenario_dir / "infiltration.asc", i_scale)

    # 2. Generate rainfall
    times_sec, rates_mm_hr = generate_chicago_storm(
        duration_hours=duration_hrs,
        dt_minutes=dt_rain_minutes,
        total_depth_mm=total_depth_mm,
        r_factor=r_factor,
    )

    rainfall_path = None
    dynamicrain_path = None

    if use_dynamic_rain and study_area_config is not None:
        dynamicrain_path = scenario_dir / "dynamicrain.nc"
        times_hours = times_sec / 3600.0
        dt_hours = (times_sec[1] - times_sec[0]) / 3600.0 if len(times_sec) > 1 else 0.1
        accum_mm = rates_mm_hr * dt_hours
        create_lisflood_rain_netcdf(
            output_path=dynamicrain_path,
            config=study_area_config,
            times_hours=times_hours,
            accumulated_depth_mm=accum_mm,
        )
    else:
        rainfall_path = scenario_dir / "rainfall.rain"
        export_lisflood_uniform_ascii(
            output_path=rainfall_path,
            times_sec=times_sec,
            rates_mm_hr=rates_mm_hr,
        )

    # 3. Write parameter file
    par_path = scenario_dir / "simulation.par"
    write_par(
        output_path=par_path,
        dem_path=dem_src.resolve(),
        resroot="lisflood",
        dirroot=results_dir.resolve(),
        sim_time=sim_time,
        initial_tstep=1.0,
        massint=massint_seconds,
        saveint=saveint_seconds,
        manning_path=manning_path.resolve() if manning_path else None,
        infil_path=infil_path.resolve() if infil_path else None,
        rainfall_path=rainfall_path.resolve() if rainfall_path else None,
        dynamicrain_path=dynamicrain_path.resolve() if dynamicrain_path else None,
        solver="acceleration",
        depththresh=0.01,
    )

    return par_path


def _scale_asc_if_needed(src: Path, dst: Path, scale: float) -> Optional[Path]:
    """Helper to scale an ESRI ASCII raster's numeric values if scale != 1.0."""
    if not src.exists():
        return None
    if abs(scale - 1.0) < 1e-4:
        return src  # direct reference

    with open(src, "r", encoding="utf-8") as f:
        lines = f.readlines()

    header_lines = []
    data_lines = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) == 2 and parts[0].lower() in [
            "ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"
        ]:
            header_lines.append(line)
        else:
            data_lines.append(line)

    nodata = -9999.0
    for h in header_lines:
        if "nodata_value" in h.lower():
            nodata = float(h.strip().split()[1])

    # Parse and scale data
    scaled_text = []
    for line in data_lines:
        vals = [float(v) for v in line.strip().split()]
        scaled_vals = [v * scale if abs(v - nodata) > 1e-2 else v for v in vals]
        scaled_text.append(" ".join(f"{v:.4f}" for v in scaled_vals) + "\n")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.writelines(header_lines)
        f.writelines(scaled_text)

    return dst
