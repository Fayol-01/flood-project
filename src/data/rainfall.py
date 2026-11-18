import logging
from pathlib import Path
from typing import List, Optional, Tuple
import netCDF4 as nc
import numpy as np

from src.data.schemas import StudyAreaConfig

logger = logging.getLogger(__name__)


def generate_chicago_storm(
    duration_hours: float,
    dt_minutes: float,
    total_depth_mm: float,
    r_factor: float = 0.35,  # peak position (0.0=start, 0.5=center, 1.0=end)
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a realistic Chicago Design Hyetograph for pluvial storm modeling.

    Returns:
        times_seconds: 1D array of time stamps (seconds)
        rates_mm_hr: 1D array of instantaneous rainfall intensities (mm/hr)
    """
    total_minutes = duration_hours * 60.0
    n_steps = int(np.ceil(total_minutes / dt_minutes))
    t_min = np.linspace(0, total_minutes, n_steps)

    # Time of peak
    tp = r_factor * total_minutes

    # Synthetic triangular/exponential IDF shape
    # Intensities decay away from peak tp
    decay_before = 2.0 / (tp + 1e-3)
    decay_after = 2.0 / (total_minutes - tp + 1e-3)

    intensity_raw = np.where(
        t_min <= tp,
        np.exp(decay_before * (t_min - tp)),
        np.exp(-decay_after * (t_min - tp)),
    )

    # Scale so integral matches total_depth_mm
    dt_hours = dt_minutes / 60.0
    current_depth = np.sum(intensity_raw) * dt_hours
    scaling = total_depth_mm / (current_depth + 1e-9)
    intensity_mm_hr = intensity_raw * scaling

    times_sec = t_min * 60.0
    return times_sec, intensity_mm_hr


def generate_uniform_storm(
    duration_hours: float,
    dt_minutes: float,
    intensity_mm_hr: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate uniform intensity storm."""
    total_minutes = duration_hours * 60.0
    n_steps = int(np.ceil(total_minutes / dt_minutes))
    times_sec = np.linspace(0, total_minutes, n_steps) * 60.0
    rates_mm_hr = np.full(n_steps, intensity_mm_hr, dtype=np.float32)
    return times_sec, rates_mm_hr


def create_lisflood_rain_netcdf(
    output_path: Path,
    config: StudyAreaConfig,
    times_hours: np.ndarray,
    accumulated_depth_mm: np.ndarray,
) -> Path:
    """Create a NetCDF file matching LISFLOOD-FP 8.x dynamicrainfile specification.

    LISFLOOD-FP dynamic rain NetCDF Requirements (verified from rain.tpp & test case T030):
    - Dimensions: time, y, x
    - Variable time: float32, units="hour", axis='T'
    - Variable x: float64, units="m", ascending (west to east)
    - Variable y: float64, units="m", DESCENDING (north to south)
    - Variable rainfall_depth: float32, shape=(time, y, x), units="mm"
      Represents accumulated rainfall depth per timestep in mm!
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute cell centers
    # x is ascending: xmin + cell_size/2, ..., xmax - cell_size/2
    x_coords = np.linspace(
        config.bbox_utm.xmin + config.cell_size / 2.0,
        config.bbox_utm.xmax - config.cell_size / 2.0,
        config.ncols,
    )
    # y is DESCENDING for LISFLOOD: ymax - cell_size/2, ..., ymin + cell_size/2
    y_coords = np.linspace(
        config.bbox_utm.ymax - config.cell_size / 2.0,
        config.bbox_utm.ymin + config.cell_size / 2.0,
        config.nrows,
    )

    with nc.Dataset(output_path, "w", format="NETCDF4") as ds:
        # Create dimensions
        ds.createDimension("time", len(times_hours))
        ds.createDimension("y", config.nrows)
        ds.createDimension("x", config.ncols)

        # Coordinate variables
        var_time = ds.createVariable("time", "f4", ("time",))
        var_time.units = "hour"
        var_time.axis = "T"
        var_time[:] = times_hours.astype(np.float32)

        var_x = ds.createVariable("x", "f8", ("x",))
        var_x.units = "m"
        var_x.axis = "X"
        var_x[:] = x_coords

        var_y = ds.createVariable("y", "f8", ("y",))
        var_y.units = "m"
        var_y.axis = "Y"
        var_y[:] = y_coords

        # Rainfall depth variable (time, y, x)
        var_rain = ds.createVariable(
            "rainfall_depth",
            "f4",
            ("time", "y", "x"),
            zlib=True,
            complevel=4,
        )
        var_rain.units = "mm"
        var_rain.long_name = "Accumulated rainfall depth per timestep"

        # If accumulated_depth_mm is 1D (spatially uniform), broadcast to (T, H, W)
        if accumulated_depth_mm.ndim == 1:
            var_rain[:] = np.broadcast_to(
                accumulated_depth_mm[:, None, None],
                (len(times_hours), config.nrows, config.ncols),
            ).astype(np.float32)
        else:
            var_rain[:] = accumulated_depth_mm.astype(np.float32)

    logger.info("Saved LISFLOOD dynamic rain NetCDF to %s", output_path)
    return output_path


def export_lisflood_uniform_ascii(
    output_path: Path,
    times_sec: np.ndarray,
    rates_mm_hr: np.ndarray,
) -> Path:
    """Export time-series to LISFLOOD-FP uniform rainfall format (.asc/.rain).

    Format:
    N seconds
    rate_1 time_1
    rate_2 time_2
    ...
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_entries = len(times_sec)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"{n_entries}\tseconds\n")
        for t, r in zip(times_sec, rates_mm_hr):
            f.write(f"{r:.4f}\t{t:.1f}\n")

    logger.info("Saved LISFLOOD uniform rainfall to %s", output_path)
    return output_path
