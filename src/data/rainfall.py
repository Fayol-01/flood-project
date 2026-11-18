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
        f.write("# rainfall rate mm/hr vs time seconds\n")
        f.write(f"{n_entries}\tseconds\n")
        for t, r in zip(times_sec, rates_mm_hr):
            f.write(f"{r:.4f}\t{t:.1f}\n")

    logger.info("Saved LISFLOOD uniform rainfall to %s", output_path)
    return output_path


def extract_era5_rainfall(
    nc_path: Path,
    config: StudyAreaConfig,
    start_date: str = "2018-08-15",
    end_date: str = "2018-08-18",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract hourly rainfall rates (mm/hr) from ERA5 NetCDF for the study area.

    ERA5 'tp' is total precipitation in meters. For hourly steps, tp represents
    the accumulated depth over that hour.
    Returns:
        times_sec: 1D array of time stamps (seconds from start_date)
        rates_mm_hr: 1D array of rainfall rates (mm/hr)
    """
    import xarray as xr

    ds = xr.open_dataset(nc_path)
    time_coord = "valid_time" if "valid_time" in ds else "time"
    var_name = "tp" if "tp" in ds else list(ds.data_vars)[0]

    # Subset temporal window
    subset = ds.sel({time_coord: slice(start_date, end_date)})

    # Subset spatial region nearest to study area center
    c_lat = (config.bbox_wgs84.min_lat + config.bbox_wgs84.max_lat) / 2.0
    c_lon = (config.bbox_wgs84.min_lon + config.bbox_wgs84.max_lon) / 2.0

    point_data = subset[var_name].sel(
        latitude=c_lat,
        longitude=c_lon,
        method="nearest",
    )

    # Convert from meters of accumulated water per hour to mm/hr
    # (1 m = 1000 mm; per 1 hour = rate in mm/hr)
    rates_mm_hr = (point_data.values * 1000.0).astype(np.float32)
    rates_mm_hr = np.maximum(0.0, rates_mm_hr)  # clip negative noise

    n_steps = len(rates_mm_hr)
    # 1 hour intervals = 3600 seconds
    times_sec = np.arange(n_steps, dtype=np.float32) * 3600.0

    logger.info(
        "Extracted %d hourly steps from ERA5 between %s and %s (Peak rate: %.2f mm/hr)",
        n_steps,
        start_date,
        end_date,
        float(rates_mm_hr.max()),
    )
    return times_sec, rates_mm_hr


def extract_imerg_rainfall(
    imerg_dir: Path,
    config: StudyAreaConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract half-hourly rainfall rates (mm/hr) from GPM IMERG HDF5 files.

    Returns:
        times_sec: 1D array of time stamps (seconds from first file)
        rates_mm_hr: 1D array of rainfall rates (mm/hr)
    """
    import glob
    import h5py

    files = sorted(glob.glob(str(imerg_dir / "*.HDF5")))
    if not files:
        raise FileNotFoundError(f"No HDF5 files found in {imerg_dir}")

    c_lat = (config.bbox_wgs84.min_lat + config.bbox_wgs84.max_lat) / 2.0
    c_lon = (config.bbox_wgs84.min_lon + config.bbox_wgs84.max_lon) / 2.0

    with h5py.File(files[0], "r") as f:
        lat = f["Grid/lat"][:]
        lon = f["Grid/lon"][:]
        lat_idx = int(np.argmin(np.abs(lat - c_lat)))
        lon_idx = int(np.argmin(np.abs(lon - c_lon)))

    rates = []
    for fp in files:
        with h5py.File(fp, "r") as f:
            if "precipitation" in f["Grid"]:
                r = float(f["Grid/precipitation"][0, lon_idx, lat_idx])
            else:
                r = float(f["Grid/precipitationCal"][0, lon_idx, lat_idx])
            rates.append(max(0.0, r))

    rates_mm_hr = np.array(rates, dtype=np.float32)
    # 30 minute steps = 1800 seconds
    times_sec = np.arange(len(rates_mm_hr), dtype=np.float32) * 1800.0

    logger.info(
        "Extracted %d half-hourly steps from GPM IMERG (Peak rate: %.2f mm/hr, Total depth: %.2f mm)",
        len(rates_mm_hr),
        float(rates_mm_hr.max()),
        float(np.sum(rates_mm_hr * 0.5)),
    )
    return times_sec, rates_mm_hr


