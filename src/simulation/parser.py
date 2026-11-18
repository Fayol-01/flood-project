"""Parser for LISFLOOD-FP simulation outputs and dataset tensor assembly."""

import glob
import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


def read_asc_raster(asc_path: Path) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fast parser for standard ESRI ASCII grid file (.asc, .wd, .dem).

    Returns:
        data: 2D float32 numpy array (nrows, ncols)
        meta: Header metadata dict
    """
    asc_path = Path(asc_path)
    meta: Dict[str, float] = {}

    with open(asc_path, "r", encoding="utf-8") as f:
        # Read header (6 lines)
        for _ in range(6):
            line = f.readline().strip()
            parts = line.split()
            if len(parts) >= 2:
                key = parts[0].lower()
                val = float(parts[1])
                meta[key] = val

        nrows = int(meta.get("nrows", 0))
        ncols = int(meta.get("ncols", 0))
        nodata = meta.get("nodata_value", -9999.0)

        # Read remaining data lines
        data = np.loadtxt(f, dtype=np.float32)

    if data.shape != (nrows, ncols):
        # Flattened or reshaped
        data = data.reshape((nrows, ncols))

    return data, meta


def parse_scenario_output(
    results_dir: Path,
    resroot: str = "lisflood",
    fill_nodata: float = 0.0,
) -> Tuple[np.ndarray, List[int]]:
    """Parse all sequential .wd output files from a scenario results directory.

    Args:
        results_dir: Directory containing simulation results.
        resroot: Prefix used in simulation.par.
        fill_nodata: Value to replace nodata values with.

    Returns:
        depth_tensor: 3D float32 array of shape (T, H, W)
        timesteps: List of integer timestep indices
    """
    results_dir = Path(results_dir)
    pattern = str(results_dir / f"{resroot}-*.wd")
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No .wd files matching pattern '{pattern}' found.")

    def _extract_step(fp: str) -> int:
        match = re.search(rf"{resroot}-(\d+)\.wd$", fp)
        return int(match.group(1)) if match else -1

    files = sorted(files, key=_extract_step)

    depth_slices = []
    timesteps = []

    for fp in files:
        step_idx = _extract_step(fp)
        data, meta = read_asc_raster(Path(fp))
        nodata = meta.get("nodata_value", -9999.0)

        # Replace nodata and clip negative numerical noise
        mask_nodata = np.isclose(data, nodata, atol=1e-1)
        data[mask_nodata] = fill_nodata
        data = np.maximum(0.0, data)

        depth_slices.append(data)
        timesteps.append(step_idx)

    depth_tensor = np.stack(depth_slices, axis=0).astype(np.float32)
    return depth_tensor, timesteps


def assemble_scenario_dataset(
    scenario_dir: Path,
    base_processed_dir: Path,
    output_dir: Path,
    resroot: str = "lisflood",
) -> Tuple[Path, Path]:
    """Assemble input features and ground-truth targets for a scenario into compressed .npz.

    Args:
        scenario_dir: Path to scenario root (e.g. data/scenarios/sim_0001).
        base_processed_dir: Directory containing base dem.asc, manning.asc, infiltration.asc.
        output_dir: Directory where training npz files are saved.
        resroot: LISFLOOD results prefix.

    Returns:
        inputs_path: Path to saved inputs_{scenario_id}.npz
        targets_path: Path to saved targets_{scenario_id}.npz
    """
    scenario_dir = Path(scenario_dir)
    scenario_id = scenario_dir.name
    results_dir = scenario_dir / "results"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse target depth tensor (T, H, W)
    depth_tensor, timesteps = parse_scenario_output(results_dir, resroot=resroot)
    n_steps, nrows, ncols = depth_tensor.shape

    # 2. Read static features (H, W)
    dem_file = base_processed_dir / "dem.asc"
    dem, _ = read_asc_raster(dem_file)

    # Manning: check if scenario has custom manning or use base
    manning_file = scenario_dir / "manning.asc"
    if not manning_file.exists():
        manning_file = base_processed_dir / "manning.asc"
    manning, _ = read_asc_raster(manning_file)

    # Infiltration: check if scenario has custom infil or use base
    infil_file = scenario_dir / "infiltration.asc"
    if not infil_file.exists():
        infil_file = base_processed_dir / "infiltration.asc"
    infil, _ = read_asc_raster(infil_file)

    # 3. Read rainfall profile
    rain_file = scenario_dir / "rainfall.rain"
    if rain_file.exists():
        with open(rain_file, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip() and not l.startswith("#")]
        # Line 0 is 'count seconds'
        rain_rates = []
        rain_times = []
        for line in lines[1:]:
            parts = line.split()
            if len(parts) >= 2:
                rain_rates.append(float(parts[0]))
                rain_times.append(float(parts[1]))
        rain_rates = np.array(rain_rates, dtype=np.float32)
        rain_times = np.array(rain_times, dtype=np.float32)
    else:
        # Default zero rain
        rain_times = np.array([0.0, 3600.0], dtype=np.float32)
        rain_rates = np.array([0.0, 0.0], dtype=np.float32)

    # Interpolate rain rate (mm/hr) onto each simulation saved time step
    # LISFLOOD saveint typically 300s (5 min)
    # Target steps are: step * saveint
    step_times = np.array(timesteps, dtype=np.float32) * 300.0
    interp_rain = np.interp(step_times, rain_times, rain_rates, left=0.0, right=0.0).astype(np.float32)

    # Expand rain to (T, H, W)
    rain_grid = np.broadcast_to(interp_rain[:, None, None], (n_steps, nrows, ncols)).astype(np.float32)

    inputs_path = output_dir / f"inputs_{scenario_id}.npz"
    targets_path = output_dir / f"targets_{scenario_id}.npz"

    np.savez_compressed(
        inputs_path,
        dem=dem,
        manning=manning,
        infiltration=infil,
        rainfall=rain_grid,
        timesteps=np.array(timesteps, dtype=np.int32),
        step_times_sec=step_times,
    )

    np.savez_compressed(
        targets_path,
        water_depth=depth_tensor,
        timesteps=np.array(timesteps, dtype=np.int32),
    )

    logger.info("Saved scenario %s dataset tensors: %s and %s", scenario_id, inputs_path.name, targets_path.name)
    return inputs_path, targets_path
