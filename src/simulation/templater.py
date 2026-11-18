"""LISFLOOD-FP configuration file (.par) templater.

Generates validated parameter files for LISFLOOD-FP simulations.
"""

from pathlib import Path
from typing import Any, Dict, Optional


def generate_par(
    dem_path: Path,
    resroot: str,
    dirroot: Path,
    sim_time: float,
    initial_tstep: float = 1.0,
    massint: float = 300.0,
    saveint: float = 300.0,
    manning_path: Optional[Path] = None,
    infil_path: Optional[Path] = None,
    rainfall_path: Optional[Path] = None,
    dynamicrain_path: Optional[Path] = None,
    solver: str = "acceleration",
    depththresh: float = 0.01,
    fpfric: Optional[float] = None,
    infiltration: Optional[float] = None,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate the contents of a LISFLOOD-FP .par configuration file.

    Args:
        dem_path: Path to elevation grid (ESRI ASCII .asc).
        resroot: Prefix for all simulation output files.
        dirroot: Directory where simulation outputs will be written.
        sim_time: Total simulation duration in seconds.
        initial_tstep: Initial computational time step in seconds.
        massint: Interval in seconds for writing mass balance summary.
        saveint: Interval in seconds for saving spatial raster outputs (.wd).
        manning_path: Optional path to spatially distributed Manning n (.asc).
        infil_path: Optional path to distributed infiltration grid (.asc, mm/hr).
        rainfall_path: Optional path to uniform time-varying rainfall (.rain/.asc).
        dynamicrain_path: Optional path to NetCDF dynamic rainfall (.nc).
        solver: Solver formulation ('acceleration' or 'fv1').
        depththresh: Minimum depth (m) to consider a cell wet.
        fpfric: Uniform Manning roughness (used if manning_path is not given).
        infiltration: Uniform infiltration rate in m/s (if infil_path is not given).
        extra_params: Additional keyword-value pairs to write to the .par file.

    Returns:
        String content of the .par file.
    """
    lines = [
        f"DEMfile\t\t\t{dem_path.as_posix()}",
        f"resroot\t\t\t{resroot}",
        f"dirroot\t\t\t{dirroot.as_posix()}",
        f"sim_time\t\t{float(sim_time):.1f}",
        f"initial_tstep\t\t{float(initial_tstep):.2f}",
        f"massint\t\t\t{float(massint):.1f}",
        f"saveint\t\t\t{float(saveint):.1f}",
        f"depththresh\t\t{float(depththresh):.4f}",
    ]

    # Solver
    if solver.lower() == "acceleration":
        lines.append("acceleration")
    elif solver.lower() == "fv1":
        lines.append("fv1")
    else:
        raise ValueError(f"Unknown solver: {solver}. Must be 'acceleration' or 'fv1'.")

    # Friction
    if manning_path is not None:
        lines.append(f"manningfile\t\t{manning_path.as_posix()}")
    elif fpfric is not None:
        lines.append(f"fpfric\t\t\t{float(fpfric):.4f}")
    else:
        lines.append("fpfric\t\t\t0.0350")

    # Infiltration
    if infil_path is not None:
        lines.append(f"infilfile\t\t{infil_path.as_posix()}")
    elif infiltration is not None:
        lines.append(f"infiltration\t\t{float(infiltration):.8f}")

    # Rainfall
    if rainfall_path is not None:
        lines.append(f"rainfall\t\t{rainfall_path.as_posix()}")
    elif dynamicrain_path is not None:
        lines.append(f"dynamicrainfile\t\t{dynamicrain_path.as_posix()}")

    # Extra options
    if extra_params:
        for k, v in extra_params.items():
            if v is True:
                lines.append(str(k))
            elif v is not False and v is not None:
                lines.append(f"{k}\t\t\t{v}")

    lines.append("")  # trailing newline
    return "\n".join(lines)


def write_par(
    output_path: Path,
    dem_path: Path,
    resroot: str,
    dirroot: Path,
    sim_time: float,
    **kwargs: Any,
) -> Path:
    """Generate and write a LISFLOOD-FP .par file to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = generate_par(
        dem_path=dem_path,
        resroot=resroot,
        dirroot=dirroot,
        sim_time=sim_time,
        **kwargs,
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    return output_path
