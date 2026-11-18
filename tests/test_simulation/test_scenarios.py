from pathlib import Path
import numpy as np
import pytest
from src.simulation.scenarios import sample_scenarios, build_scenario_files


def test_sample_scenarios_bounds():
    n = 10
    df = sample_scenarios(n=n, seed=123)
    assert len(df) == n
    assert "scenario_id" in df.columns
    assert "duration_hours" in df.columns
    assert "peak_intensity_mm_hr" in df.columns
    assert "total_depth_mm" in df.columns
    assert "manning_scale" in df.columns
    assert "infil_scale" in df.columns

    # Check bounds
    assert (df["duration_hours"] >= 1.0).all() and (df["duration_hours"] <= 4.0).all()
    assert (df["peak_intensity_mm_hr"] >= 25.0).all() and (df["peak_intensity_mm_hr"] <= 120.0).all()
    assert (df["total_depth_mm"] >= 30.0).all() and (df["total_depth_mm"] <= 140.0).all()


def test_build_scenario_files(tmp_path):
    # Create dummy base directory
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    dem_content = (
        "ncols 5\nnrows 5\nxllcorner 0.0\nyllcorner 0.0\ncellsize 10.0\nnodata_value -9999.0\n"
        + "\n".join(["10.0 10.0 10.0 10.0 10.0"] * 5)
    )
    (base_dir / "dem.asc").write_text(dem_content)
    (base_dir / "manning.asc").write_text(dem_content)
    (base_dir / "infiltration.asc").write_text(dem_content)

    sc_dir = tmp_path / "sc_001"
    scenario = {
        "scenario_id": "sc_001",
        "duration_hours": 1.0,
        "peak_intensity_mm_hr": 50.0,
        "total_depth_mm": 50.0,
        "r_factor": 0.35,
        "manning_scale": 1.0,
        "infil_scale": 1.0,
    }

    par_path = build_scenario_files(
        scenario=scenario,
        base_processed_dir=base_dir,
        scenario_dir=sc_dir,
    )
    assert par_path.exists()
    assert (sc_dir / "rainfall.rain").exists()
    assert (sc_dir / "simulation.par").exists()
