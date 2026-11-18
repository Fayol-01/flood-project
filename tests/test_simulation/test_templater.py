from pathlib import Path
import pytest
from src.simulation.templater import generate_par, write_par


def test_generate_par_acceleration():
    content = generate_par(
        dem_path=Path("dem.asc"),
        resroot="res_test",
        dirroot=Path("results"),
        sim_time=3600.0,
        initial_tstep=1.0,
        massint=300.0,
        saveint=300.0,
        manning_path=Path("manning.asc"),
        infil_path=Path("infil.asc"),
        rainfall_path=Path("rain.rain"),
        solver="acceleration",
        depththresh=0.01,
    )
    assert "DEMfile\t\t\tdem.asc" in content
    assert "resroot\t\t\tres_test" in content
    assert "acceleration" in content
    assert "manningfile\t\tmanning.asc" in content
    assert "infilfile\t\tinfil.asc" in content
    assert "rainfall\t\train.rain" in content
    assert "sim_time\t\t3600.0" in content


def test_generate_par_fv1_and_dynamicrain():
    content = generate_par(
        dem_path=Path("dem.asc"),
        resroot="res_dyn",
        dirroot=Path("results_dyn"),
        sim_time=1800.0,
        dynamicrain_path=Path("rain.nc"),
        solver="fv1",
        fpfric=0.035,
        infiltration=0.00001,
    )
    assert "fv1" in content
    assert "dynamicrainfile\t\train.nc" in content
    assert "fpfric\t\t\t0.0350" in content
    assert "infiltration\t\t0.00001000" in content


def test_write_par_creates_file(tmp_path):
    par_file = tmp_path / "test.par"
    write_par(
        output_path=par_file,
        dem_path=Path("dem.asc"),
        resroot="test",
        dirroot=tmp_path / "results",
        sim_time=100.0,
    )
    assert par_file.exists()
    assert "sim_time\t\t100.0" in par_file.read_text(encoding="utf-8")
