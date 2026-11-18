from pathlib import Path
import numpy as np
import pytest
import rasterio

from src.data.rainfall import (
    create_lisflood_rain_netcdf,
    export_lisflood_uniform_ascii,
    generate_chicago_storm,
    generate_uniform_storm,
)
from src.data.schemas import StudyAreaConfig


@pytest.fixture
def sample_study_area_config():
    return StudyAreaConfig(
        name="test_area",
        display_name="Test Area",
        crs="EPSG:32643",
        bbox_utm={"xmin": 712410.0, "ymin": 938420.0, "xmax": 716910.0, "ymax": 942920.0},
        bbox_wgs84={"min_lon": 76.9295, "min_lat": 8.4848, "max_lon": 76.9706, "max_lat": 8.5253},
        cell_size=30.0,
        nrows=150,
        ncols=150,
        nodata=-9999.0,
    )


def test_chicago_storm_generation():
    times_sec, rates_mm_hr = generate_chicago_storm(
        duration_hours=2.0,
        dt_minutes=15.0,
        total_depth_mm=50.0,
        r_factor=0.35,
    )
    assert len(times_sec) == len(rates_mm_hr)
    assert len(times_sec) > 0
    assert np.all(rates_mm_hr >= 0.0)
    # Check peak is non-zero
    assert np.max(rates_mm_hr) > 0.0


def test_uniform_storm_generation():
    times_sec, rates_mm_hr = generate_uniform_storm(
        duration_hours=1.0,
        dt_minutes=15.0,
        intensity_mm_hr=25.0,
    )
    assert len(times_sec) == 4
    assert np.allclose(rates_mm_hr, 25.0)


def test_lisflood_rain_netcdf_creation(tmp_path, sample_study_area_config):
    nc_path = tmp_path / "test_rain.nc"
    times_hours = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    # Accumulated depth in mm per step (5 steps)
    accum_depth = np.array([0.0, 5.0, 15.0, 8.0, 2.0], dtype=np.float32)

    create_lisflood_rain_netcdf(
        output_path=nc_path,
        config=sample_study_area_config,
        times_hours=times_hours,
        accumulated_depth_mm=accum_depth,
    )

    assert nc_path.exists()
    import netCDF4 as nc

    with nc.Dataset(nc_path, "r") as ds:
        assert "rainfall_depth" in ds.variables
        assert ds.variables["rainfall_depth"].shape == (5, 150, 150)
        assert ds.variables["time"].shape == (5,)
        # Check y is descending
        y_vals = ds.variables["y"][:]
        assert y_vals[0] > y_vals[-1]
        # Check x is ascending
        x_vals = ds.variables["x"][:]
        assert x_vals[0] < x_vals[-1]


def test_extract_era5_rainfall(sample_study_area_config):
    era5_path = Path("data/raw/era5/era5_kerala_aug2018.nc")
    if not era5_path.exists():
        pytest.skip("ERA5 file not yet downloaded")

    from src.data.rainfall import extract_era5_rainfall

    times_sec, rates_mm_hr = extract_era5_rainfall(
        nc_path=era5_path,
        config=sample_study_area_config,
        start_date="2018-08-15",
        end_date="2018-08-17",
    )
    assert len(times_sec) > 0
    assert len(times_sec) == len(rates_mm_hr)
    assert np.all(rates_mm_hr >= 0.0)
    assert np.max(rates_mm_hr) > 0.0


def test_processed_rasters_exist_and_aligned():
    proc_dir = Path("data/processed/thiruvananthapuram_central")
    dem_path = proc_dir / "dem_fabdem.tif"
    man_path = proc_dir / "manning_n.tif"
    inf_path = proc_dir / "infiltration.tif"

    if not dem_path.exists():
        pytest.skip("Processed rasters not yet generated")

    with (
        rasterio.open(dem_path) as dem,
        rasterio.open(man_path) as man,
        rasterio.open(inf_path) as inf,
    ):
        assert dem.shape == (150, 150)
        assert man.shape == dem.shape
        assert inf.shape == dem.shape
        assert dem.crs.to_string() == "EPSG:32643"
        assert man.crs == dem.crs
        assert inf.crs == dem.crs
        assert man.transform == dem.transform
        assert inf.transform == dem.transform


def test_extract_imerg_rainfall(sample_study_area_config):
    imerg_dir = Path("data/raw/imerg")
    if not imerg_dir.exists() or not list(imerg_dir.glob("*.HDF5")):
        pytest.skip("IMERG files not yet downloaded")

    from src.data.rainfall import extract_imerg_rainfall

    times_sec, rates_mm_hr = extract_imerg_rainfall(
        imerg_dir=imerg_dir,
        config=sample_study_area_config,
    )
    assert len(times_sec) == 192
    assert len(rates_mm_hr) == 192
    assert np.all(rates_mm_hr >= 0.0)
    assert np.max(rates_mm_hr) > 0.0


