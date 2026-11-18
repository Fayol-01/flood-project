#!/usr/bin/env python3
"""scripts/verify_alignment.py

Verifies common grid alignment, coordinate reference systems, and value domains
across all Module 1 processed spatial data layers.
Usage:
    python scripts/verify_alignment.py --config config/study_area.yaml
"""
import argparse
import logging
from pathlib import Path
import sys
import geopandas as gpd
import numpy as np
import rasterio
import yaml

from src.data.schemas import StudyAreaConfig

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("verify_alignment")


def verify(condition: bool, message: str):
    if condition:
        print(f"  [PASS] {message}")
    else:
        print(f"  [FAIL] {message}")
        raise AssertionError(f"Verification failed: {message}")


def main():
    parser = argparse.ArgumentParser(description="Verify common grid alignment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Path to study area YAML config file.",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    config = StudyAreaConfig(**cfg["study_area"])

    proc_dir = Path(f"data/processed/{config.name}")
    print("\n===========================================")
    print(f" Common Grid Verification: {config.name}")
    print("===========================================")

    dem_path = proc_dir / "dem_fabdem.tif"
    manning_path = proc_dir / "manning_n.tif"
    infil_path = proc_dir / "infiltration.tif"
    roads_path = proc_dir / "roads.gpkg"
    facs_path = proc_dir / "facilities.gpkg"

    for p in [dem_path, manning_path, infil_path, roads_path, facs_path]:
        verify(p.exists(), f"File exists: {p.name}")

    print("\n── 1. Raster Spatial Alignment ──")
    with (
        rasterio.open(dem_path) as dem_src,
        rasterio.open(manning_path) as man_src,
        rasterio.open(infil_path) as inf_src,
    ):

        # Shapes
        verify(
            dem_src.shape == (config.nrows, config.ncols),
            f"DEM shape is ({config.nrows}, {config.ncols})",
        )
        verify(man_src.shape == dem_src.shape, "Manning shape matches DEM")
        verify(inf_src.shape == dem_src.shape, "Infiltration shape matches DEM")

        # CRS
        target_crs_code = config.crs
        verify(dem_src.crs.to_string() == target_crs_code, f"DEM CRS is {target_crs_code}")
        verify(man_src.crs == dem_src.crs, "Manning CRS matches DEM")
        verify(inf_src.crs == dem_src.crs, "Infiltration CRS matches DEM")

        # Bounds
        tol = 1e-3
        b = dem_src.bounds
        bounds_match = (
            abs(b.left - config.bbox_utm.xmin) < tol
            and abs(b.bottom - config.bbox_utm.ymin) < tol
            and abs(b.right - config.bbox_utm.xmax) < tol
            and abs(b.top - config.bbox_utm.ymax) < tol
        )
        verify(bounds_match, f"DEM bounds match target UTM bounds: {b}")

        # Transforms
        verify(
            man_src.transform == dem_src.transform,
            "Manning affine transform matches DEM pixel-to-pixel",
        )
        verify(
            inf_src.transform == dem_src.transform,
            "Infiltration affine transform matches DEM pixel-to-pixel",
        )

        print("\n── 2. Raster Data Range Validation ──")
        dem_data = dem_src.read(1)
        valid_dem = dem_data[dem_data != config.nodata]
        verify(len(valid_dem) > 0, "DEM contains non-nodata valid pixels")
        verify(
            np.all(np.isfinite(valid_dem)),
            "DEM contains no NaNs or Inf values",
        )
        print(f"       DEM Elevation: min={valid_dem.min():.2f}m, max={valid_dem.max():.2f}m, mean={valid_dem.mean():.2f}m")
        verify(
            0.0 <= valid_dem.min() and valid_dem.max() <= 150.0,
            f"DEM elevation range is realistic for Trivandrum ([{valid_dem.min():.1f}, {valid_dem.max():.1f}] m)",
        )

        man_data = man_src.read(1)
        valid_man = man_data[man_data != config.nodata]
        print(f"       Manning's n: min={valid_man.min():.3f}, max={valid_man.max():.3f}")
        verify(
            0.010 <= valid_man.min() and valid_man.max() <= 0.150,
            "Manning's n values fall in valid physical hydraulic range [0.01, 0.15]",
        )

        inf_data = inf_src.read(1)
        valid_inf = inf_data[inf_data != config.nodata]
        print(f"       Infiltration: min={valid_inf.min():.1f} mm/hr, max={valid_inf.max():.1f} mm/hr")
        verify(
            0.0 <= valid_inf.min() and valid_inf.max() <= 50.0,
            "Infiltration values fall in valid physical range [0, 50] mm/hr",
        )

    print("\n── 3. Vector Layers Validation ──")
    roads_gdf = gpd.read_file(roads_path)
    verify(len(roads_gdf) > 0, f"Roads layer contains {len(roads_gdf)} segments")
    verify(roads_gdf.crs.to_string() == config.crs, f"Roads CRS is {config.crs}")

    facs_gdf = gpd.read_file(facs_path)
    verify(len(facs_gdf) > 0, f"Facilities layer contains {len(facs_gdf)} facilities")
    verify(facs_gdf.crs.to_string() == config.crs, f"Facilities CRS is {config.crs}")

    print("\n── 4. LISFLOOD-FP ASCII Grids ──")
    for asc_name in ["dem.asc", "manning.asc", "infiltration.asc"]:
        asc_file = proc_dir / asc_name
        verify(asc_file.exists(), f"ESRI ASCII grid exists: {asc_name}")
        with open(asc_file, "r", encoding="utf-8") as f:
            header = [f.readline().strip().split() for _ in range(6)]
        h_dict = {h[0]: float(h[1]) for h in header}
        verify(int(h_dict["ncols"]) == config.ncols, f"{asc_name} ncols == {config.ncols}")
        verify(int(h_dict["nrows"]) == config.nrows, f"{asc_name} nrows == {config.nrows}")
        verify(abs(h_dict["cellsize"] - config.cell_size) < 1e-4, f"{asc_name} cellsize == {config.cell_size}")

    print("\n===========================================")
    print(" ALL CHECKS PASSED: Common grid verified!")
    print("===========================================\n")


if __name__ == "__main__":
    main()
