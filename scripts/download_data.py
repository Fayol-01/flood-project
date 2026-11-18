#!/usr/bin/env python3
"""scripts/download_data.py

End-to-end data acquisition and common-grid preprocessing for Module 1.
Usage:
    python scripts/download_data.py --config config/study_area.yaml
"""
import argparse
import logging
from pathlib import Path
import sys
import yaml

from src.data.download import (
    download_dem,
    download_facilities,
    download_roads,
    download_worldcover,
)
from src.data.preprocess import (
    prepare_dem,
    prepare_infiltration,
    prepare_manning,
)
from src.data.schemas import StudyAreaConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("download_data")


def main():
    parser = argparse.ArgumentParser(description="Download and align data for study area.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/study_area.yaml"),
        help="Path to study area YAML config file.",
    )
    args = parser.parse_args()

    if not args.config.exists():
        logger.error("Configuration file not found: %s", args.config)
        sys.exit(1)

    with open(args.config, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    config = StudyAreaConfig(**raw_cfg["study_area"])
    logger.info("Loaded study area config: %s (%s)", config.name, config.display_name)

    # Directory layout
    raw_dir = Path("data/raw")
    processed_dir = Path(f"data/processed/{config.name}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download raw DEM COG window
    logger.info("--- Step 1: Ingesting DEM ---")
    raw_dem_path = raw_dir / f"dem_raw_{config.name}.tif"
    if not raw_dem_path.exists():
        download_dem(config, raw_dem_path)
    else:
        logger.info("Found cached raw DEM at %s", raw_dem_path)

    # 2. Download raw ESA WorldCover COG window
    logger.info("--- Step 2: Ingesting ESA WorldCover Land Cover ---")
    raw_wc_path = raw_dir / f"worldcover_raw_{config.name}.tif"
    if not raw_wc_path.exists():
        download_worldcover(config, raw_wc_path)
    else:
        logger.info("Found cached raw WorldCover at %s", raw_wc_path)

    # 3. Download OSM Roads & Facilities
    logger.info("--- Step 3: Downloading OSM Street Network & Facilities ---")
    roads_path = processed_dir / "roads.gpkg"
    if not roads_path.exists():
        download_roads(config, roads_path)
    else:
        logger.info("Found cached roads at %s", roads_path)

    facilities_path = processed_dir / "facilities.gpkg"
    if not facilities_path.exists():
        download_facilities(config, facilities_path)
    else:
        logger.info("Found cached facilities at %s", facilities_path)

    # 4. Preprocess DEM to Common Grid
    logger.info("--- Step 4: Aligning DEM to Common Grid ---")
    dem_tif = prepare_dem(raw_dem_path, processed_dir, config)

    # 5. Preprocess Manning's n
    logger.info("--- Step 5: Generating Manning's n Roughness Grid ---")
    manning_cfg_path = Path("config/landcover_manning.yaml")
    manning_tif = prepare_manning(raw_wc_path, processed_dir, config, manning_cfg_path)

    # 6. Preprocess Infiltration
    logger.info("--- Step 6: Generating Infiltration Capacity Grid ---")
    infil_cfg_path = Path("config/landcover_infiltration.yaml")
    infil_tif = prepare_infiltration(raw_wc_path, processed_dir, config, infil_cfg_path)

    logger.info("==================================================")
    logger.info("MODULE 1 DATA PROCESSING COMPLETE!")
    logger.info("Processed outputs ready in %s:", processed_dir)
    logger.info("  - Aligned DEM (GeoTIFF):        %s", dem_tif)
    logger.info("  - Aligned DEM (ESRI ASCII):      %s", processed_dir / "dem.asc")
    logger.info("  - Manning's n (GeoTIFF):         %s", manning_tif)
    logger.info("  - Manning's n (ESRI ASCII):     %s", processed_dir / "manning.asc")
    logger.info("  - Infiltration (GeoTIFF):        %s", infil_tif)
    logger.info("  - Infiltration (ESRI ASCII):    %s", processed_dir / "infiltration.asc")
    logger.info("  - OSM Roads (GeoPackage):        %s", roads_path)
    logger.info("  - OSM Facilities (GeoPackage):   %s", facilities_path)
    logger.info("==================================================")


if __name__ == "__main__":
    main()
