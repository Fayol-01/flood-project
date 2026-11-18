import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
import yaml

from src.data.schemas import InfiltrationConfig, ManningConfig, StudyAreaConfig

logger = logging.getLogger(__name__)

TuplePath = Tuple[Path, np.ndarray]


def write_esri_ascii(
    output_path: Path,
    data: np.ndarray,
    xmin: float,
    ymin: float,
    cell_size: float,
    nodata: float = -9999.0,
) -> Path:
    """Export 2D numpy array as an ESRI ASCII grid (.asc) for LISFLOOD-FP."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nrows, ncols = data.shape

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"ncols         {ncols}\n")
        f.write(f"nrows         {nrows}\n")
        f.write(f"xllcorner     {xmin:.6f}\n")
        f.write(f"yllcorner     {ymin:.6f}\n")
        f.write(f"cellsize      {cell_size:.6f}\n")
        f.write(f"NODATA_value  {nodata:.1f}\n")

        for row in data:
            row_str = " ".join(f"{val:.4f}" if val != nodata else f"{nodata:.1f}" for val in row)
            f.write(row_str + "\n")

    logger.info("Saved ESRI ASCII grid to %s", output_path)
    return output_path


def align_raster(
    src_path: Path,
    dst_path: Path,
    config: StudyAreaConfig,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: Optional[float] = None,
    dst_nodata: float = -9999.0,
    dtype: str = "float32",
) -> TuplePath:
    """Reproject, clip, and resample input raster to the exact common study area grid."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    dst_transform = from_bounds(
        config.bbox_utm.xmin,
        config.bbox_utm.ymin,
        config.bbox_utm.xmax,
        config.bbox_utm.ymax,
        config.ncols,
        config.nrows,
    )

    with rasterio.open(src_path) as src:
        destination = np.full((config.nrows, config.ncols), dst_nodata, dtype=dtype)

        reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=config.crs,
            resampling=resampling,
            src_nodata=src_nodata if src_nodata is not None else src.nodata,
            dst_nodata=dst_nodata,
        )

        dst_profile = {
            "driver": "GTiff",
            "height": config.nrows,
            "width": config.ncols,
            "count": 1,
            "dtype": dtype,
            "crs": config.crs,
            "transform": dst_transform,
            "nodata": dst_nodata,
            "compress": "lzw",
        }

        with rasterio.open(dst_path, "w", **dst_profile) as dst:
            dst.write(destination, 1)

    logger.info("Aligned raster saved to %s (shape %s)", dst_path, destination.shape)
    return dst_path, destination


TuplePath = tuple[Path, np.ndarray]


def prepare_dem(
    raw_dem_path: Path,
    processed_dir: Path,
    config: StudyAreaConfig,
) -> Path:
    """Align raw DEM to common grid and export both GeoTIFF and ESRI ASCII formats."""
    tif_path = processed_dir / "dem_fabdem.tif"
    asc_path = processed_dir / "dem.asc"

    _, dem_array = align_raster(
        src_path=raw_dem_path,
        dst_path=tif_path,
        config=config,
        resampling=Resampling.bilinear,
        dst_nodata=config.nodata,
        dtype="float32",
    )

    # Export .asc for LISFLOOD-FP
    write_esri_ascii(
        output_path=asc_path,
        data=dem_array,
        xmin=config.bbox_utm.xmin,
        ymin=config.bbox_utm.ymin,
        cell_size=config.cell_size,
        nodata=config.nodata,
    )
    return tif_path


def prepare_manning(
    raw_worldcover_path: Path,
    processed_dir: Path,
    config: StudyAreaConfig,
    manning_yaml_path: Path,
) -> Path:
    """Map ESA WorldCover land use classes to Manning's n roughness coefficients."""
    tif_path = processed_dir / "manning_n.tif"
    asc_path = processed_dir / "manning.asc"

    # First resample land use classes using nearest neighbor (categorical)
    aligned_wc_tif = processed_dir / "temp_aligned_worldcover.tif"
    _, wc_array = align_raster(
        src_path=raw_worldcover_path,
        dst_path=aligned_wc_tif,
        config=config,
        resampling=Resampling.nearest,
        dst_nodata=0.0,
        dtype="uint8",
    )

    # Load lookup mapping
    with open(manning_yaml_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    manning_cfg = ManningConfig(**cfg_dict)

    n_array = np.full((config.nrows, config.ncols), manning_cfg.default_n, dtype="float32")

    for class_id, class_data in manning_cfg.classes.items():
        mask = wc_array == class_id
        n_array[mask] = class_data.n

    # Save Manning's n GeoTIFF
    dst_transform = from_bounds(
        config.bbox_utm.xmin,
        config.bbox_utm.ymin,
        config.bbox_utm.xmax,
        config.bbox_utm.ymax,
        config.ncols,
        config.nrows,
    )

    profile = {
        "driver": "GTiff",
        "height": config.nrows,
        "width": config.ncols,
        "count": 1,
        "dtype": "float32",
        "crs": config.crs,
        "transform": dst_transform,
        "nodata": config.nodata,
        "compress": "lzw",
    }

    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(n_array, 1)

    # Save Manning's n .asc for LISFLOOD-FP
    write_esri_ascii(
        output_path=asc_path,
        data=n_array,
        xmin=config.bbox_utm.xmin,
        ymin=config.bbox_utm.ymin,
        cell_size=config.cell_size,
        nodata=config.nodata,
    )

    if aligned_wc_tif.exists():
        aligned_wc_tif.unlink()

    logger.info("Manning's n raster prepared: %s", tif_path)
    return tif_path


def prepare_infiltration(
    raw_worldcover_path: Path,
    processed_dir: Path,
    config: StudyAreaConfig,
    infil_yaml_path: Path,
) -> Path:
    """Map ESA WorldCover land use classes to infiltration rate (mm/hr)."""
    tif_path = processed_dir / "infiltration.tif"
    asc_path = processed_dir / "infiltration.asc"

    # Resample land use classes using nearest neighbor
    aligned_wc_tif = processed_dir / "temp_aligned_worldcover_inf.tif"
    _, wc_array = align_raster(
        src_path=raw_worldcover_path,
        dst_path=aligned_wc_tif,
        config=config,
        resampling=Resampling.nearest,
        dst_nodata=0.0,
        dtype="uint8",
    )

    with open(infil_yaml_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)
    infil_cfg = InfiltrationConfig(**cfg_dict)

    infil_array = np.full(
        (config.nrows, config.ncols), infil_cfg.default_rate_mm_hr, dtype="float32"
    )

    for class_id, class_data in infil_cfg.classes.items():
        mask = wc_array == class_id
        infil_array[mask] = class_data.rate_mm_hr

    dst_transform = from_bounds(
        config.bbox_utm.xmin,
        config.bbox_utm.ymin,
        config.bbox_utm.xmax,
        config.bbox_utm.ymax,
        config.ncols,
        config.nrows,
    )

    profile = {
        "driver": "GTiff",
        "height": config.nrows,
        "width": config.ncols,
        "count": 1,
        "dtype": "float32",
        "crs": config.crs,
        "transform": dst_transform,
        "nodata": config.nodata,
        "compress": "lzw",
    }

    with rasterio.open(tif_path, "w", **profile) as dst:
        dst.write(infil_array, 1)

    # Save infiltration .asc for LISFLOOD-FP
    write_esri_ascii(
        output_path=asc_path,
        data=infil_array,
        xmin=config.bbox_utm.xmin,
        ymin=config.bbox_utm.ymin,
        cell_size=config.cell_size,
        nodata=config.nodata,
    )

    if aligned_wc_tif.exists():
        aligned_wc_tif.unlink()

    logger.info("Infiltration rate raster prepared: %s", tif_path)
    return tif_path
