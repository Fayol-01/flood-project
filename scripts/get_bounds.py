import rasterio
from pyproj import Transformer

with rasterio.open("data/processed/thiruvananthapuram_central/dem_fabdem.tif") as src:
    bounds = src.bounds
    crs = src.crs
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    min_lon, min_lat = t.transform(bounds.left, bounds.bottom)
    max_lon, max_lat = t.transform(bounds.right, bounds.top)
    print(f"BBOX: {min_lon:.5f},{min_lat:.5f},{max_lon:.5f},{max_lat:.5f}")
    print(f"Shape: {src.shape}")
