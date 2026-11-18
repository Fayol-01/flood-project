#!/usr/bin/env python3
"""scripts/download_era5.py

Download hourly ERA5 precipitation for Kerala August 2018 event via CDS API.
Requires ~/.cdsapirc configured with personal access token.
"""
from pathlib import Path
import cdsapi

output_dir = Path("data/raw/era5")
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "era5_kerala_aug2018.nc"

dataset = "reanalysis-era5-single-levels"
request = {
    "product_type": ["reanalysis"],
    "variable": ["total_precipitation"],
    "year": ["2018"],
    "month": ["08"],
    "day": [f"{d:02d}" for d in range(1, 32)],
    "time": [f"{h:02d}:00" for h in range(24)],
    "data_format": "netcdf",
    "download_format": "unarchived",
    "area": [13, 74, 8, 78],  # North, West, South, East (Kerala catchment)
}

print(f"Connecting to Copernicus CDS API...")
print(f"Target dataset: {dataset}")
print(f"Saving to: {output_file}")

client = cdsapi.Client()
client.retrieve(dataset, request, str(output_file))

print(f"ERA5 download complete: {output_file}")
