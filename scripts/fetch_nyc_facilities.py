#!/usr/bin/env python3
"""Populate NYC Lower Manhattan facilities.gpkg from NYC OpenData Facilities DB."""
import json
import urllib.parse
import urllib.request
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Point

out_dir = Path("data/processed/nyc_lower_manhattan")
meta = json.loads((out_dir / "city_meta.json").read_text())
min_lon, min_lat, max_lon, max_lat = meta["bbox_wgs84"]

params = urllib.parse.urlencode({
    "borocode": "1",
    "$select": "facname,facsubgrp,facgroup,latitude,longitude",
    "$limit": "5000",
})
url = f"https://data.cityofnewyork.us/resource/ji82-xba5.json?{params}"
req = urllib.request.Request(url, headers={"User-Agent": "FloodSimulationResearch/1.0"})
with urllib.request.urlopen(req, timeout=30) as resp:
    rows = json.loads(resp.read().decode("utf-8"))

valid = []
for r in rows:
    try:
        lat = float(r["latitude"])
        lon = float(r["longitude"])
    except (KeyError, TypeError, ValueError):
        continue
    if (min_lon - 0.002) <= lon <= (max_lon + 0.002) and (min_lat - 0.002) <= lat <= (max_lat + 0.002):
        valid.append({
            "name": str(r.get("facname") or "NYC Facility"),
            "amenity": str(r.get("facsubgrp") or r.get("facgroup") or "facility"),
            "geometry": Point(lon, lat),
        })

gdf = gpd.GeoDataFrame(valid, crs="EPSG:4326").to_crs(meta["crs"])
keep_kw = ("FIRE", "POLICE", "HOSPITAL", "HEALTH", "CLINIC", "SCHOOL", "EMERGENCY", "TRANSIT", "FERRY")
mask = gdf["amenity"].str.upper().apply(lambda s: any(k in s for k in keep_kw)) | gdf["name"].str.upper().apply(lambda s: any(k in s for k in keep_kw))
filtered = gdf[mask] if mask.sum() >= 8 else gdf
filtered = filtered[["name", "amenity", "geometry"]].head(40).copy()
filtered.to_file(out_dir / "facilities.gpkg", driver="GPKG")
print(f"Saved {len(filtered)} facilities to {out_dir / 'facilities.gpkg'}")
