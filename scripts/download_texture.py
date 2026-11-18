import urllib.request
from pathlib import Path

out_dir = Path("src/service/static")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. High-resolution Satellite Imagery (1024x1024)
url_sat = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
    "bbox=76.9295,8.4848,76.9706,8.5253&bboxSR=4326&size=1024,1024&imageSR=4326&format=png&f=image"
)
sat_file = out_dir / "satellite_texture.png"
print("Downloading satellite texture...", flush=True)
try:
    urllib.request.urlretrieve(url_sat, sat_file)
    print("Saved satellite texture:", sat_file, "size:", sat_file.stat().st_size)
except Exception as e:
    print("Failed to download satellite texture:", e)

# 2. Detailed Street Map Texture (1024x1024)
url_streets = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/export?"
    "bbox=76.9295,8.4848,76.9706,8.5253&bboxSR=4326&size=1024,1024&imageSR=4326&format=png&f=image"
)
streets_file = out_dir / "streets_texture.png"
print("Downloading street map texture...", flush=True)
try:
    urllib.request.urlretrieve(url_streets, streets_file)
    print("Saved street texture:", streets_file, "size:", streets_file.stat().st_size)
except Exception as e:
    print("Failed to download street texture:", e)
