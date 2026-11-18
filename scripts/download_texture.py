import urllib.request
from pathlib import Path

out_dir = Path("src/service/static")
out_dir.mkdir(parents=True, exist_ok=True)

bbox_str = "76.92951,8.48478,76.97058,8.52526"

# 1. High-resolution 2048x2048 Satellite Imagery
url_sat = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
    f"bbox={bbox_str}&bboxSR=4326&size=2048,2048&imageSR=4326&format=png&f=image"
)
sat_file = out_dir / "satellite_texture.png"
print("Downloading 2048x2048 satellite texture...", flush=True)
try:
    urllib.request.urlretrieve(url_sat, sat_file)
    print("Saved satellite texture:", sat_file, "size:", sat_file.stat().st_size)
except Exception as e:
    print("Failed to download satellite texture:", e)

# 2. Detailed 2048x2048 Street Map Texture
url_streets = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/export?"
    f"bbox={bbox_str}&bboxSR=4326&size=2048,2048&imageSR=4326&format=png&f=image"
)
streets_file = out_dir / "streets_texture.png"
print("Downloading 2048x2048 street map texture...", flush=True)
try:
    urllib.request.urlretrieve(url_streets, streets_file)
    print("Saved street texture:", streets_file, "size:", streets_file.stat().st_size)
except Exception as e:
    print("Failed to download street texture:", e)
