import osmnx as ox

ox.settings.user_agent = "FloodSimulationResearch/1.0"
ox.settings.requests_timeout = 60
bbox = (76.9295, 8.4848, 76.9706, 8.5253)
print("Querying Overpass for drive network in Trivandrum...", flush=True)
try:
    G = ox.graph_from_bbox(bbox=bbox, network_type="drive")
    print(f"Success! {len(G.nodes)} nodes, {len(G.edges)} edges.", flush=True)
except Exception as e:
    print("Error:", e, flush=True)
