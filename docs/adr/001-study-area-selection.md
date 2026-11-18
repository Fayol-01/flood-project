# ADR 001: Study Area Selection — Thiruvananthapuram Central Catchment

## Status
Accepted

## Context
The project requires an urban study area meeting the following criteria:
1. **Pluvial-dominated**: Driven by localized extreme rainfall / surface runoff rather than major riverine breach or pure coastal surge.
2. **Size**: Approximately 10–30 km² (suitable for rapid 2D simulation while capturing arterial street networks).
3. **Terrain Relief**: Non-flat topography. With 30 m global DEMs (FABDEM / Copernicus), vertical RMSE is roughly 1.5–2.5 m. In extremely flat coastal cities, this vertical uncertainty can rival or exceed street water depths. Topographical slope is essential for realistic gravity-driven hydraulic routing.
4. **Historical Pluvial Evidence**: Documented recurrent urban waterlogging hotspots with available meteorological data.
5. **OpenStreetMap Coverage**: High-density mapping of roads, buildings, and critical healthcare/emergency facilities.

Two candidate cities were shortlisted in Phase I:
- **Thiruvananthapuram (Trivandrum) Central Catchment**
- **Kochi (Cochin) Urban Core**

## Evaluation

| Criterion | Thiruvananthapuram Central Catchment | Kochi Urban Core |
|-----------|-------------------------------------|------------------|
| **Dominant Flood Mechanism** | **Pluvial / Surface Waterlogging**: Rapid runoff funneling into localized depressions (Thampanoor, Pazhavangadi). | **Mixed Fluvial / Tidal / Pluvial**: High tidal influence, backwaters, and river discharge from Periyar/Muvattupuzha. |
| **Topography / Elevation Relief** | **Moderate Relief (5 m to 80 m ASL)**: Undulating terrain with natural ridge-valley drainage systems. Low risk of DEM vertical noise completely overwhelming hydraulic gradients. | **Extremely Low Relief (0 m to 5 m ASL)**: Flat coastal terrain where tidal backwater and drainage lock dominate. 30 m DEM vertical noise causes severe artifacts. |
| **Documented Hotspots** | Chronic flash-ponding at Thampanoor Central Station, East Fort, Palayam underpass, and Pattom basin during SW and NE monsoons. | Severe flooding in 2018/2019/recent years, but confounded by estuary surge and dam gates. |
| **OSM Data Quality** | High: Detailed mapping of road network, multi-tier hospitals (Medical College, General Hospital), fire stations. | Very High: Good building footprints and road topology. |
| **Simulation Suitability (30 m grid)** | **Ideal**: 4.5 km × 4.5 km (20.25 km², 150 × 150 cells) provides sharp hydraulic boundaries on 30 m grid. | Marginal without high-res lidar and 1D drainage canal network. |

## Decision
We select **Thiruvananthapuram Central Catchment** as the primary study area for Phase II.

### Geographic Definition
- **CRS**: `EPSG:32643` (WGS 84 / UTM zone 43N)
- **Bounding Box (EPSG:32643)**:
  - `xmin`: 712410.0 m
  - `ymin`: 938420.0 m
  - `xmax`: 716910.0 m
  - `ymax`: 942920.0 m
- **Bounding Box (WGS 84)**:
  - `min_lon`: 76.9295°E, `min_lat`: 8.4848°N
  - `max_lon`: 76.9706°E, `max_lat`: 8.5253°N
- **Resolution**: 30.0 m
- **Grid Dimensions**: 150 columns × 150 rows (22,500 computational cells)
- **Coverage**: 20.25 km²

## Consequences
- The data ingestion pipeline will fetch FABDEM, ESA WorldCover, OSM road networks, and emergency POIs for this exact bounding box.
- The pipeline remains completely config-driven via `config/study_area.yaml`, allowing seamless multi-city generalization to Kochi or other cities as a Phase II stretch goal.
