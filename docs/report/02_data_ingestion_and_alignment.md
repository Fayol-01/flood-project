# Chapter 2: Data Ingestion & Hydraulic Alignment

## 2.1 Multi-Source Geospatial Ingestion
The system ingests, cleans, and harmonizes heterogeneous earth observation, satellite reanalysis, elevation, and open vector datasets:

1. **Digital Elevation Model (DEM):**
   - Streamed from AWS Copernicus 30m Open Data / FABDEM (Forest And Buildings removed Copernicus DEM).
   - Clipped to study area boundary, reprojected to UTM 43N (EPSG:32643), bilinear resampling to $150 \times 150$ grid.
   - Sinks filled and hydrologically conditioned.
2. **Land Cover & Manning's Roughness ($n$):**
   - Ingested from ESA WorldCover 10m v200.
   - Nearest-neighbor downsampling to 30m grid.
   - Calibrated lookup table mapping ESA land cover classes to hydraulic Manning's $n$:
     - Built-up: $0.025\text{ s/m}^{1/3}$
     - Tree cover: $0.120\text{ s/m}^{1/3}$
     - Shrubland: $0.070\text{ s/m}^{1/3}$
     - Grassland: $0.040\text{ s/m}^{1/3}$
     - Cropland: $0.050\text{ s/m}^{1/3}$
     - Bare vegetation: $0.025\text{ s/m}^{1/3}$
     - Water bodies: $0.035\text{ s/m}^{1/3}$
3. **Soil Infiltration Capacity:**
   - Infiltration rate grid ($f_0$ in mm/hr) mapped based on soil hydrologic groups and imperviousness:
     - Impervious built-up: $2.0\text{ mm/hr}$
     - Urban mixed: $10.0\text{ mm/hr}$
     - Vegetated permeable: $25.0 - 50.0\text{ mm/hr}$
4. **Precipitation Regimes:**
   - **NASA GPM IMERG Final Run V07B:** 192 half-hourly granules covering August 15–18, 2018 (Kerala Mega-Flood event).
   - **Copernicus ERA5:** Hourly total precipitation reanalysis covering Kerala for August 2018.
   - **Open-Meteo REST API:** Live hourly precipitation forecast fetcher.
   - **Synthetic Design Storms:** Chicago storm hyetograph generator with configurable peak intensity, skewness, and duration.
5. **Transportation & Critical Infrastructure:**
   - Extracted via OSMnx from OpenStreetMap.
   - **Roads:** 10,475 vector segments with attributes (highway classification, length, oneway, lane count, speed limits).
   - **Facilities:** 85 critical facilities (hospitals, trauma centers, police headquarters, fire stations).

## 2.2 Raster Alignment Verification
All primary raster grids (DEM, Manning's $n$, and infiltration capacity) are verified to possess strictly identical spatial metadata:
- Extent: $712{,}500$ to $717{,}000$ Easting, $938{,}000$ to $942{,}500$ Northing
- Shape: $(150, 150)$
- Resolution: $(30.0\text{ m}, 30.0\text{ m})$
- CRS: EPSG:32643 (WGS 84 / UTM Zone 43N)
- No NaN or inf values.
