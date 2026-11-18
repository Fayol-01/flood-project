# Chapter 1: Introduction & Study Area Context

## 1.1 Project Overview & Motivation
Urban pluvial flash flooding poses severe existential threats to public safety, economic infrastructure, and emergency logistics in tropical coastal cities. Monsoon cloudbursts generate localized inundation within minutes, overwhelming urban drainage networks and submerging critical arterial roads. 

While two-dimensional hydrodynamic numerical models (such as LISFLOOD-FP, SWMM, and TELEMAC-2D) accurately solve the shallow-water equations, their high computational complexity prevents real-time emergency routing or interactive urban planning. A standard 3.5-hour hydrodynamic simulation across thousands of grid cells requires minutes to hours of compute time—far too slow for dynamic evacuation coordination or minutes-level storm surge alerting.

To resolve this latency bottleneck, this B.Tech CSE Final Year Project presents an **AI-Driven Urban Flood and Traffic Risk Simulation System** ("FloodAI Twin"). By coupling physics-based numerical simulations with deep neural operator surrogates (U-Net and Fourier Neural Operators), the system achieves:
1. **Sub-second flood depth inference** (~1.45 ms per time step, a 2000× speedup over numerical solvers).
2. **Distribution-free Uncertainty Quantification** via Deep Ensembles ($K=5$) and split-conformal calibration with guaranteed 90% confidence intervals.
3. **Multi-class Road Hazard Assessment** translating continuous flood depths into vehicle-specific passability (sedan, SUV, truck, ambulance, auto-rickshaw).
4. **Flood-Aware Dijkstra Emergency Routing** and facility isolation detection across 85 hospitals and emergency centers.
5. **Interactive Planning Sandbox** enabling urban engineers to perform what-if interventions (retention ponds, road embankments, perimeter flood walls) and view instant delta impact.

## 1.2 Study Area: Thiruvananthapuram Central Catchment
The central urban core of Thiruvananthapuram, Kerala, India was calibrated and selected as the primary study area:
- **Spatial Extent:** $4.5\text{ km} \times 4.5\text{ km}$ ($20.25\text{ km}^2$).
- **Bounding Box (UTM Zone 43N, EPSG:32643):**
  - Easting: $712{,}500\text{ m}$ to $717{,}000\text{ m}$
  - Northing: $938{,}000\text{ m}$ to $942{,}500\text{ m}$
  - WGS84 Bounding Box: $76.9295^\circ\text{E} - 76.9706^\circ\text{E}$, $8.4848^\circ\text{N} - 8.5253^\circ\text{N}$
- **Spatial Resolution:** $30\text{ m}$ grid cell size ($150 \times 150 = 22{,}500$ cells).
- **Hydrological Characteristics:**
  - High urban density, low natural permeability, and proximity to the Karamana River and Arabian Sea.
  - Historical vulnerability to severe monsoon waterlogging (notably the August 2018 mega-floods affecting Thampanoor, East Fort, and Pazhavangadi).
