# Chapter 7: Planning Sandbox & Terrain Intervention (What-If Modeling)

## 7.1 Engineering Motivation
Municipal city planners and flood engineers frequently evaluate mitigation options:
- "If we excavate a 2-hectare retention pond here, how much will downstream hospital access improve?"
- "If we elevate this critical arterial road by 0.50m, can ambulances stay connected during a 50-year storm?"
- "What is the cost-benefit of a 1.5m flood wall along the canal?"

Traditional numerical solvers require hours to re-mesh and re-solve each scenario. The **Planning Sandbox** leverages the neural surrogate to re-evaluate modified terrain in **under 10 milliseconds**.

## 7.2 Intervention Edit Operators
Implemented in `src/planning/edits.py`:
1. **`add_drain_basin(dem, bounds, depth)`:** Excavates a detention basin or retention pond into the raster elevation grid by subtracting elevation within a defined polygon bounding box.
2. **`raise_road_embankment(dem, road_geom, height, width)`:** Raises the digital elevation profile along a buffered road corridor vector, protecting the roadway from surface runoff overtopping.
3. **`add_flood_barrier(dem, line, height, thickness)`:** Installs a flood barrier wall or levee by elevating raster cells along a polyline.

## 7.3 Diff Analysis & Impact Metrics
Implemented in `src/planning/diff.py`:
- **$\Delta \text{Depth} = h_{\text{edited}} - h_{\text{baseline}}$**: Visualized as a green-to-red delta raster (green indicates depth reduction).
- **Spared Inundated Area (ha)**: Reduction in hectares submerged above 5 cm.
- **Percent Inundation Reduction**:
  $$\% \text{ Reduction} = \frac{\text{Area}_{\text{baseline}} - \text{Area}_{\text{edited}}}{\text{Area}_{\text{baseline}}} \times 100\%$$
- **Delta Road Passability**: Quantitative count of newly passable road corridors.
- **Delta Facility Access**: Number of isolated hospitals restored to accessible status.
