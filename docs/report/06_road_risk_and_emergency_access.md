# Chapter 6: Road Hazard Modeling & Emergency Routing

## 6.1 Road Network Depth Sampling
For each of the 10,475 vector road segments in the study area, the vector geometry is sampled every 15 meters against the predicted flood depth raster. For each segment, we compute:
- Mean water depth ($h_{\text{mean}}$)
- Peak water depth ($h_{\text{max}}$)
- 95th percentile water depth ($h_{p95}$)
- Conservative upper conformal bound ($h_{\text{upper}}$)

## 6.2 Vehicle Passability Thresholds
Different vehicle types possess vastly differing wading depths and air-intake positions. We define calibrated thresholds in `config/vehicle_thresholds.yaml`:

| Vehicle Class | Warning Depth (m) | Max Passable Depth (m) | Min Speed Factor | Description |
|---|---|---|---|---|
| **Auto-rickshaw** | 0.10 | 0.18 | 0.40 | Light urban 3-wheeler |
| **Sedan** | 0.12 | 0.20 | 0.50 | Standard passenger car |
| **SUV** | 0.22 | 0.35 | 0.65 | High-clearance vehicle |
| **Emergency** | 0.30 | 0.45 | 0.70 | Ambulance & Fire Rescue |
| **Truck** | 0.35 | 0.50 | 0.75 | Heavy commercial freight |

When $h > h_{\text{max}}$, the segment is marked impassable (`passable = False`). For $h_{\text{warn}} < h \le h_{\text{max}}$, travel speed is linearly degraded.

## 6.3 Composite Road Danger Score
A composite danger index in $[0.0, 1.0]$ is assigned to every segment:
$$\text{Danger} = 0.70 \cdot \text{Risk}(h_{\text{max}}) + 0.30 \cdot \text{Risk}(h_{\text{mean}}) + \text{Penalty}_{\text{uncertainty}}$$
where $\text{Penalty}_{\text{uncertainty}} = 0.10$ if conformal prediction confidence is low.

## 6.4 Flood-Aware Dijkstra Routing & Facility Isolation
1. **Dynamic Edge Weighting:**
   $$\text{TravelTime}_{\text{flood}} = \frac{\text{TravelTime}_{\text{freeflow}}}{\max(s_{\text{factor}}, 0.05)} + 100 \cdot \text{Danger}$$
   Impassable edges are completely excised from the directed graph.
2. **Safe Shortest Path:** Dijkstra's algorithm computes the safest and fastest route between any origin and destination, safely bypassing deep underpasses and waterlogged corridors.
3. **Critical Facility Isolation:** Evaluates multi-source shortest paths from catchment boundary entry gateways to 85 emergency facilities (hospitals, fire stations, police headquarters). A facility is flagged as **ISOLATED** if all incoming road corridors are blocked by floodwaters exceeding emergency wading limits.
