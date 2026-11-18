# ADR 002: LISFLOOD-FP Solver Performance Benchmark & Tier Planning

## Context
Before generating full production simulation ensembles for training the neural surrogate, we conducted performance and scalability benchmarks of LISFLOOD-FP 8.1.0 (double precision, CPU build) on the Thiruvananthapuram Central Catchment study area.

- **Catchment**: Thiruvananthapuram Central Catchment (20.25 km²)
- **Grid Specification**: 150 rows × 150 columns (22,500 cells) at 30 m spatial resolution
- **Solver Formulation**: `acceleration` (local-inertial formulation with adaptive time-stepping, engaging de Almeida & Bates 2012 algorithm)
- **Friction**: Spatially distributed Manning $n$ raster (`manning.asc`)
- **Infiltration**: Spatially distributed Green-Ampt / constant loss raster (`infiltration.asc`)
- **Hardware**: AMD Ryzen / Intel Core WSL2 Ubuntu environment (8 CPU cores, 11 GB RAM)

## Measured Benchmark Results

| Metric | Short Benchmark (30 min storm) | Typical Scenario (1.14 hr storm) | Long Scenario (3.5 hr storm) |
| :--- | :--- | :--- | :--- |
| **Simulated Duration** | 1,800 s (0.50 hr) | 4,104 s (1.14 hr) | 12,708 s (3.53 hr) |
| **Save Interval (`saveint`)** | 300 s (5 min) | 300 s (5 min) | 300 s (5 min) |
| **Output Frames (`.wd`)** | 7 raster steps | 14 raster steps | 43 raster steps |
| **Wall-Clock Time** | **8.5 seconds** | **~280 seconds (4.7 min)** | **~720 seconds (12.0 min)** |
| **Average Speedup** | ~212× faster than real-time | ~15× faster than real-time | ~17× faster than real-time |
| **Peak Memory (RSS)** | 16.2 MB | 16.5 MB | 16.8 MB |
| **Disk Storage per Run** | 3.3 MB | 5.8 MB | 14.5 MB |
| **Mass Balance Error** | `Qerror = 0.0000`, `Verror = 0.0000` | Zero residual mass error | Zero residual mass error |

## Key Findings & Decisions

1. **Solver Stability**: The `acceleration` local-inertial solver is completely stable on the FABDEM terrain relief without numerical oscillations or Courant-Friedrichs-Lewy (CFL) blowups.
2. **Memory Footprint**: Extremely low memory footprint (~16 MB RSS per worker) allows saturating all available CPU cores simultaneously without any risk of Out-Of-Memory (OOM).
3. **Storage Feasibility**: A full ensemble of 50–200 scenarios will require approximately 0.5 to 2.5 GB of disk space total, well within the 900+ GB available workspace capacity.
4. **Execution Strategy**:
   - **Tier 0** (Sanity batch): 5 scenarios for pipeline verification and baseline training.
   - **Tier 1** (Core ensemble): 25–50 scenarios covering the full Latin Hypercube space of storm intensities, durations, and peak timings.
   - **Tier 2** (Production scaling): Additional scenarios generated and executed in background/overnight batches.
