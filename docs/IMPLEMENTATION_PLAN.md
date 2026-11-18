# Implementation Plan — Phase II

> **AI-Driven Urban Flood & Traffic Risk Simulation System**  
> B.Tech CSE Final-Year Project · Team of 4  
> Phase II Start: 2026-11-17 · Duration: 24 weeks (configurable)  
> Document version: 1.0

---

## Table of Contents

1. [Assumptions and Open Questions](#1-assumptions-and-open-questions)
2. [Environment Audit & Setup](#2-environment-audit--setup)
3. [Repository Structure & Git Workflow](#3-repository-structure--git-workflow)
4. [Data Contracts](#4-data-contracts)
5. [Module Plans](#5-module-plans)
6. [Scenario Design](#6-scenario-design)
7. [Solver Run Management](#7-solver-run-management)
8. [Surrogate Specifics](#8-surrogate-specifics)
9. [Validation Plan](#9-validation-plan)
10. [Road Risk Module](#10-road-risk-module)
11. [Emergency Access Module](#11-emergency-access-module)
12. [Planning Sandbox](#12-planning-sandbox)
13. [Service & Dashboard](#13-service--dashboard)
14. [Week-by-Week Schedule](#14-week-by-week-schedule)
15. [Team Work Split](#15-team-work-split)
16. [Risk Register](#16-risk-register)
17. [Definition of Done & MVP vs Stretch](#17-definition-of-done--mvp-vs-stretch)

---

## 1. Assumptions and Open Questions

### Assumptions (proceeding with these unless you override)

| # | Assumption | Rationale |
|---|-----------|-----------|
| A1 | **Study area ≈ 15 km² in Thiruvananthapuram** central catchment as default; Kochi core as fallback | Thiruvananthapuram has documented monsoon flooding, some terrain relief (~10-80m ASL), and good OSM coverage. Config-driven so the pipeline is city-agnostic. |
| A2 | **DEM resolution: 30 m** (FABDEM) for initial work; resample to 10–20 m only if compute allows | 30 m FABDEM is the best free bare-earth global DEM. At 30 m over 15 km², the grid is ~500×500 cells — fast for LISFLOOD-FP. |
| A3 | **Surrogate temporal output: 15-min snapshots** over a 24-hr storm event → 96 time steps | Balances resolution vs tensor size. Configurable. |
| A4 | **Solver runs target ~200 scenarios** for training (Tier 1: 50 quick coarse, Tier 2: 150 production, Tier 3: 20 extreme/extrapolation) + 50 held-out for validation/calibration | Feasible on one CPU over 4–8 weeks if each run takes 10–30 min at 30 m. |
| A5 | **ACC solver** is the starting solver; FV1 reserved for validation comparisons or steep sub-areas | ACC is faster and stable for mild terrain. T025_Rain test case validates it works. |
| A6 | **Phase II deliverable is a working prototype**, not production software. Stubs for Redis/tile-server/auth. | Keeps scope realistic for 4 students. |
| A7 | **No real-time sensor feeds** in scope. Live rainfall comes from Open-Meteo forecast API only. | Per project scope. |
| A8 | **Free compute only**: RTX 4060 (8 GB), Colab free tier, Kaggle notebooks as overflow | No paid cloud. Training batches scheduled overnight on the local GPU. |

### Open Questions (blocking — need your input on ≤5)

> [!IMPORTANT]
> Please answer these before we start implementation:

1. **Study area confirmation**: Are you set on Thiruvananthapuram central catchment, or should we evaluate Kochi first? (This affects the first 2 weeks of data work.):Thiruvananthapuram

2. **Team availability**: The schedule assumes each person contributes ~15 hrs/week. Are there exam blocks where availability drops? (I've built a 2-week buffer but need to place it correctly.):the entire thing should be possible to create using this implementation plan

3. **Existing Phase I artefacts**: Is there an architecture document, presentation, or any code from Phase I that I should incorporate or align the plan with?:NO

4. **Compute access**: Beyond the RTX 4060 laptop, does anyone on the team have access to a university GPU cluster or Google Cloud free credits?:NO, will consider google cloud with minimum cost 

5. **Report/thesis requirements**: Does the final submission require specific chapters, a LaTeX template, or a demo format that should shape what we build first?:YES

---

## 2. Environment Audit & Setup

> Full details in [docs/ENV_SETUP.md](file:///\\wsl$/Ubuntu/home/fayol/flood-project/docs/ENV_SETUP.md).

### Audit Summary (2026-11-17)

```
✅ PASS (10): OS, CPU (16c), Disk (950GB), GPU (RTX 4060 8GB), Driver (592.82),
              Python 3.12.3, pip 24.0, Git 2.43, GCC 13.3, CMake 3.28,
              NetCDF 4.9.2, HDF5 1.10.10, LISFLOOD-FP 8.1.0 (built + verified)

⚠️ WARN (6):  CUDA toolkit (not installed, GPU build unavailable),
              conda/mamba/uv (not installed), Docker (not in WSL2),
              Node.js (not in WSL2 PATH), PostgreSQL (not installed)

❌ FAIL (2):  GDAL/PROJ libraries (not installed),
              Python packages (no venv, nothing installed)
```

### LISFLOOD-FP Build Verification

| Item | Result |
|------|--------|
| Source | LISFLOOD-FP v8.2 zip (Zenodo DOI: 10.5281/zenodo.6912932) |
| Binary reports | v8.1.0 (double precision, rectangular channels, Q-mode 1) |
| Build type | CPU Release (no CUDA) |
| Config flags | `_NETCDF=1, _NUMERIC_MODE=1, _ONLY_RECT=1` |
| Linked libraries | libnetcdf, libhdf5, libgomp, libnuma |
| Test case | T025_Rain (`rain_flat.par`): completed in 0.28s, 2507 output files |
| Binary path | `software/LISFLOOD-FP/build-cpu/lisflood` |

### Required Actions Before Starting

| Priority | Action | Effort | Needs sudo? |
|----------|--------|--------|-------------|
| **P0** | Install GDAL/PROJ: `sudo apt install libgdal-dev gdal-bin libproj-dev proj-bin` | 2 min | Yes |
| **P0** | Create venv + install Python packages (see ENV_SETUP.md Steps 2–3) | 15 min | No |
| **P1** | Initialize git repo + `.gitignore` | 5 min | No |
| **P2** | Increase WSL2 memory to 12 GB (edit `.wslconfig`) | 2 min | No |
| **P3** | Install Node.js 20 (when dashboard work begins, ~Week 10) | 5 min | Yes |
| **P3** | Install PostgreSQL + PostGIS (when routing work begins, ~Week 8) | 5 min | Yes |
| **P4** | Install CUDA toolkit 12.6 (optional, ~2.5 GB download) | 20 min | Yes |

### Environment Doctor

Run `bash scripts/check_env.sh` to verify everything passes. See [scripts/check_env.sh](file:///\\wsl$/Ubuntu/home/fayol/flood-project/scripts/check_env.sh).

---

## 3. Repository Structure & Git Workflow

### Monorepo Layout

```
flood-project/
├── .github/
│   └── workflows/
│       ├── lint.yml              # Ruff + mypy on every PR
│       └── test.yml              # pytest on every PR
├── config/
│   ├── study_area.yaml           # Bounding box, CRS, grid params (city-agnostic)
│   ├── scenarios.yaml            # LHS parameters, counts, tiers
│   ├── vehicle_thresholds.yaml   # Depth-disruption per vehicle class
│   ├── solver.yaml               # LISFLOOD-FP template defaults
│   └── surrogate.yaml            # Architecture, loss weights, training schedule
├── data/
│   ├── raw/                      # DVC-tracked: DEM, land cover, rainfall downloads
│   ├── processed/                # DVC-tracked: reprojected, clipped, aligned grids
│   ├── scenarios/                # DVC-tracked: generated LISFLOOD-FP input dirs
│   └── training/                 # DVC-tracked: solver output → tensor format
├── docs/
│   ├── ENV_SETUP.md
│   ├── IMPLEMENTATION_PLAN.md    # This file
│   ├── DATA_CONTRACTS.md         # Detailed schemas (auto-linked from here)
│   └── adr/                     # Architecture Decision Records
├── models/                       # DVC-tracked: saved model checkpoints
│   ├── surrogate/
│   └── ensemble/
├── notebooks/                    # Exploration, not production code
│   ├── 01_data_exploration.ipynb
│   ├── 02_solver_output_analysis.ipynb
│   └── 03_surrogate_experiments.ipynb
├── scripts/
│   ├── check_env.sh
│   ├── download_data.py          # CLI: download DEM, land cover, rainfall
│   ├── prepare_grid.py           # Align all rasters to common grid
│   ├── generate_scenarios.py     # LHS sampling → LISFLOOD-FP configs
│   ├── run_solver.py             # Parallel LISFLOOD-FP runner with resume
│   ├── parse_outputs.py          # Solver output → training tensors
│   └── train_surrogate.py        # Training entry point
├── simulations/                  # LISFLOOD-FP test cases (existing)
│   └── T025_Rain/
├── software/
│   └── LISFLOOD-FP/              # Solver source + build
├── src/
│   ├── __init__.py
│   ├── data/                     # Module 1: Data ingestion
│   │   ├── __init__.py
│   │   ├── download.py           # DEM, WorldCover, rainfall fetchers
│   │   ├── preprocess.py         # Reproject, clip, align to common grid
│   │   ├── rainfall.py           # GPM IMERG, ERA5, Open-Meteo parsers
│   │   └── schemas.py            # Pydantic models for data contracts
│   ├── simulation/               # Module 2: Solver management
│   │   ├── __init__.py
│   │   ├── templater.py          # Generate .par files from config
│   │   ├── runner.py             # Parallel runner, resume, logging
│   │   ├── parser.py             # Read ASC/NetCDF outputs
│   │   └── scenarios.py          # LHS scenario generation
│   ├── surrogate/                # Module 3: Neural surrogate
│   │   ├── __init__.py
│   │   ├── dataset.py            # PyTorch Dataset
│   │   ├── unet.py               # U-Net architecture
│   │   ├── fno.py                # Fourier Neural Operator
│   │   ├── loss.py               # Data loss + mass-balance penalty
│   │   ├── train.py              # Training loop
│   │   ├── predict.py            # Inference wrapper
│   │   └── baselines.py          # Persistence, interpolation baselines
│   ├── uncertainty/              # Module 4: Uncertainty quantification
│   │   ├── __init__.py
│   │   ├── ensemble.py           # Deep ensemble (K models)
│   │   ├── conformal.py          # Split-conformal calibration
│   │   ├── dropout.py            # MC-dropout (ablation)
│   │   └── metrics.py            # Reliability, CRPS, Brier, coverage
│   ├── road_risk/                # Module 5: Road danger scoring
│   │   ├── __init__.py
│   │   ├── sampler.py            # Sample depth along road segments
│   │   ├── danger.py             # Danger score computation
│   │   └── passability.py        # Vehicle-class thresholds
│   ├── emergency/                # Module 6: Emergency access
│   │   ├── __init__.py
│   │   ├── graph.py              # OSM → NetworkX weighted graph
│   │   ├── isolation.py          # Facility isolation detection
│   │   └── isochrone.py          # Flood-aware isochrones
│   ├── planning/                 # Module 7: What-if sandbox
│   │   ├── __init__.py
│   │   ├── edits.py              # Terrain edit operators
│   │   ├── sandbox.py            # Re-run surrogate on edited terrain
│   │   └── diff.py               # Before/after comparisons
│   └── service/                  # Module 8: API + Dashboard
│       ├── __init__.py
│       ├── api.py                # FastAPI application
│       ├── routes/
│       │   ├── forecast.py
│       │   ├── risk.py
│       │   ├── routing.py
│       │   └── planning.py
│       ├── scheduler.py          # Forecast ingestion cron
│       └── models.py             # API response models
├── dashboard/                    # React frontend
│   ├── package.json
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   ├── MapView.tsx       # MapLibre GL JS
│   │   │   ├── TimeSlider.tsx
│   │   │   ├── RiskPanel.tsx
│   │   │   ├── IsochroneLayer.tsx
│   │   │   └── WhatIfPanel.tsx
│   │   └── api/                  # API client
│   └── public/
├── tests/
│   ├── conftest.py
│   ├── test_data/
│   ├── test_simulation/
│   ├── test_surrogate/
│   ├── test_uncertainty/
│   ├── test_road_risk/
│   ├── test_emergency/
│   ├── test_planning/
│   └── test_service/
├── .dvc/                         # DVC config
├── .dvcignore
├── .gitignore
├── .pre-commit-config.yaml
├── .env.example
├── Makefile                      # make doctor, make train, make serve, etc.
├── pyproject.toml                # Project metadata, ruff/mypy config
├── requirements.txt              # Main dependencies
├── requirements-lock.txt         # Pinned versions
├── requirements-dev.txt          # Dev/test dependencies
├── dvc.yaml                      # DVC pipeline stages
├── dvc.lock
├── docker-compose.yml            # PostgreSQL, API, dashboard
├── Dockerfile
└── README.md
```

### Git Workflow

| Item | Convention |
|------|-----------|
| **Branching** | `main` (stable, tagged releases) ← `dev` (integration) ← `feat/<module>/<desc>` |
| **Branch naming** | `feat/data/download-dem`, `feat/surrogate/unet-baseline`, `fix/solver/par-template` |
| **PRs** | Every merge to `dev` via PR with ≥1 review from another team member |
| **Commits** | Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:` |
| **Tags** | `v0.1.0` = vertical slice, `v0.2.0` = surrogate working, etc. |
| **CI** | GitHub Actions: `ruff check`, `mypy`, `pytest` on every PR |

### Coding Standards

- **Python**: Ruff (formatter + linter), mypy (type checking), Google-style docstrings
- **Config**: YAML for all configuration, Pydantic for validation
- **Tests**: pytest, ≥80% coverage on `src/` modules; each module has unit tests
- **Notebooks**: For exploration only, never imported by `src/`
- **Seeds**: Global seed set via config; every random operation uses it

### DVC / MLflow Conventions

| Tool | Purpose | Convention |
|------|---------|-----------|
| **DVC** | Track large data files, model checkpoints | `dvc add data/raw/...`, pipeline in `dvc.yaml` |
| **MLflow** | Track experiments, hyperparams, metrics | Local tracking server (`mlflow server`), experiment per model family |
| **Naming** | Experiment: `surrogate-unet`, `surrogate-fno`, `ensemble-k5` | Run tags: scenario count, loss weights, seed |

---

## 4. Data Contracts

### Common Grid Specification

All rasters are aligned to a **common grid** defined in `config/study_area.yaml`:

```yaml
study_area:
  name: "thiruvananthapuram_central"
  crs: "EPSG:32643"            # WGS 84 / UTM zone 43N (verified for Kerala)
  bbox:                         # In EPSG:32643 metres
    xmin: 348000
    ymin: 932000
    xmax: 353000
    ymax: 937000
  cell_size: 30.0              # metres (match FABDEM native resolution)
  nrows: 167                   # (ymax-ymin)/cell_size, rounded
  ncols: 167
  nodata: -9999.0
```

> [!NOTE]
> The 5 km × 5 km default above gives ~167×167 cells at 30 m, suitable for the vertical slice.
> Expand to 10–15 km² for production runs (up to ~500×500 cells).

### Module Data Contracts

#### Data Module → Simulation Module

| Output | Format | Shape / Structure | CRS | Description |
|--------|--------|-------------------|-----|-------------|
| DEM | GeoTIFF | (nrows, ncols), float32 | EPSG:32643 | FABDEM bare-earth elevation (m ASL) |
| Manning's n grid | GeoTIFF | (nrows, ncols), float32 | EPSG:32643 | Derived from WorldCover land-use classes |
| Infiltration grid | GeoTIFF | (nrows, ncols), float32 | EPSG:32643 | Derived from land cover + soil data (mm/hr) |
| Rainfall scenarios | NetCDF | (T, nrows, ncols), float32 | EPSG:32643 | Accumulated rainfall depth per time step (mm) |
| Road network | GeoPackage | LineString geometries | EPSG:32643 | OSM road segments via OSMnx |
| Facilities | GeoPackage | Point geometries | EPSG:32643 | Hospitals, fire stations, shelters from OSM |

**Naming convention**: `data/processed/{study_area}/{dataset}_{version}.{ext}`  
Example: `data/processed/tvm_central/dem_fabdem_v1.tif`

#### Simulation Module → Surrogate Module

| Output | Format | Shape | Description |
|--------|--------|-------|-------------|
| Training tensor — inputs | NumPy .npz / Zarr | (N, C_in, H, W) | N=scenarios, C_in=input channels (see §8) |
| Training tensor — targets | NumPy .npz / Zarr | (N, T, 1, H, W) | T=time steps, 1=depth channel |
| Scenario metadata | Parquet | (N, ~15 cols) | Rainfall params, solver time, run ID |

**Time step convention**: 15-min intervals over 24 hr → T=96 (configurable in `config/scenarios.yaml`).

**File naming**: `data/training/{study_area}/inputs_{run_id}.npz`, `targets_{run_id}.npz`

#### Surrogate Module → Uncertainty Module

| Output | Format | Shape | Description |
|--------|--------|-------|-------------|
| Ensemble predictions | NumPy / Zarr | (K, T, 1, H, W) | K=5 ensemble members |
| Ensemble mean | NumPy | (T, 1, H, W) | Pixel-wise mean depth |
| Ensemble std | NumPy | (T, 1, H, W) | Pixel-wise standard deviation |

#### Uncertainty Module → Road Risk Module

| Output | Format | Shape | Description |
|--------|--------|-------|-------------|
| Depth mean grid | GeoTIFF per time step | (nrows, ncols), float32 | Mean predicted depth (m) |
| Depth CI lower/upper | GeoTIFF per time step | (nrows, ncols), float32 | Conformal prediction bounds |
| Confidence flag grid | GeoTIFF per time step | (nrows, ncols), uint8 | 0=high conf, 1=low conf |

#### Road Risk Module → Emergency Access Module

| Output | Format | Structure | Description |
|--------|--------|-----------|-------------|
| Segment danger scores | GeoPackage | LineString + attrs per time step | danger_score, passability per vehicle class |
| Impassable segment IDs | Parquet per time step | (M, 3) cols: seg_id, vehicle_class, reason | Segments to remove from graph |

#### Emergency Access Module → Service

| Output | Format | Description |
|--------|--------|-------------|
| Isolation status | GeoJSON | Facilities with `is_isolated: bool` per time step |
| Flood-aware routes | GeoJSON | Optimal routes as LineString |
| Isochrones | GeoJSON | Reachability polygons from facilities |

### Rainfall Input Formats (LISFLOOD-FP Verified)

**Option A — Uniform time-varying** (`rainfall` keyword in .par):
```
# rain_rate.asc — ASCII time-series, NOT a raster
N  seconds              ← N entries, time unit
rate_mm_hr  time_sec    ← linearly interpolated
rate_mm_hr  time_sec
...
```

**Option B — Spatially varying** (`dynamicrainfile` keyword in .par):
```
NetCDF structure:
  dimensions: time, y, x
  variables:
    time(time)      float32  units="hour"
    x(x)            float64  units="m"   (cell centres, ascending)
    y(y)            float64  units="m"   (cell centres, DESCENDING)
    rainfall_depth(time,y,x) float32  units="mm"  (accumulated per dt)
```

> [!IMPORTANT]
> `rainfall_depth` is accumulated mm per time step, NOT a rate. The solver divides by dt internally.
> NetCDF grid origin must match the DEM origin. Rain tile size must be an integer multiple of DEM cell size.

---

## 5. Module Plans

### Module 1: Data Ingestion & Storage

| Item | Detail |
|------|--------|
| **Owner** | Person A (data & solver) |
| **Dependencies** | None (first module) |
| **Tools** | rasterio, pyproj, osmnx, xarray, earthaccess, cdsapi, httpx |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| D1 | Download FABDEM tiles for study area | 1 pd | GeoTIFF covering bbox, correct CRS |
| D2 | Download ESA WorldCover v200 | 0.5 pd | 10 m land cover tile, clipped to bbox |
| D3 | Build Manning's n lookup (WorldCover class → n value) | 1 pd | Config-driven table, produces n grid aligned to DEM |
| D4 | Build infiltration grid from land cover + literature values | 1 pd | Infiltration rate grid (mm/hr) |
| D5 | Download GPM IMERG for Aug 2018 Kerala event | 1 pd | NetCDF with 30-min rainfall, clipped to region |
| D6 | Download ERA5 `total_precipitation` for validation | 1 pd | Hourly rainfall, converted from accumulated to rate |
| D7 | Extract OSM road network via OSMnx | 0.5 pd | GeoPackage with all road types, EPSG:32643 |
| D8 | Extract facilities (hospitals, fire stations) from OSM | 0.5 pd | GeoPackage points with amenity tags |
| D9 | Align all rasters to common grid (reproject, clip, resample) | 2 pd | All rasters share identical bounds, resolution, CRS |
| D10 | Study area selection & validation | 2 pd | Document: terrain stats, flood evidence, OSM quality score |
| D11 | Write `download_data.py` CLI script | 1 pd | Single command downloads all data for a study area config |
| D12 | DVC tracking for all data artifacts | 1 pd | `dvc.yaml` pipeline, reproducible |

**Total: ~12 person-days**

**Risks**: NASA EarthData or CDS API may have slow queues. Mitigation: start downloads early, cache aggressively.

**Tests**: Verify CRS, alignment, nodata handling, value ranges for each output raster.

---

### Module 2: Simulation (LISFLOOD-FP Management)

| Item | Detail |
|------|--------|
| **Owner** | Person A (data & solver) |
| **Dependencies** | Module 1 (DEM, Manning's n, infiltration, rainfall) |
| **Tools** | LISFLOOD-FP 8.x, Python subprocess, NetCDF4, Jinja2 |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| S1 | Build .par file templater (Jinja2 or string.Template) | 2 pd | Generates valid .par from config dict; tested against T025_Rain |
| S2 | Build dynamic rainfall NetCDF generator | 2 pd | Produces valid `.nc` matching LISFLOOD-FP spec (see §4) |
| S3 | Build parallel solver runner with resume | 3 pd | Runs N scenarios, skips completed, logs progress, handles crashes |
| S4 | Build output parser (ASC/NetCDF → NumPy arrays) | 2 pd | Reads `.wd` files, assembles into (T, H, W) tensor per scenario |
| S5 | Run timing benchmark: 1 scenario at 30 m on study area | 1 pd | Measured wall-clock time, used to plan scenario counts |
| S6 | Generate Tier 1 scenarios (50 quick/coarse) | 2 pd | LHS-sampled, all complete, outputs parsed |
| S7 | Generate Tier 2 scenarios (150 production) | 3 pd | Full 24-hr runs, stored as training tensors |
| S8 | Generate Tier 3 scenarios (20 extreme) | 1 pd | Beyond training distribution, for extrapolation testing |
| S9 | Storage/compute audit | 0.5 pd | Document: bytes per scenario, total storage, estimated runtime |

**Total: ~16.5 person-days**

**Verified LISFLOOD-FP parameters used** (from source code analysis):

```
# Template for a pluvial scenario .par file
DEMfile              {dem_file}
dynamicrainfile      {rain_nc_file}
resroot              {scenario_id}
dirroot              results/{scenario_id}
sim_time             {sim_time_seconds}      # e.g. 86400 (24 hr)
initial_tstep        1.0
massint              900.0                   # 15-min mass balance
saveint              900.0                   # 15-min snapshots
manningfile          {manning_file}
infiltration         {infiltration_rate}     # or infilfile for spatial
acceleration                                 # ACC solver
depththresh          0.01
netcdf_out                                   # NetCDF output for easy parsing
qoutput                                      # Save discharge maps
```

**Risks**: Solver instability on real terrain (CFL violations). Mitigation: start with `initial_tstep=0.5`, enable adaptive time stepping, test on small sub-domain first. If ACC fails on steep streets, switch to `fv1`.

---

### Module 3: Surrogate Model

| Item | Detail |
|------|--------|
| **Owner** | Person B (surrogate & uncertainty) |
| **Dependencies** | Module 2 (training tensors) |
| **Tools** | PyTorch, MLflow, TensorBoard |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| M1 | Build PyTorch Dataset class | 2 pd | Loads input/target tensors, correct shapes, train/val/test splits |
| M2 | Implement U-Net baseline | 3 pd | Runs, converges on small data, MLflow logged |
| M3 | Implement physics-informed loss function | 2 pd | Data MSE + mass-balance penalty (see §8) |
| M4 | Train U-Net on Tier 1 data (quick iteration) | 2 pd | Converges, qualitative depth maps look reasonable |
| M5 | Implement Fourier Neural Operator (FNO) | 4 pd | Architecture runs, comparable or better than U-Net |
| M6 | Implement simple baselines (persistence, linear interp) | 1 pd | For ablation comparison |
| M7 | Train on full Tier 2 data | 3 pd | Best model selected, logged with metrics |
| M8 | Hyperparameter sweep (learning rate, loss weights, modes) | 2 pd | At least 10 runs, logged in MLflow |
| M9 | Speed-up measurement vs solver | 0.5 pd | Documented: seconds per scenario, speed-up factor |
| M10 | Ablation study (loss components, architectures) | 2 pd | Table of results for the report |

**Total: ~21.5 person-days**

**Risks**: 8 GB VRAM may limit batch size or model size. Mitigation: gradient accumulation, mixed precision (`torch.cuda.amp`), reduce spatial resolution if needed.

---

### Module 4: Uncertainty Quantification

| Item | Detail |
|------|--------|
| **Owner** | Person B (surrogate & uncertainty) |
| **Dependencies** | Module 3 (trained surrogate) |
| **Tools** | PyTorch, scikit-learn, mapie (optional) |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| U1 | Train deep ensemble (K=5, different seeds) | 3 pd | 5 models trained, predictions stacked |
| U2 | Implement split-conformal calibration | 2 pd | Calibrated on held-out scenarios, guaranteed coverage |
| U3 | Implement MC-dropout (ablation) | 1 pd | 20-pass dropout inference, variance computed |
| U4 | Rainfall-forecast uncertainty pipeline | 2 pd | Push ensemble rainfall through surrogate, aggregate |
| U5 | Reliability diagrams and metrics | 2 pd | CRPS, Brier score, interval coverage, plotted |
| U6 | Generate confidence flag grid | 1 pd | Binary grid: high/low confidence per cell per time step |

**Total: ~11 person-days**

---

### Module 5: Road Risk

| Item | Detail |
|------|--------|
| **Owner** | Person C (road risk & routing) |
| **Dependencies** | Module 4 (depth + confidence grids), Module 1 (road network) |
| **Tools** | geopandas, shapely, rasterio, numpy |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| R1 | Sample depth along road segments (raster → segment) | 2 pd | For each segment: max, mean, 95th-percentile depth |
| R2 | Implement danger score function | 2 pd | Configurable formula, outputs score ∈ [0, 1] per segment |
| R3 | Implement vehicle-class passability | 1.5 pd | Config-driven thresholds, boolean passable per class |
| R4 | Implement cautious rule for low-confidence segments | 1 pd | Segments with high uncertainty get worst-case treatment |
| R5 | Per-time-step computation | 1 pd | Outputs GeoPackage per time step with all attributes |
| R6 | Unit tests with synthetic depth grids | 1 pd | Known inputs → expected outputs |

**Total: ~8.5 person-days**

---

### Module 6: Emergency Access

| Item | Detail |
|------|--------|
| **Owner** | Person C (road risk & routing) |
| **Dependencies** | Module 5 (passability), Module 1 (facilities) |
| **Tools** | NetworkX, osmnx, shapely, (optional: PostGIS for indexing) |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| E1 | Build weighted graph from OSM road network | 2 pd | Edge weights = travel time (length/speed), flood-removable |
| E2 | Edge removal/reweighting based on passability | 1.5 pd | Impassable edges removed, dangerous edges penalized |
| E3 | Facility isolation detection | 2 pd | For each facility: is it reachable from any entry point? |
| E4 | Flood-aware shortest path routing | 2 pd | Dijkstra/A* on flood-modified graph |
| E5 | Isochrone computation | 2 pd | Reachability polygon from each facility at given time budget |
| E6 | Per-time-step graph recomputation | 1.5 pd | Efficient: only update changed edges per step |
| E7 | Integration tests with known graph topologies | 1 pd | Isolation, routes, isochrones correct on test graphs |

**Total: ~12 person-days**

---

### Module 7: Planning Sandbox

| Item | Detail |
|------|--------|
| **Owner** | Person D (API & dashboard), with surrogate support from Person B |
| **Dependencies** | Module 3 (surrogate), Module 5 (road risk) |
| **Tools** | numpy, rasterio, FastAPI |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| P1 | Terrain edit operators: add drain (lower cells), raise road | 2 pd | Functions that modify DEM array, produce new input tensor |
| P2 | Surrogate re-run on edited terrain | 1 pd | Fast inference, produces new depth maps |
| P3 | Diff view: before vs after depth, risk changes | 1.5 pd | Side-by-side or delta map |
| P4 | Validation flag: compare surrogate edit result vs solver | 1 pd | Run solver on same edit, report agreement |
| P5 | Synthetic terrain-edit training data | 2 pd | Generate ~20 edit scenarios solved with LISFLOOD-FP |

**Total: ~7.5 person-days**

**Risks**: Terrain edits may be out-of-distribution for the surrogate. Mitigation: include synthetic edit scenarios in training (task P5), and always flag sandbox results as "indicative — verify with solver."

---

### Module 8: Service & Dashboard

| Item | Detail |
|------|--------|
| **Owner** | Person D (API & dashboard) |
| **Dependencies** | Modules 4–7 for full features; can start API skeleton early |
| **Tools** | FastAPI, uvicorn, React, MapLibre GL JS, deck.gl |

**Tasks:**

| # | Task | Effort | Acceptance Criteria |
|---|------|--------|---------------------|
| W1 | FastAPI skeleton with health check | 1 pd | `/health` returns 200 |
| W2 | Forecast ingestion scheduler (Open-Meteo) | 2 pd | Cron job fetches hourly forecast, stores as config |
| W3 | `/api/forecast` endpoint (run surrogate) | 2 pd | Accepts rainfall, returns depth grid time series |
| W4 | `/api/risk` endpoint (road danger scores) | 1.5 pd | Returns GeoJSON with per-segment scores |
| W5 | `/api/routing` endpoint (flood-aware route) | 1.5 pd | Accepts origin/dest, returns safe route GeoJSON |
| W6 | `/api/isolation` endpoint | 1 pd | Returns isolated facilities list |
| W7 | `/api/planning` endpoint (what-if) | 1.5 pd | Accepts terrain edits, returns diff results |
| W8 | React app scaffold with MapLibre | 2 pd | Map centered on study area, tile layer |
| W9 | Time slider + depth heatmap layer | 2 pd | Scrub through time steps, depth shown as color |
| W10 | Road passability layer (color-coded) | 1.5 pd | Roads colored by danger score |
| W11 | Isochrone visualization | 1.5 pd | Reachability polygons on map |
| W12 | Explanation panel (confidence, alerts) | 1 pd | Shows uncertainty info, risk summary |
| W13 | What-if mode (draw edits on map) | 2 pd | Click to add drain/raise road, see updated results |
| W14 | Alert system (threshold-based notifications) | 1 pd | Pop-up when depth > threshold on key roads |
| W15 | Docker Compose for full stack | 1 pd | `docker compose up` runs API + DB + dashboard |

**Total: ~21.5 person-days**

---

## 6. Scenario Design

### Latin Hypercube Sampling Parameters

| Parameter | Range | Distribution | Unit |
|-----------|-------|-------------|------|
| Peak intensity | 10 – 150 | Log-uniform | mm/hr |
| Storm duration | 1 – 24 | Uniform | hours |
| Total depth | 20 – 500 | Log-uniform | mm |
| Temporal pattern | Chicago / Alternating Block / Uniform / Front-loaded | Categorical (4) | — |
| Spatial pattern | Uniform / NW-SE gradient / NE-SW gradient / Centre-heavy | Categorical (4) | — |
| Manning's n scaling | 0.8 – 1.2 | Uniform | multiplier |
| Infiltration scaling | 0.5 – 1.5 | Uniform | multiplier |

### Scenario Tiers

| Tier | Count | Purpose | Solver Grid | Est. Time/Run | Total Time |
|------|-------|---------|------------|---------------|------------|
| **Tier 0** (Tiny) | 5 | Vertical slice, debugging | 50×50 (1.5 km²) | ~1 min | 5 min |
| **Tier 1** (Quick) | 50 | Fast surrogate iteration | 167×167 (5×5 km) | ~10 min | ~8 hr |
| **Tier 2** (Full) | 150 | Production training | 167×167 | ~20 min | ~50 hr |
| **Tier 3** (Extreme) | 20 | Extrapolation test | 167×167 | ~20 min | ~7 hr |
| **Tier E** (Edits) | 20 | Terrain-edit sandbox training | 167×167 | ~20 min | ~7 hr |
| **Held-out** | 50 | Validation + conformal calibration | 167×167 | ~20 min | ~17 hr |

> [!NOTE]
> Run times are estimates. Benchmark with 1 real scenario first (Task S5) and adjust counts. 
> Total estimated solver compute: ~90 hours over 2–3 weeks (parallelise across CPU cores).

### Data Splits

**Split by scenario, never by time step.**

| Split | Scenarios | Purpose |
|-------|-----------|---------|
| Train | 160 (Tier 1 + 2 + E) | Model training |
| Val | 20 (from Tier 2) | Hyperparameter selection |
| Calibration | 25 (held-out) | Conformal calibration |
| Test | 25 (held-out) | Final metrics |
| Extrapolation | 20 (Tier 3) | Out-of-distribution testing |

---

## 7. Solver Run Management

### Templating

```python
# src/simulation/templater.py
def generate_par(scenario: ScenarioConfig, paths: PathConfig) -> str:
    """Generate a LISFLOOD-FP .par file from scenario config.
    
    Uses verified parameter names from LISFLOOD-FP 8.x source (pars.cpp).
    """
    lines = [
        f"DEMfile              {paths.dem_asc}",
        f"dynamicrainfile      {paths.rain_nc}",
        f"resroot              {scenario.id}",
        f"dirroot              results/{scenario.id}",
        f"sim_time             {scenario.duration_seconds}",
        f"initial_tstep        0.5",
        f"massint              {scenario.save_interval}",
        f"saveint              {scenario.save_interval}",
        f"manningfile          {paths.manning_asc}",
        f"infiltration         {scenario.infiltration_rate}",
        f"acceleration",          # ACC solver
        f"depththresh          0.01",
        f"netcdf_out",            # NetCDF output
        f"qoutput",               # Discharge maps
    ]
    return "\n".join(lines) + "\n"
```

### Parallel Runner

- Python `multiprocessing.Pool` with `max_workers = CPU_cores - 2`
- Each worker: write .par, call `subprocess.run(lisflood_bin, par_file)`, check exit code
- **Resume support**: check if `results/{scenario_id}/` has expected number of output files; skip if complete
- **Logging**: per-scenario log file + master CSV with scenario_id, status, wall_time, peak_memory
- **Crash handling**: catch non-zero exit codes, log error, continue with next scenario

### Output Parsing

```python
# src/simulation/parser.py
def parse_scenario_outputs(result_dir: Path, nrows: int, ncols: int, n_steps: int) -> np.ndarray:
    """Parse LISFLOOD-FP output files into a (T, H, W) depth tensor.
    
    Reads {resroot}-{NNNN}.wd files (ESRI ASCII or NetCDF).
    Returns: np.float32 array of shape (n_steps, nrows, ncols).
    """
```

### Storage Estimate

| Item | Per Scenario | 200 Scenarios |
|------|-------------|--------------|
| Input (DEM + rain NetCDF) | ~5 MB | ~1 GB |
| Solver output (96 steps × 5 vars × ASC) | ~50 MB | ~10 GB |
| Parsed training tensor (depth only, float32) | ~10 MB | ~2 GB |
| **Total** | ~65 MB | **~13 GB** |

Fits comfortably in the 950 GB available.

---

## 8. Surrogate Specifics

### Input Tensor

| Channel | Description | Shape per sample |
|---------|-------------|-----------------|
| 0 | DEM (elevation, m) | (1, H, W) |
| 1 | Manning's n grid | (1, H, W) |
| 2 | Infiltration rate grid (mm/hr) | (1, H, W) |
| 3–(3+T-1) | Rainfall accumulated per step (mm) | (T, H, W) |

**Total input channels**: 3 + T (e.g., 3 + 96 = 99 channels if passing full rainfall at once).

**Alternative (autoregressive)**: Input = (DEM, n, infil, rain_t, depth_{t-1}) → predict depth_t. Channels = 5. Rolled out T times.

> [!TIP]
> Start with the autoregressive approach (5 channels, predict one step). It uses less memory and is simpler to implement. Switch to full-sequence if quality is poor.

### Output Tensor

| Channel | Description | Shape |
|---------|-------------|-------|
| 0 | Water depth (m) | (1, H, W) per step |

### Architectures

#### U-Net Baseline
- Encoder: 4 downsampling blocks (Conv2d → BatchNorm → ReLU → MaxPool)
- Bottleneck: 2 conv blocks
- Decoder: 4 upsampling blocks with skip connections
- Final: Conv2d(1) → ReLU (depth ≥ 0)
- Parameters: ~7M (fits in 8 GB VRAM with batch size 8–16)

#### Fourier Neural Operator (FNO)
- 4 Fourier layers with 32 modes (adjustable)
- Spectral convolution in frequency domain
- Lifting layer: input channels → hidden dim (64)
- Projection layer: hidden dim → 1 (depth)
- Parameters: ~5M
- **Advantage**: Resolution-invariant, global receptive field

### Loss Function

```python
def surrogate_loss(pred_depth, true_depth, rain_rate, infil_rate, dt, dx, 
                   alpha_data=1.0, alpha_mass=0.1):
    """Physics-informed loss = data loss + mass-balance penalty.
    
    Data loss: MSE(pred, true) or Huber loss
    Mass balance: |ΔV_water - (rain - infiltration - outflow) × dt × dx²|
    """
    data_loss = F.mse_loss(pred_depth, true_depth)
    
    # Mass balance: volume change should equal net input
    dV = (pred_depth.sum(dim=(-2,-1)) - true_depth_prev.sum(dim=(-2,-1))) * dx**2
    rain_vol = rain_rate.sum(dim=(-2,-1)) * dt * dx**2 / (1000 * 3600)  # mm/hr → m/s → m³
    infil_vol = infil_rate.sum(dim=(-2,-1)) * dt * dx**2 / (1000 * 3600)
    mass_imbalance = torch.abs(dV - (rain_vol - infil_vol))
    mass_loss = mass_imbalance.mean()
    
    return alpha_data * data_loss + alpha_mass * mass_loss
```

### Training Schedule

| Phase | Epochs | LR | Data | Purpose |
|-------|--------|----|------|---------|
| Quick iteration | 50 | 1e-3 | Tier 1 (50 scenarios) | Verify pipeline works |
| Full training | 200 | 1e-3 → 1e-5 (cosine) | Tier 1+2 (200 scenarios) | Production model |
| Fine-tuning | 50 | 1e-5 | + Tier E (edits) | Sandbox capability |

**Training settings**: Adam optimizer, batch size 8 (adjust for VRAM), mixed precision (fp16), seed=42.

### Baselines for Ablation

| Baseline | Description |
|----------|-------------|
| **Persistence** | Predict depth_t = depth_{t-1} (no change) |
| **Linear interpolation** | Linearly interpolate between start (0) and peak depth |
| **U-Net (no physics loss)** | Data loss only, α_mass = 0 |
| **FNO (no physics loss)** | Data loss only |
| **MC-dropout** | Single model with dropout at inference |

---

## 9. Validation Plan

### Solver-vs-Surrogate Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **RMSE** | Root mean square error of depth (m) | < 0.10 m |
| **MAE** | Mean absolute error of depth (m) | < 0.05 m |
| **NSE** | Nash-Sutcliffe Efficiency | > 0.90 |
| **Peak depth error** | |max(pred) - max(true)| per cell | < 0.15 m |
| **CSI@0.1m** | Critical Success Index at 10 cm depth | > 0.80 |
| **CSI@0.3m** | Critical Success Index at 30 cm depth | > 0.75 |
| **CSI@0.5m** | Critical Success Index at 50 cm depth | > 0.70 |
| **Mass-balance error** | |total_pred_volume - total_true_volume| / total_true_volume | < 5% |
| **Speed-up** | Solver time / surrogate inference time | > 100× |

> [!WARNING]
> These are aspirational targets, not guarantees. All numbers will be measured, not claimed.

### Uncertainty Quality Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Reliability diagram** | Predicted coverage vs actual coverage | Diagonal (calibrated) |
| **CRPS** | Continuous Ranked Probability Score | Lower is better (compare to baseline) |
| **Brier score** | At depth thresholds (0.1, 0.3, 0.5 m) | Lower is better |
| **Interval coverage** | % of true values within 90% PI | ≥ 90% (by conformal guarantee) |
| **Interval width** | Average width of prediction intervals | Narrower is better |

### Generalisation Tests

| Test | Method |
|------|--------|
| **Spatial** | Train on one sub-area, test on adjacent (if area large enough) |
| **Intensity** | Train on return periods ≤ 25-yr, test on 50-yr and 100-yr |
| **Duration** | Train on 1–12 hr storms, test on 18–24 hr |
| **Terrain edit** | Train without edits, test on edit scenarios |

### Historical Event Hindcast

- Use August 2018 Kerala rainfall (from GPM IMERG)
- Run surrogate on observed rainfall as input
- Compare predicted flood extent with any available observations
- **Caveat**: 2018 floods were partly river-driven; focus on urban ponding areas

### Road-Level Metrics

| Metric | Description |
|--------|-------------|
| **Segment classification accuracy** | Is the segment correctly classified as passable/impassable? |
| **Route optimality** | Flood-aware route length vs dry-condition shortest path |
| **Isolation detection** | Correctly identifies isolated facilities |

---

## 10. Road Risk Module

### Depth Sampling Along Segments

For each road segment (OSM edge as LineString):
1. Sample points every 10 m along the segment (or at vertices)
2. For each sample point, extract depth from the raster grid (bilinear interpolation)
3. Compute segment-level statistics: `max_depth`, `mean_depth`, `p95_depth`

### Danger Score Definition

```python
def danger_score(max_depth: float, mean_depth: float, confidence: float) -> float:
    """Compute danger score ∈ [0, 1] for a road segment.
    
    Args:
        max_depth: Maximum depth along segment (m)
        mean_depth: Mean depth along segment (m)
        confidence: Model confidence (0=low, 1=high)
    
    Returns:
        Score where 0=safe, 1=extremely dangerous
    """
    # Base score from depth (sigmoid-like, configured via YAML)
    base = 1.0 - math.exp(-3.0 * max_depth)  # ~0.5 at 0.23m, ~0.95 at 1m
    
    # Penalty for low confidence: inflate danger score
    conf_penalty = (1.0 - confidence) * 0.2
    
    return min(1.0, base + conf_penalty)
```

### Vehicle-Class Thresholds

From `config/vehicle_thresholds.yaml`:

```yaml
vehicle_classes:
  sedan:
    name: "Sedan / Hatchback"
    max_safe_depth_m: 0.15      # 15 cm — engine intake, floorboard
    max_passable_depth_m: 0.25  # 25 cm — absolute limit
    speed_reduction:             # depth → speed multiplier
      0.05: 0.8
      0.10: 0.5
      0.15: 0.2
      0.20: 0.0
  suv:
    name: "SUV / Crossover"
    max_safe_depth_m: 0.30
    max_passable_depth_m: 0.45
    speed_reduction:
      0.10: 0.8
      0.20: 0.5
      0.30: 0.2
      0.40: 0.0
  truck:
    name: "Truck / Heavy Vehicle"
    max_safe_depth_m: 0.45
    max_passable_depth_m: 0.60
    speed_reduction:
      0.15: 0.8
      0.30: 0.5
      0.45: 0.2
      0.55: 0.0
  emergency:
    name: "Emergency Vehicle"
    max_safe_depth_m: 0.50
    max_passable_depth_m: 0.70
    speed_reduction:
      0.20: 0.9
      0.40: 0.6
      0.50: 0.3
      0.60: 0.0
  auto_rickshaw:
    name: "Auto-Rickshaw"       # Common in Kerala
    max_safe_depth_m: 0.10
    max_passable_depth_m: 0.20
    speed_reduction:
      0.05: 0.7
      0.10: 0.3
      0.15: 0.0
```

> [!NOTE]
> Thresholds are from transport engineering literature (depth-disruption relations). They are **conservative estimates** for standing water; flowing water is more dangerous. The config file makes them easy to adjust.

### Cautious Rule for Low-Confidence Segments

When the uncertainty module flags a segment as low-confidence:
- Use the **upper bound** of the confidence interval for depth
- If upper bound exceeds the vehicle's `max_passable_depth`, mark as impassable
- Add a visual flag (e.g., dashed line on map) indicating uncertainty

---

## 11. Emergency Access Module

### Graph Construction

```python
# src/emergency/graph.py
def build_road_graph(roads_gpkg: Path, crs: str = "EPSG:32643") -> nx.DiGraph:
    """Build a weighted directed graph from OSM road network.
    
    Edge attributes:
        - length_m: segment length in metres
        - speed_kph: free-flow speed from OSM maxspeed or road-class default
        - travel_time_s: length_m / (speed_kph / 3.6)
        - highway: road class (primary, secondary, residential, etc.)
        - geometry: LineString
        - segment_id: unique identifier
    
    Node attributes:
        - x, y: coordinates in CRS
    """
```

**Default speeds by road class** (Kerala context):

| Road Class | Default Speed (km/h) |
|-----------|---------------------|
| motorway | 80 |
| trunk | 60 |
| primary | 50 |
| secondary | 40 |
| tertiary | 30 |
| residential | 20 |
| service | 15 |

### Edge Weighting Under Flood

For each time step:
1. Get danger score and passability for each segment
2. **Remove** edges where `passable == False` for the query vehicle class
3. **Reweight** passable edges: `flood_time = travel_time / speed_multiplier(depth)`
4. Run routing on the modified graph

### Facility Extraction

From OSM tags:
- `amenity=hospital` → Hospitals
- `amenity=fire_station` → Fire stations
- `amenity=police` → Police stations
- `amenity=shelter` → Flood shelters
- `building=government` → Government buildings

### Isolation Detection

A facility is **isolated** if, on the flood-modified graph, there is no path from any external entry node (boundary of study area) to the facility node, for the given vehicle class.

```python
def detect_isolation(G_flood: nx.DiGraph, facilities: gpd.GeoDataFrame, 
                     entry_nodes: List[int]) -> pd.DataFrame:
    """Return isolation status for each facility at each time step."""
```

### Isochrone Computation

From each facility node, compute the set of nodes reachable within a time budget (e.g., 5, 10, 15 minutes) on the flood-modified graph. Convert to a convex hull polygon.

```python
def compute_isochrone(G_flood: nx.DiGraph, source_node: int,
                      time_budgets: List[float]) -> Dict[float, Polygon]:
    """Compute reachability polygons for given time budgets (seconds)."""
```

### Per-Time-Step Efficiency

- Pre-compute the full graph once
- For each time step, only update edges whose danger score changed
- Use incremental shortest-path updates if possible (or just re-run Dijkstra; it's fast on <10K nodes)

---

## 12. Planning Sandbox

### Terrain Edit Operators

| Operator | Description | Implementation |
|----------|-------------|----------------|
| **Add drain** | Lower elevation in a rectangular area by Δh | `dem[y1:y2, x1:x2] -= delta_h` |
| **Raise road** | Increase elevation along a road segment | Buffer road geometry → rasterize → add to DEM |
| **Add barrier** | Set high elevation along a line (wall/levee) | Rasterize line → set DEM cells to barrier height |
| **Clear blockage** | Reset cells to original DEM value | Copy original DEM values to edited cells |

### Workflow

1. User draws an edit on the map (or specifies via API)
2. Backend modifies the DEM tensor
3. Re-run the surrogate on modified DEM with the same rainfall
4. Compute new depth maps, road risk, isolation
5. Show diff: `Δdepth = depth_edited - depth_original`
6. Flag: "Sandbox result — verify with solver for critical decisions"

### Solver Verification

For important what-if results, run LISFLOOD-FP on the edited DEM to confirm the surrogate's prediction:
- API endpoint returns a `verification_status` field
- If solver confirms (error < threshold), mark as "verified"
- If not, show the solver result instead

---

## 13. Service & Dashboard

### API Endpoints

| Method | Endpoint | Input | Output | Module |
|--------|----------|-------|--------|--------|
| GET | `/api/health` | — | `{status: "ok"}` | Service |
| POST | `/api/forecast` | `{rainfall: [...], duration_hr: N}` | Depth grid time series (GeoJSON/COG) | Surrogate + Uncertainty |
| GET | `/api/risk/{time_step}` | `?vehicle_class=sedan` | Road segments with danger scores (GeoJSON) | Road Risk |
| POST | `/api/route` | `{origin: [x,y], dest: [x,y], vehicle: "sedan", time_step: N}` | Route GeoJSON + travel time | Emergency |
| GET | `/api/isolation/{time_step}` | `?vehicle_class=emergency` | Isolated facilities list | Emergency |
| GET | `/api/isochrone/{facility_id}/{time_step}` | `?budget_min=10&vehicle=emergency` | Isochrone polygon GeoJSON | Emergency |
| POST | `/api/planning/edit` | `{edits: [{type, geometry, params}]}` | Diff depth + risk changes | Planning |
| GET | `/api/alerts/{time_step}` | — | Active alerts (depth > threshold on key roads) | Service |

### Forecast Ingestion Job

```python
# src/service/scheduler.py — runs every hour
async def ingest_forecast():
    """Fetch latest rainfall forecast from Open-Meteo, run surrogate pipeline."""
    # 1. Call Open-Meteo API (free, no key)
    # URL: https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}
    #      &hourly=precipitation,rain&timezone=Asia/Kolkata
    # 2. Convert hourly forecast to rainfall input tensor
    # 3. Run surrogate ensemble
    # 4. Compute road risk + isolation
    # 5. Store results, update latest forecast cache
```

### Dashboard UI Views

| View | Description | Components |
|------|-------------|-----------|
| **Map View** | Base map with study area | MapLibre GL JS, vector tile basemap |
| **Time Slider** | Scrub through 96 time steps (15-min intervals) | Range input, play/pause button |
| **Depth Heatmap** | Flood depth overlay on map | Raster tile layer, blue color ramp |
| **Road Risk Layer** | Roads colored by danger score | Vector layer, green→yellow→red |
| **Passability Filter** | Toggle by vehicle class | Dropdown selector |
| **Isochrone Layer** | Reachability polygons from hospitals | Polygon layer, opacity by time budget |
| **Explanation Panel** | Confidence info, uncertainty bands | Side panel with charts |
| **What-If Mode** | Draw terrain edits, see impact | Drawing tools, diff overlay |
| **Alert Banner** | Critical road closures, isolated facilities | Top notification bar |

---

## 14. Week-by-Week Schedule

> Parameter: `TOTAL_WEEKS = 24` (adjust as needed).  
> Exam buffer: Weeks 12–13 (adjust per actual exam schedule).

```mermaid
flowchart LR
    W1["W1-2: Env + Data"] --> W3["W3-4: Solver Setup"]
    W3 --> W5["W5-6: Vertical Slice"]
    W5 --> W7["W7-9: Full Training"]
    W7 --> W10["W10-11: UQ + Risk"]
    W10 --> W12["W12-13: Exam Buffer"]
    W12 --> W14["W14-16: Routing + API"]
    W14 --> W17["W17-19: Dashboard"]
    W17 --> W20["W20-21: Integration"]
    W20 --> W22["W22-23: Polish"]
    W22 --> W24["W24: Submission"]
```

| Week | Dates (approx) | Focus | Milestone | Person A (Data/Solver) | Person B (Surrogate/UQ) | Person C (Risk/Routing) | Person D (API/Dashboard) |
|------|----------------|-------|-----------|----------------------|------------------------|------------------------|-------------------------|
| **1** | Nov 17–23 | **Env setup + Git** | Repo initialized, env passing | Install deps, init git/DVC | Install PyTorch, verify GPU | Install geo stack | Install FastAPI, React tools |
| **2** | Nov 24–30 | **Data download** | Raw data acquired | D1–D6: download DEM, WorldCover, rainfall | Study U-Net/FNO papers | Study routing algorithms | Study MapLibre, dashboard design |
| **3** | Dec 1–7 | **Data processing** | Common grid aligned | D7–D10: align grids, extract roads | M1: build Dataset class | R1: depth sampling prototype | W1: FastAPI skeleton |
| **4** | Dec 8–14 | **Solver setup** | First real scenario runs | S1–S2: .par templater + rain NetCDF | M2: U-Net implementation | E1: graph construction | W8: React scaffold + MapLibre |
| **5** | Dec 15–21 | **Vertical slice (1/2)** | Tiny area, 5 scenarios | S3: parallel runner, S6 (5 runs) | M3–M4: loss function, train on 5 | R2–R3: danger score + passability | W9: time slider prototype |
| **6** | Dec 22–28 | **🏁 Vertical slice done** | **M1: End-to-end demo** | S4: output parser | Rough surrogate on tiny data | E2: edge removal | W3: forecast endpoint (stub) |
| — | Dec 29–Jan 4 | *Holiday buffer* | — | — | — | — | — |
| **7** | Jan 5–11 | **Tier 1 scenarios** | 50 scenarios complete | S6: generate + run Tier 1 | M4: retrain on Tier 1 | R4: cautious rule | W2: forecast ingestion |
| **8** | Jan 12–18 | **Tier 2 start** | Solver running 24/7 | S7: generate Tier 2, start runs | M5: FNO implementation | E3–E4: isolation + routing | W4–W5: risk + routing endpoints |
| **9** | Jan 19–25 | **Tier 2 running** | Scenarios accumulating | S7: continue runs, monitor | M5: FNO training | E5: isochrones | W6: isolation endpoint |
| **10** | Jan 26–Feb 1 | **Training complete** | Surrogate trained | S7: complete, S9: storage audit | M7: full training, M8: sweep | E6: per-time-step updates | W10: road risk layer |
| **11** | Feb 2–8 | **UQ + Road Risk** | **M2: Surrogate+UQ working** | S8: Tier 3 extreme scenarios | U1–U2: ensemble + conformal | R5–R6: full pipeline + tests | W11: isochrone viz |
| **12–13** | Feb 9–22 | **Exam buffer** | Minimal work | — | — | — | — |
| **14** | Feb 23–Mar 1 | **Integration (1)** | Modules connected | P5: edit scenarios for solver | U3–U5: MC-dropout, metrics | E7: integration tests | W7: planning endpoint |
| **15** | Mar 2–8 | **Integration (2)** | Full pipeline runs | Solver verification runs | U6: confidence flags | Full risk → routing pipeline | W12: explanation panel |
| **16** | Mar 9–15 | **Validation** | **M3: Validation complete** | Historical hindcast runs | M9–M10: speed-up, ablation | Road-level metrics | W13: what-if mode |
| **17** | Mar 16–22 | **Dashboard sprint (1)** | Dashboard MVP | Data cleanup, documentation | Validation report | Routing improvements | W14: alerts |
| **18** | Mar 23–29 | **Dashboard sprint (2)** | Dashboard feature-complete | P5: more edit scenarios | Uncertainty viz | Isochrone improvements | Full dashboard |
| **19** | Mar 30–Apr 5 | **Planning sandbox** | **M4: Sandbox working** | P4: solver verification | P1–P3: edit operators, diff | Sandbox risk updates | W15: Docker compose |
| **20** | Apr 6–12 | **Full integration** | Everything connected | End-to-end testing | End-to-end testing | End-to-end testing | End-to-end testing |
| **21** | Apr 13–19 | **Testing + fixing** | Bug-free pipeline | Edge case testing | Edge case testing | Edge case testing | UI polish |
| **22** | Apr 20–26 | **Documentation** | Report draft complete | Write data/solver chapters | Write surrogate/UQ chapters | Write risk/routing chapters | Write service/dashboard chapters |
| **23** | Apr 27–May 3 | **Polish** | Demo ready | Final results tables | Final results tables | Final results tables | Demo recording |
| **24** | May 4–10 | **🎓 Submission** | **Phase II complete** | Submission | Submission | Submission | Submission |

### Key Milestones

| Milestone | Week | Description | Go/No-Go Criteria |
|-----------|------|-------------|-------------------|
| **M1** | 6 | Vertical slice | Tiny area → solver → rough surrogate → danger scores → map |
| **M2** | 11 | Surrogate + UQ | Full-area surrogate with ensemble + conformal calibration |
| **M3** | 16 | Validation | All metrics computed, historical hindcast done |
| **M4** | 19 | Sandbox | Edit terrain → re-run surrogate → see risk changes |
| **M5** | 24 | Submission | Report, demo, code, all artifacts |

---

## 15. Team Work Split

| Person | Primary Modules | Secondary / Support | Skills to Build |
|--------|----------------|--------------------|--------------------|
| **A** | Data (Mod 1), Simulation (Mod 2) | Planning sandbox solver runs | LISFLOOD-FP, geospatial, DVC |
| **B** | Surrogate (Mod 3), Uncertainty (Mod 4) | Planning sandbox edit operators | PyTorch, MLflow, statistics |
| **C** | Road Risk (Mod 5), Emergency Access (Mod 6) | Data contracts, testing | NetworkX, graph algorithms, GIS |
| **D** | Service (Mod 8), Dashboard, Planning (Mod 7) | API for all modules, Docker | FastAPI, React, MapLibre, DevOps |

### Collaboration Points

- **A↔B**: Data format handoff (training tensors), solver output quality
- **B↔C**: Depth + uncertainty grids → road risk pipeline
- **C↔D**: Risk/routing results → API endpoints → dashboard layers
- **A↔D**: Data downloads → forecast ingestion pipeline
- **All**: Weekly 30-min sync, shared Kanban board (GitHub Projects)

---

## 16. Risk Register

| # | Risk | Likelihood | Impact | Mitigation |
|---|------|-----------|--------|------------|
| **R1** | LISFLOOD-FP unstable on real terrain (CFL violations, crashes) | Medium | High | Start with small area + coarse grid. Test ACC → fall back to FV1. Use `depththresh=0.01`, small `initial_tstep`. |
| **R2** | 8 GB VRAM insufficient for FNO training | Medium | Medium | Mixed precision (fp16), gradient accumulation, reduce model size. Fall back to U-Net if FNO too large. Use Colab/Kaggle for big runs. |
| **R3** | Surrogate does not generalise to extreme events | High | High | Include Tier 3 extreme scenarios in training. Physics loss provides regularisation. Report failure honestly — it's a research finding. |
| **R4** | 200 scenarios insufficient for good surrogate | Medium | High | Start with 50 (Tier 1), measure quality, add more if needed. Each extra scenario costs ~20 min solver time. |
| **R5** | Solver runs take longer than estimated (~90 hrs total) | Medium | Medium | Run overnight and weekends. Parallelise across cores. Reduce grid size or scenario count if needed. |
| **R6** | No good pluvial-only flood event with observations for validation | High | Medium | Use solver output as ground truth for surrogate. Hindcast 2018 event qualitatively. Acknowledge limitation in report. |
| **R7** | Team member unavailable (illness, exams) | Medium | Medium | 2-week buffer in schedule. Cross-training via code reviews. Modular design limits blast radius. |
| **R8** | FABDEM vertical error (~2 m) rivals flood depths in flat areas | Medium | Medium | Study area selection criterion: "some terrain relief." For flat areas, acknowledge DEM-induced error in uncertainty budget. |
| **R9** | Open-Meteo API changes or becomes unavailable | Low | Low | Stub the forecast ingestion. Any HTTP forecast API can replace it. |
| **R10** | Integration between 8 modules is harder than expected | High | Medium | Vertical slice (M1) forces early integration. Data contracts defined upfront. Weekly sync. |

---

## 17. Definition of Done & MVP vs Stretch

### Definition of Done for Phase II

Phase II is **done** when:
1. ✅ LISFLOOD-FP runs reproducibly on the study area with LHS-sampled rainfall scenarios
2. ✅ A trained neural surrogate (U-Net or FNO) predicts depth maps with measured metrics
3. ✅ An uncertainty quantification layer provides calibrated prediction intervals
4. ✅ Road danger scores and vehicle passability are computed from depth predictions
5. ✅ Emergency access analysis (isolation, routing, isochrones) works on the flood-modified graph
6. ✅ A planning sandbox lets users edit terrain and see the impact
7. ✅ A FastAPI service exposes all analyses via REST endpoints
8. ✅ A React dashboard visualises results on a map with a time slider
9. ✅ All metrics are computed and reported (not claimed)
10. ✅ Code is version-controlled, documented, and reproducible (DVC + MLflow)

### MVP (Minimum Viable) — Priority 1

Must have for a passing grade:

| Feature | Module | Status by Week 6 | Status by Week 24 |
|---------|--------|-------------------|-------------------|
| Solver pipeline (templates, runner, parser) | Simulation | ✅ 5 scenarios | ✅ 200+ scenarios |
| U-Net surrogate | Surrogate | ✅ Rough | ✅ Trained + validated |
| Deep ensemble | Uncertainty | — | ✅ K=5 |
| Road danger scores | Road Risk | ✅ Basic | ✅ Full pipeline |
| Flood-aware routing | Emergency | — | ✅ Working |
| Facility isolation | Emergency | — | ✅ Working |
| REST API | Service | ✅ Stub | ✅ All endpoints |
| Map with depth overlay | Dashboard | ✅ Prototype | ✅ Full UI |
| Validation metrics table | — | — | ✅ Computed |

### Stretch Goals — Priority 2–4

| Priority | Feature | Description |
|----------|---------|-------------|
| **P2** | FNO architecture | Fourier Neural Operator (better generalisation) |
| **P2** | Split-conformal calibration | Guaranteed coverage prediction intervals |
| **P2** | Isochrones | Reachability polygons from facilities |
| **P2** | What-if sandbox | Terrain edits, re-run, diff view |
| **P3** | Historical hindcast | 2018 Kerala event validation |
| **P3** | MC-dropout ablation | Comparison with ensemble approach |
| **P3** | CUDA LISFLOOD-FP build | GPU-accelerated solver runs |
| **P3** | Docker deployment | Full-stack containerisation |
| **P4** | Redis caching | Cache frequent API responses |
| **P4** | Tile server | Vector/raster tile serving for large areas |
| **P4** | Multi-city support | Run pipeline on a second study area (Kochi) |
| **P4** | Real-time sensor ingestion | Out of scope for Phase II, but architecture supports it |

### What to Cut If Time Runs Out

In priority order of what to **keep** (cut from the bottom up):

1. 🟢 **Keep**: Solver pipeline + U-Net surrogate + road risk + basic map → This IS the project
2. 🟢 **Keep**: Deep ensemble + routing + isolation → Core differentiators
3. 🟡 **Trim**: FNO → Mention as future work, U-Net is sufficient
4. 🟡 **Trim**: Conformal calibration → Report ensemble std instead
5. 🟡 **Trim**: Planning sandbox → Describe architecture, show 1 example
6. 🟠 **Stub**: Dashboard polish → Basic map works, skip fancy UI
7. 🟠 **Stub**: Docker → Document manual deployment instead
8. 🔴 **Drop**: Redis, tile server, multi-city → Explicitly future work

---

## Appendix A: Data Source Reference

| Source | URL | Format | Resolution | Registration |
|--------|-----|--------|-----------|-------------|
| **FABDEM** | `doi:10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn` (Univ. Bristol) | GeoTIFF | 30 m | None |
| **Copernicus DEM GLO-30** | `https://dataspace.copernicus.eu` or OpenTopography | GeoTIFF | 30 m | Free CDSE account |
| **ESA WorldCover v200** | `s3://esa-worldcover/v200/2021/map` (AWS, no sign) | COG | 10 m | None |
| **GPM IMERG Final** | `https://disc.gsfc.nasa.gov` (GES DISC) | HDF5/NetCDF | 0.1°/30min | NASA EarthData (free) |
| **ERA5** | `https://cds.climate.copernicus.eu` | NetCDF | 0.25°/1hr | CDS account (free) |
| **Open-Meteo** | `https://api.open-meteo.com/v1/forecast` | JSON | ~1km/1hr | None |
| **OSM** | `https://download.geofabrik.de/asia/india.html` | PBF/GPKG | Vector | None |
| **CWC Kerala 2018 Report** | Central Water Commission, India | PDF | Station data | None |

## Appendix B: LISFLOOD-FP Quick Reference

**Binary**: `software/LISFLOOD-FP/build-cpu/lisflood`  
**Version**: 8.1.0 (double), compiled with `_NETCDF=1, _NUMERIC_MODE=1, _ONLY_RECT=1`  
**Run**: `lisflood <par_file>`  
**Key test**: `cd simulations/T025_Rain && ../../software/LISFLOOD-FP/build-cpu/lisflood rain_flat.par`

**Solver selection** (mutually exclusive keywords in .par):
- `acceleration` — ACC (local inertial), best for mild terrain, required for sub-grid channels
- `fv1` — FV1 (full shallow water), better for steep terrain, supports GPU

**Rainfall input**:
- `rainfall <file>` — spatially uniform, time-varying (ASCII time-series, mm/hr)
- `dynamicrainfile <file.nc>` — spatially+temporally varying (NetCDF, accumulated mm per dt)

**Output**: `{dirroot}/{resroot}-{NNNN}.wd` (depth), `.elev`, `.Qx`, `.Qy` (ESRI ASCII or NetCDF)

---

*End of Implementation Plan*
