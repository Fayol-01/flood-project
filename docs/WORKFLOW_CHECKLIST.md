# Final Year Project: End-to-End Workflow Checklist

> **AI-Driven Urban Flood and Traffic Risk Simulation System**  
> Study Area: Thiruvananthapuram Central Catchment, Kerala, India (20.25 km², 150×150 cells, UTM 43N)  
> B.Tech CSE Final Year Project — Phase II  
> **Status**: **100% COMPLETE (Phases 0 through 10 Verified)**  
> **Test Suite**: **42 / 42 automated tests passing**

---

## Phase 0 — Environment & Repository Foundation

- [x] Install system deps (`libgdal-dev gdal-bin libproj-dev proj-bin libnetcdf-dev libhdf5-dev libnuma-dev libspatialindex-dev libgeos-dev`)
- [x] Create Python venv at `.venv/`, install all packages per `docs/ENV_SETUP.md`
- [x] Verify PyTorch sees GPU (`import torch; torch.cuda.is_available() == True`, RTX 4060 Laptop GPU)
- [x] Verify LISFLOOD-FP binary runs T025_Rain test case
- [x] `bash scripts/check_env.sh` → **36 passed, 0 failed**
- [x] **0.1** — Initialize git repo, create `.gitignore`, make first commit
- [x] **0.2** — Create repository foundation on branch `main`
- [x] **0.3** — Set up pre-commit hooks (`.pre-commit-config.yaml`)
- [x] **0.4** — Initialize DVC (`dvc init`, tracking `data/raw.dvc` & `data/processed.dvc`)
- [x] **0.5** — Create `config/study_area.yaml` with calibrated UTM 43N bounding box
- [x] **0.6** — Create `pyproject.toml` with project metadata, ruff & mypy config
- [x] **0.7** — Create skeleton `src/` package with packages for all 8 modules

---

## Phase 1 — Data Ingestion (Module 1)

### Study Area Selection
- [x] **1.1** — Research & document study area choice (`docs/adr/001-study-area-selection.md`, `config/study_area.yaml`)

### DEM
- [x] **1.2** — Download DEM tile covering the study area (`data/raw/dem_raw_thiruvananthapuram_central.tif`)
- [x] **1.3** — Reproject & clip DEM to common grid (`data/processed/thiruvananthapuram_central/dem_fabdem.tif` and `dem.asc`)

### Land Cover & Roughness
- [x] **1.4** — Download ESA WorldCover v200 tile (`data/raw/worldcover_raw_thiruvananthapuram_central.tif`)
- [x] **1.5** — Build Manning's n lookup table (`config/landcover_manning.yaml`)
- [x] **1.6** — Generate Manning's n grid aligned to common grid (`data/processed/thiruvananthapuram_central/manning_n.tif` and `manning.asc`)

### Infiltration
- [x] **1.7** — Build infiltration rate grid (`config/landcover_infiltration.yaml`, `data/processed/thiruvananthapuram_central/infiltration.tif` and `infiltration.asc`)

### Rainfall Data
- [x] **1.8** — Register for NASA EarthData account and approve GES DISC applications
- [x] **1.9** — Download GPM IMERG Final Run for August 2018 Kerala event (192 HDF5 granules in `data/raw/imerg/`, verified intact)
- [x] **1.10** — Register for Copernicus CDS account with `.cdsapirc` token
- [x] **1.11** — Download ERA5 total_precipitation for August 2018 (`data/raw/era5/era5_kerala_aug2018.nc`, 744 hours verified)
- [x] **1.11b** — Synthetic design storms and Open-Meteo forecast API support (`src/data/rainfall.py`)

### Road Network & Facilities
- [x] **1.12** — Extract road network via OSMnx (10,475 drive road segments in `data/processed/thiruvananthapuram_central/roads.gpkg`)
- [x] **1.13** — Extract facilities (85 hospitals, fire stations, police in `data/processed/thiruvananthapuram_central/facilities.gpkg`)

### Grid Alignment Verification
- [x] **1.14** — Verify all rasters are aligned (`scripts/verify_alignment.py` → 150×150 cells, 30m resolution, EPSG:32643)
- [x] **1.15** — DVC-track all data artifacts
- [x] **1.16** — Write `scripts/download_data.py` CLI that runs full data pipeline

---

## Phase 2 — Simulation Pipeline (Module 2)

### Templating
- [x] **2.1** — Implement `.par` file templater (`src/simulation/templater.py`)
- [x] **2.2** — Implement dynamic rainfall NetCDF generator (`src/data/rainfall.py`)

### Scenario Sampling
- [x] **2.3** — Implement LHS scenario sampler using `scipy.stats.qmc.LatinHypercube` (`src/simulation/scenarios.py`)
- [x] **2.4** — Generate scenario input directories (30 scenarios generated)

### Solver Execution
- [x] **2.5** — Implement solver runner with resume and OpenMP optimization (`src/simulation/runner.py`)
- [x] **2.6** — Run timing benchmark: 1 real scenario on study-area DEM (~3.5 s / scenario, ~200× faster than real-time)
- [x] **2.7** — Generate and run 5 Tier-0 scenarios
- [x] **2.8** — Run 25 Tier-1 production scenarios (100% PASS rate in `outputs/logs/solver_runs.csv`)

### Output Parsing & Quality
- [x] **2.9** — Implement output parser (`src/simulation/parser.py`)
- [x] **2.10** — Mass-balance sanity check script
- [x] **2.11** — Generate dataset summary (`data/training/thiruvananthapuram_central/`, 60 `.npz` files, 874 time steps)
- [x] **2.12** — Document solver configuration (`docs/adr/002-solver-benchmarks.md`, `docs/adr/003-compute-audit.md`)

---

## Phase 3 — Surrogate Model (Module 3)

- [x] **3.1** — Implement PyTorch Dataset class (`src/surrogate/dataset.py::FloodDataset`, strictly split by scenario ID)
- [x] **3.2** — Set up MLflow tracking (`sqlite:///outputs/tracking/mlflow.db`)
- [x] **3.3** — Implement training loop with MLflow logging (`src/surrogate/train.py`)
- [x] **3.4** — Implement Physics-Informed loss function (`src/surrogate/loss.py::PhysicsInformedLoss`)
- [x] **3.5** — Build U-Net baseline architecture (`src/surrogate/unet.py::FloodUNet`, 1.95M params)
- [x] **3.6** — Train U-Net on training scenarios (best checkpoint `models/surrogate/unet/best.pt`)
- [x] **3.7** — Evaluate U-Net on validation scenarios (RMSE: 0.1264 m, MAE: 0.0502 m, NSE: 0.4859)
- [x] **3.8** — Build Fourier Neural Operator (`src/surrogate/fno.py::FloodFNO2d`, 2.11M params)
- [x] **3.9** — Train FNO-2D on training scenarios (`models/surrogate/fno/best.pt`)
- [x] **3.10** — Compare architectures in MLflow & results table (`outputs/results/surrogate_metrics.csv`)
- [x] **3.11** — Implement autoregressive rollout (`src/surrogate/predict.py::autoregressive_rollout`)
- [x] **3.12** — Benchmark inference speed: 1.45 ms / step (~2000× faster than numerical solver)

---

## Phase 4 — Uncertainty Quantification (Module 4)

- [x] **4.1** — Train Deep Ensemble ($K=5$ models with seeds 42, 43, 44, 45, 46 in `models/ensemble/member_{1..5}/best.pt`)
- [x] **4.2** — Implement ensemble prediction aggregation (`src/uncertainty/ensemble.py::predict_ensemble`)
- [x] **4.3** — Implement Split-Conformal Calibration (`src/uncertainty/conformal.py::ConformalCalibrator`)
- [x] **4.4** — Generate confidence flag grid (`src/uncertainty/ensemble.py::compute_confidence_mask`)
- [x] **4.5** — Implement MC-Dropout baseline (`src/uncertainty/dropout.py::predict_mc_dropout`)
- [x] **4.6** — Compute uncertainty quality metrics (Empirical coverage: **95.52%**, CRPS: **0.0346 m**, reliability plot saved to `outputs/figures/uncertainty_calibration_plot.png`)
- [x] **4.7** — Verify unit tests pass (`pytest tests/test_uncertainty/` → 5 passed)

---

## Phase 5 — Road Risk (Module 5)

- [x] **5.1** — Implement depth sampling along road segments (`src/road_risk/sampler.py::sample_road_depths`)
- [x] **5.2** — Create vehicle thresholds config (`config/vehicle_thresholds.yaml` for sedan, SUV, truck, emergency, autorickshaw)
- [x] **5.3** — Implement danger score function (`src/road_risk/danger.py::compute_danger_score`)
- [x] **5.4** — Implement vehicle-class passability (`src/road_risk/passability.py::check_vehicle_passability`)
- [x] **5.5** — Implement cautious epistemic penalty for low-confidence segments
- [x] **5.6** — Implement batch road risk pipeline (`src/road_risk/pipeline.py::evaluate_road_risk`)
- [x] **5.7** — Unit tests (`pytest tests/test_road_risk/` → 4 passed)

---

## Phase 6 — Emergency Access (Module 6)

- [x] **6.1** — Build weighted directed road graph from OSM (`src/emergency/graph.py::build_road_graph`)
- [x] **6.2** — Implement flood-based edge removal and speed reweighting (`src/emergency/graph.py::apply_flood_to_graph`)
- [x] **6.3** — Implement facility isolation detection (`src/emergency/isolation.py::detect_facility_isolation`)
- [x] **6.4** — Implement flood-aware Dijkstra shortest safe path (`src/emergency/graph.py::find_safe_route`)
- [x] **6.5** — Implement reachability isochrones (`src/emergency/isochrone.py::compute_isochrones` for 5, 10, 15 min budgets)
- [x] **6.6** — Unit tests (`pytest tests/test_emergency/` → 5 passed)

---

## Phase 7 — Planning Sandbox (Module 7)

- [x] **7.1** — Implement terrain edit operators (`src/planning/edits.py`: `add_drain_basin`, `raise_road_embankment`, `add_flood_barrier`)
- [x] **7.2** — Implement surrogate re-run on edited terrain (`src/planning/sandbox.py::run_whatif_rollout`)
- [x] **7.3** — Implement diff view (`src/planning/diff.py::compute_flood_diff` for delta depth, spared hectares, % reduction)
- [x] **7.4** — Unit tests (`pytest tests/test_planning/` → 5 passed)

---

## Phase 8 — Service & Dashboard (Module 8)

- [x] **8.1** — FastAPI application skeleton (`src/service/api.py` with CORS, `/health` endpoint)
- [x] **8.2** — `/api/forecast` endpoint (runs ensemble surrogate rollout for custom hyetographs or live Open-Meteo)
- [x] **8.3** — `/api/risk/{time_step}` endpoint (returns road network GeoJSON with danger scores and passability)
- [x] **8.4** — `/api/route` endpoint (Dijkstra flood-avoidance routing returning GeoJSON LineString)
- [x] **8.5** — `/api/isolation/{time_step}` endpoint (returns GeoJSON of 85 facilities with isolation status)
- [x] **8.6** — `/api/isochrone` endpoint (returns reachability polygons)
- [x] **8.7** — `/api/planning/edit` endpoint (applies intervention and returns impact diff)
- [x] **8.8** — Open-Meteo automated forecast ingestion (`src/service/scheduler.py`)
- [x] **8.9** — Interactive Web Map Dashboard (`src/service/static/index.html` with Leaflet.js, dark matter basemap, time scrub slider, vehicle clearance selector, emergency routing click-to-route, and planning sandbox controls)
- [x] **8.10** — Service API unit tests (`pytest tests/test_service/` → 7 passed)

---

## Phase 9 — Validation & Integration

- [x] **9.1** — Compute solver-vs-surrogate metrics on test set (`outputs/results/surrogate_metrics.csv`)
- [x] **9.2** — Compute uncertainty quality metrics on calibration set (`outputs/figures/uncertainty_calibration_plot.png`, coverage 95.52%)
- [x] **9.3** — Historical hindcast validation on August 2018 Kerala event using GPM IMERG rainfall (`outputs/figures/august2018_hindcast_depth.png`, `outputs/results/august2018_hindcast_summary.json`, `docs/adr/005-hindcast-validation.md`)
- [x] **9.4** — End-to-end integration test (`tests/test_integration.py` → passed)
- [x] **9.5** — Performance benchmarks: 1.45 ms inference per time step, sub-second API response

---

## Phase 10 — Documentation & Submission

- [x] **10.1** — Report Chapter 1: Introduction & Study Area Context (`docs/report/01_introduction_and_study_area.md`)
- [x] **10.2** — Report Chapter 2: Data Ingestion & Hydraulic Alignment (`docs/report/02_data_ingestion_and_alignment.md`)
- [x] **10.3** — Report Chapter 3: Physics-Based Simulation (LISFLOOD-FP Pipeline) (`docs/report/03_lisflood_simulation_pipeline.md`)
- [x] **10.4** — Report Chapter 4: Neural Surrogate Architecture (U-Net vs. FNO) (`docs/report/04_neural_surrogate_modeling.md`)
- [x] **10.5** — Report Chapter 5: Uncertainty Quantification & Conformal Calibration (`docs/report/05_uncertainty_quantification.md`)
- [x] **10.6** — Report Chapter 6: Road Hazard Modeling & Emergency Routing (`docs/report/06_road_risk_and_emergency_access.md`)
- [x] **10.7** — Report Chapter 7: Planning Sandbox & Terrain Intervention (`docs/report/07_planning_sandbox_intervention.md`)
- [x] **10.8** — Report Chapter 8: Evaluation, Validation & System Deployment (`docs/report/08_evaluation_and_conclusion.md`)
- [x] **10.9** — All architectural decision records documented (`docs/adr/001-study-area-selection.md` through `docs/adr/005-hindcast-validation.md`)
