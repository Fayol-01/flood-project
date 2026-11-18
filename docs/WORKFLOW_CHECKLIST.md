# Workflow Checklist — Phase II Implementation

> **Pick up where the last person stopped.** Find the first unchecked box — that's your next task.  
> When you finish a task, check it off, commit the file, and push.  
> Each task states exactly what to do, what it produces, and how to verify it's done.
>
> **Convention**: `[x]` = done, `[ ]` = to do, `[~]` = in progress (add your name: `[~] @alice`)

---

## Phase 0 — Environment & Repository Foundation

> **Goal**: Everyone can clone, run the doctor, and get a green board.

- [x] Install system deps (`libgdal-dev gdal-bin libproj-dev proj-bin libnetcdf-dev libhdf5-dev libnuma-dev libspatialindex-dev libgeos-dev`)
- [x] Create Python venv at `.venv/`, install all packages per `docs/ENV_SETUP.md`
- [x] Verify PyTorch sees GPU (`import torch; torch.cuda.is_available() == True`)
- [x] Verify LISFLOOD-FP binary runs T025_Rain test case
- [x] `bash scripts/check_env.sh` → **36 passed, 0 failed**
- [ ] **0.1** — Initialize git repo, create `.gitignore`, make first commit
  - Run: `cd ~/flood-project && git init && git add -A && git commit -m "chore: initial commit"`
  - `.gitignore` must exclude: `.venv/`, `data/raw/`, `data/processed/`, `data/training/`, `models/`, `__pycache__/`, `*.pyc`, `outputs/`, `software/LISFLOOD-FP/build-*/`, `node_modules/`, `.env`
  - **Verify**: `git status` is clean
- [ ] **0.2** — Create remote repo (GitHub/GitLab), push, invite all 4 team members
  - **Verify**: All 4 can clone and run `bash scripts/check_env.sh`
- [ ] **0.3** — Set up pre-commit hooks
  - Create `.pre-commit-config.yaml` with ruff (lint+format) and mypy
  - Run: `pip install pre-commit && pre-commit install`
  - **Verify**: `pre-commit run --all-files` passes
- [ ] **0.4** — Initialize DVC
  - Run: `dvc init && git add .dvc .dvcignore && git commit -m "chore: init dvc"`
  - **Verify**: `dvc status` works
- [ ] **0.5** — Create `config/study_area.yaml` with placeholder bbox
  ```yaml
  study_area:
    name: "tvm_central"
    crs: "EPSG:32643"
    bbox: {xmin: 348000, ymin: 932000, xmax: 353000, ymax: 937000}
    cell_size: 30.0
    nodata: -9999.0
  ```
  - **Verify**: File exists, valid YAML
- [ ] **0.6** — Create `pyproject.toml` with project metadata, ruff & mypy config
  - **Verify**: `ruff check src/` and `mypy src/` run (even if `src/` is empty)
- [ ] **0.7** — Create skeleton `src/` package with empty `__init__.py` files for all 8 modules
  - Dirs: `src/{data,simulation,surrogate,uncertainty,road_risk,emergency,planning,service}/`
  - **Verify**: `python -c "import src"` works

---

## Phase 1 — Data Ingestion (Module 1)

> **Goal**: All raw data downloaded, reprojected, and aligned to a common grid.  
> **Owner**: Person A | **Depends on**: Phase 0

### Study Area Selection

- [ ] **1.1** — Research & document study area choice
  - Compare Thiruvananthapuram central vs Kochi core: terrain relief, flood history, OSM quality
  - Write findings in `docs/adr/001-study-area-selection.md`
  - Update `config/study_area.yaml` with the chosen bounding box
  - **Verify**: ADR exists, bbox is in UTM 43N meters, area is 5–15 km²

### DEM

- [ ] **1.2** — Download FABDEM tile(s) covering the study area
  - Source: `https://data.bris.ac.uk/data/dataset/25wfy0f9ukoge2gs7a5mqpq2j7`
  - Save to: `data/raw/fabdem/`
  - **Verify**: GeoTIFF file exists, `gdalinfo` shows WGS84 / ~30 m resolution
- [ ] **1.3** — Reproject & clip DEM to common grid
  - Reproject from EPSG:4326 → EPSG:32643, clip to bbox, resample to `cell_size`
  - Save to: `data/processed/{study_area}/dem_fabdem.tif`
  - Script: `src/data/preprocess.py::prepare_dem()`
  - **Verify**: `gdalinfo` shows correct CRS, bounds, resolution; no all-nodata rows

### Land Cover & Roughness

- [ ] **1.4** — Download ESA WorldCover v200 tile(s)
  - Source: AWS `s3://esa-worldcover/v200/2021/map` (no sign-up) or Zenodo
  - Save to: `data/raw/worldcover/`
  - **Verify**: GeoTIFF, 10 m resolution, covers study area
- [ ] **1.5** — Build Manning's n lookup table
  - Create `config/landcover_manning.yaml` mapping WorldCover class → Manning's n value
  - Example: `built_up: 0.015, tree_cover: 0.10, grassland: 0.035, water: 0.025, bare: 0.02`
  - Source values from published flood-modelling literature (cite in the file)
  - **Verify**: All 11 WorldCover classes have an n value
- [ ] **1.6** — Generate Manning's n grid aligned to common grid
  - Resample WorldCover to 30 m, reclassify using lookup table
  - Save to: `data/processed/{study_area}/manning_n.tif`
  - Script: `src/data/preprocess.py::prepare_manning()`
  - **Verify**: Same shape/CRS as DEM; values in range [0.01, 0.15]; visual check in QGIS or notebook

### Infiltration

- [ ] **1.7** — Build infiltration rate grid
  - Use WorldCover land-use as proxy (impervious=low infiltration, soil=higher)
  - Create `config/landcover_infiltration.yaml` mapping class → rate (mm/hr)
  - Save to: `data/processed/{study_area}/infiltration.tif`
  - **Verify**: Same shape/CRS as DEM; values in range [0, 20] mm/hr

### Rainfall Data

- [ ] **1.8** — Register for NASA EarthData account (free)
  - URL: `https://urs.earthdata.nasa.gov/`
  - **Verify**: Can log in
- [ ] **1.9** — Download GPM IMERG Final Run for August 2018 Kerala event
  - Use `earthaccess` Python package or manual GES DISC download
  - Period: 2018-08-01 to 2018-08-31, bbox covering Kerala
  - Save to: `data/raw/imerg/`
  - **Verify**: HDF5/NetCDF files exist, `precipitationCal` variable readable
- [ ] **1.10** — Register for Copernicus CDS account (free)
  - URL: `https://cds.climate.copernicus.eu/`
  - Configure `~/.cdsapirc` with your personal access token
  - **Verify**: `python -c "import cdsapi; c = cdsapi.Client()"` works
- [ ] **1.11** — Download ERA5 total_precipitation for August 2018
  - Use `cdsapi` Python package (see code example in `docs/ENV_SETUP.md`)
  - Save to: `data/raw/era5/`
  - **Verify**: NetCDF file, `tp` variable readable, hourly time steps

### Road Network & Facilities

- [ ] **1.12** — Extract road network via OSMnx
  - Script: `src/data/download.py::download_roads()`
  - `osmnx.graph_from_bbox()` or `graph_from_place()`, reproject to EPSG:32643
  - Save to: `data/processed/{study_area}/roads.gpkg`
  - **Verify**: GeoPackage has LineString geometries, columns include `highway`, `name`, `length`
- [ ] **1.13** — Extract facilities (hospitals, fire stations, shelters)
  - Script: `src/data/download.py::download_facilities()`
  - OSM tags: `amenity=hospital`, `amenity=fire_station`, `amenity=police`
  - Save to: `data/processed/{study_area}/facilities.gpkg`
  - **Verify**: GeoPackage has Point geometries with `amenity` column

### Grid Alignment Verification

- [ ] **1.14** — Verify all rasters are aligned
  - Write `scripts/verify_alignment.py`: check that DEM, manning_n, and infiltration have identical `transform`, `crs`, `shape`
  - **Verify**: Script prints "All aligned ✓" or lists mismatches
- [ ] **1.15** — DVC-track all data artifacts
  - `dvc add data/raw/fabdem data/raw/worldcover data/raw/imerg data/raw/era5`
  - `dvc add data/processed/{study_area}/`
  - Commit `.dvc` files to git
  - **Verify**: `dvc status` shows no changes
- [ ] **1.16** — Write `scripts/download_data.py` CLI that runs steps 1.2–1.13 for any config
  - Accepts `--config config/study_area.yaml`
  - **Verify**: Delete `data/processed/`, re-run script, all files regenerated

---

## Phase 2 — Simulation Pipeline (Module 2)

> **Goal**: Generate LISFLOOD-FP configs from code, run solver in batch, parse outputs.  
> **Owner**: Person A | **Depends on**: Phase 1 (DEM + Manning + infiltration ready)

### Templating

- [ ] **2.1** — Implement `.par` file templater
  - Script: `src/simulation/templater.py::generate_par(scenario_config, paths) -> str`
  - Uses verified LISFLOOD-FP parameter names (see Appendix B of IMPLEMENTATION_PLAN)
  - Must produce: `DEMfile`, `dynamicrainfile`, `resroot`, `dirroot`, `sim_time`, `initial_tstep`, `massint`, `saveint`, `manningfile`, `infiltration`, `acceleration`, `depththresh`, `netcdf_out`, `qoutput`
  - **Verify**: Generated .par matches format of `simulations/T025_Rain/rain_flat.par`; LISFLOOD-FP accepts it without errors
- [ ] **2.2** — Implement dynamic rainfall NetCDF generator
  - Script: `src/simulation/scenarios.py::generate_rain_netcdf(params, grid_spec) -> Path`
  - NetCDF structure: dims `(time, y, x)`, var `rainfall_depth` in accumulated mm per dt
  - `y` coords must be **descending** (top-to-bottom), origin must match DEM
  - **Verify**: `ncdump -h` shows correct structure; LISFLOOD-FP runs with the file without crashing

### Scenario Sampling

- [ ] **2.3** — Implement LHS scenario sampler using `scipy.stats.qmc.LatinHypercube`
  - Script: `src/simulation/scenarios.py::sample_scenarios(n, config) -> pd.DataFrame`
  - Parameters: peak_intensity, duration, total_depth, temporal_pattern, spatial_pattern, manning_scale, infiltration_scale
  - Save sample table to: `data/scenarios/scenario_params.parquet`
  - **Verify**: DataFrame has N rows, all values within configured bounds, good space coverage (scatter plots in a notebook)
- [ ] **2.4** — Generate scenario input directories
  - For each scenario: create dir, generate rain NetCDF, copy DEM, generate .par file
  - Script: `scripts/generate_scenarios.py` using classes from 2.1–2.3
  - Save to: `data/scenarios/{scenario_id}/`
  - **Verify**: Each dir has `.par`, `.nc`, DEM file; LISFLOOD-FP accepts .par

### Solver Runner

- [ ] **2.5** — Implement parallel solver runner with resume
  - Script: `src/simulation/runner.py::run_all(scenario_dirs, lisflood_bin, max_workers)`
  - Features: skip completed runs (check output count), log per-run time, catch crashes
  - Writes master log: `outputs/logs/solver_runs.csv` (scenario_id, status, wall_time, exit_code)
  - **Verify**: Run on 2–3 scenarios; CSV shows PASS; outputs exist
- [ ] **2.6** — Run timing benchmark: 1 real scenario on study-area DEM
  - Record: wall-clock time, peak memory, number of output files
  - Write results to: `docs/adr/002-solver-benchmarks.md`
  - **Verify**: ADR exists with measured numbers; use to plan Tier counts

### First Solver Batch (Tier 0: Tiny)

- [ ] **2.7** — Generate and run 5 Tier-0 scenarios (small area, quick check)
  - Use a 50×50 cell sub-grid or the existing 5×5 test grid
  - **Verify**: All 5 complete without errors; output files readable

### Output Parsing

- [ ] **2.8** — Implement solver output parser
  - Script: `src/simulation/parser.py::parse_scenario(result_dir, nrows, ncols) -> np.ndarray`
  - Reads `.wd` files (ESRI ASCII or NetCDF), assembles into `(T, H, W)` float32 array
  - **Verify**: Shape matches expected (n_timesteps, nrows, ncols); min depth ≥ 0; plot sample frame
- [ ] **2.9** — Implement full pipeline: scenarios → solver → training tensors
  - Script: `scripts/parse_outputs.py` — batch-converts all completed runs to `.npz`
  - Saves: `data/training/{study_area}/inputs_{scenario_id}.npz`, `targets_{scenario_id}.npz`
  - Input tensor channels: DEM, manning_n, infiltration (static) + rainfall per step
  - **Verify**: Load a `.npz`, check shapes and dtypes

### Production Solver Runs

- [ ] **2.10** — Generate Tier 1 scenarios (50 quick/full grid) and start running
  - **Verify**: scenario_params.parquet has 50 rows; first few runs complete
- [ ] **2.11** — Complete all Tier 1 runs, parse outputs
  - **Verify**: `solver_runs.csv` shows 50 PASS; all `.npz` files exist
- [ ] **2.12** — Generate Tier 2 scenarios (150 production) and start running
  - These run overnight/weekends across CPU cores
  - **Verify**: Runner handles resume correctly after interruptions
- [ ] **2.13** — Complete all Tier 2 runs, parse outputs
  - **Verify**: 150 scenario `.npz` files, total storage within estimate (~10–15 GB)
- [ ] **2.14** — Generate and run held-out scenarios (50 for val/calibration/test)
  - Different random seed for LHS; kept completely separate
  - **Verify**: 50 `.npz` files in `data/training/{study_area}/holdout/`
- [ ] **2.15** — Generate and run Tier 3 extreme scenarios (20, beyond training range)
  - Intensity and duration pushed 50–100% beyond Tier 2 max
  - **Verify**: 20 `.npz` files in `data/training/{study_area}/extreme/`
- [ ] **2.16** — Storage and compute audit
  - Document total disk usage, total solver CPU-hours, scenarios per tier
  - Write: `docs/adr/003-compute-audit.md`
  - **Verify**: ADR exists with real numbers

---

## Phase 3 — Surrogate Model (Module 3)

> **Goal**: Neural surrogate predicts depth maps, logged in MLflow.  
> **Owner**: Person B | **Depends on**: Phase 2 tasks 2.9+ (training tensors exist)  
> **Can start early on**: 2.7 Tier-0 data for pipeline debugging

### Dataset & Training Infrastructure

- [ ] **3.1** — Implement PyTorch Dataset class
  - Script: `src/surrogate/dataset.py::FloodDataset`
  - Loads `.npz` input/target pairs; returns `(input_tensor, target_tensor)`
  - Supports train/val/test splits by scenario ID (never by time step)
  - **Verify**: `len(dataset)` correct; shapes match spec; can iterate with DataLoader
- [ ] **3.2** — Set up MLflow tracking
  - Run: `mlflow server --host 127.0.0.1 --port 5000` (local, background)
  - Create experiments: `surrogate-unet`, `surrogate-fno`, `ensemble`
  - **Verify**: MLflow UI accessible at `http://localhost:5000`
- [ ] **3.3** — Implement training loop with MLflow logging
  - Script: `src/surrogate/train.py::train(config) -> model`
  - Logs: loss curves, learning rate, epoch, best val loss, model checkpoint
  - Saves best model to: `models/surrogate/{experiment_name}/{run_id}/best.pt`
  - **Verify**: One training run (5 epochs on Tier-0 data) logs to MLflow

### Physics-Informed Loss

- [ ] **3.4** — Implement data loss (MSE or Huber)
  - Script: `src/surrogate/loss.py::data_loss(pred, true) -> Tensor`
  - **Verify**: Returns scalar; gradient flows
- [ ] **3.5** — Implement mass-balance penalty
  - Script: `src/surrogate/loss.py::mass_balance_loss(pred, pred_prev, rain, infil, dt, dx) -> Tensor`
  - Volume change ≈ (rainfall − infiltration) × area × dt
  - **Verify**: Returns scalar near zero when pred ≈ true; large when violated
- [ ] **3.6** — Implement combined loss with configurable weights
  - `total_loss = alpha_data * data_loss + alpha_mass * mass_loss`
  - Weights read from `config/surrogate.yaml`
  - **Verify**: Both components logged separately in MLflow

### U-Net Baseline

- [ ] **3.7** — Implement U-Net architecture
  - Script: `src/surrogate/unet.py::UNet(in_channels, out_channels)`
  - 4 encoder blocks, 4 decoder blocks with skip connections, ReLU output (depth ≥ 0)
  - **Verify**: `model(torch.randn(1, C_in, H, W)).shape == (1, 1, H, W)`; fits in 8 GB VRAM
- [ ] **3.8** — Train U-Net on Tier 1 data (50 scenarios)
  - Use autoregressive approach: input=(DEM, n, infil, rain_t, depth_{t-1}), predict depth_t
  - 50 epochs, Adam, lr=1e-3, batch_size=8, mixed precision (fp16)
  - **Verify**: Val loss decreasing; sample depth maps visually reasonable; logged in MLflow
- [ ] **3.9** — Evaluate U-Net: compute RMSE, MAE, CSI on validation set
  - Script: `src/surrogate/predict.py::evaluate(model, val_loader) -> dict`
  - **Verify**: Metrics table printed and logged to MLflow

### Fourier Neural Operator

- [ ] **3.10** — Implement FNO architecture
  - Script: `src/surrogate/fno.py::FNO2d(in_channels, out_channels, modes, width)`
  - 4 Fourier layers, 32 modes, lifting+projection layers
  - **Verify**: Forward pass works; parameter count logged
- [ ] **3.11** — Train FNO on Tier 1 data
  - Same training config as U-Net for fair comparison
  - **Verify**: Val loss comparable or better than U-Net

### Full Training

- [ ] **3.12** — Train best architecture on full data (Tier 1 + Tier 2 = 200 scenarios)
  - 200 epochs, cosine LR schedule (1e-3 → 1e-5), seed=42
  - **Verify**: Training converges; best model saved; full metrics logged
- [ ] **3.13** — Hyperparameter sweep (at least 10 runs)
  - Vary: learning rate, loss weights (alpha_mass), number of Fourier modes, batch size
  - **Verify**: MLflow comparison table shows all runs; best config identified

### Baselines & Ablation

- [ ] **3.14** — Implement simple baselines
  - Script: `src/surrogate/baselines.py` — persistence (depth_t = depth_{t-1}), linear interpolation
  - **Verify**: Baselines produce predictions; metrics computed
- [ ] **3.15** — Run ablation study
  - Variants: (a) no physics loss (alpha_mass=0), (b) U-Net vs FNO, (c) different channel counts
  - **Verify**: Results table with RMSE/MAE/CSI per variant
- [ ] **3.16** — Measure speed-up vs solver
  - Time: surrogate inference for 1 scenario (all time steps) vs solver wall-clock
  - **Verify**: Speed-up factor documented in `docs/adr/004-surrogate-speedup.md`

---

## Phase 4 — Uncertainty Quantification (Module 4)

> **Goal**: Calibrated prediction intervals with coverage guarantees.  
> **Owner**: Person B | **Depends on**: Phase 3 (trained surrogate)

- [ ] **4.1** — Train deep ensemble (K=5 models, different seeds)
  - Train 5 copies of the best architecture with seeds 42, 43, 44, 45, 46
  - Save to: `models/ensemble/member_{k}/best.pt`
  - **Verify**: 5 model files exist; each produces slightly different predictions
- [ ] **4.2** — Implement ensemble prediction aggregation
  - Script: `src/uncertainty/ensemble.py::predict_ensemble(models, input) -> (mean, std)`
  - Returns pixel-wise mean and standard deviation across K members
  - **Verify**: `std > 0` for most pixels; `mean ≈ single_model_pred`
- [ ] **4.3** — Implement split-conformal calibration
  - Script: `src/uncertainty/conformal.py::calibrate(ensemble, cal_data, alpha) -> quantile`
  - Use 25 held-out calibration scenarios
  - Compute nonconformity scores: `|true_depth - ensemble_mean| / ensemble_std`
  - Find the (1-α) quantile → prediction interval = `mean ± quantile * std`
  - **Verify**: On calibration set, actual coverage ≥ (1-α) (e.g., 90%)
- [ ] **4.4** — Generate confidence flag grid
  - Script: `src/uncertainty/ensemble.py::confidence_flags(std, threshold) -> np.ndarray`
  - Binary grid: 0 = high confidence (std < threshold), 1 = low confidence
  - **Verify**: Flags correlate with actual prediction errors
- [ ] **4.5** — Implement MC-dropout (ablation only)
  - Script: `src/uncertainty/dropout.py` — 20 forward passes with dropout enabled
  - **Verify**: Produces variance estimates; compare with ensemble in a table
- [ ] **4.6** — Compute uncertainty quality metrics
  - Script: `src/uncertainty/metrics.py` — reliability diagram, CRPS, Brier score, interval coverage
  - **Verify**: Plots saved to `outputs/figures/`; metrics logged to MLflow
- [ ] **4.7** — Implement rainfall-forecast uncertainty pipeline
  - Push ensemble rainfall inputs (e.g., 10 perturbed forecasts) through surrogate
  - Aggregate into total uncertainty (epistemic + input)
  - **Verify**: Wider intervals for uncertain rainfall; documented

---

## Phase 5 — Road Risk (Module 5)

> **Goal**: Every road segment has a danger score and vehicle passability per time step.  
> **Owner**: Person C | **Depends on**: Phase 1 (roads), Phase 4 (depth + confidence grids)  
> **Can start early on**: Phase 1 roads + synthetic depth grids for testing

- [ ] **5.1** — Implement depth sampling along road segments
  - Script: `src/road_risk/sampler.py::sample_depth(road_gdf, depth_raster) -> DataFrame`
  - For each segment: sample every 10 m, compute max/mean/p95 depth
  - **Verify**: Output DataFrame has columns `segment_id, max_depth, mean_depth, p95_depth`
- [ ] **5.2** — Create vehicle thresholds config
  - File: `config/vehicle_thresholds.yaml` (sedan, SUV, truck, emergency, auto-rickshaw)
  - Values from IMPLEMENTATION_PLAN Section 10
  - **Verify**: YAML loads without errors; all classes defined
- [ ] **5.3** — Implement danger score function
  - Script: `src/road_risk/danger.py::compute_danger(max_depth, mean_depth, confidence) -> float`
  - Score ∈ [0, 1], configurable formula
  - **Verify**: 0 depth → 0 score; 1 m depth → ~1 score; low confidence inflates score
- [ ] **5.4** — Implement vehicle-class passability
  - Script: `src/road_risk/passability.py::is_passable(depth, vehicle_class, config) -> bool`
  - **Verify**: Sedan impassable at 0.25 m, truck passable at 0.25 m
- [ ] **5.5** — Implement cautious rule for low-confidence segments
  - Use upper bound of confidence interval for depth when flag is low-confidence
  - **Verify**: Segments near uncertainty boundary are marked impassable (conservative)
- [ ] **5.6** — Implement per-time-step risk pipeline
  - Script: `src/road_risk/pipeline.py::compute_risk(roads, depth_series, confidence_series, config) -> List[GeoDataFrame]`
  - Outputs: GeoPackage per time step with `danger_score`, `passable_{class}` columns
  - **Verify**: Output files load in QGIS; color by danger_score looks sensible
- [ ] **5.7** — Write unit tests with synthetic depth grids
  - Create known-depth rasters (uniform 0.2 m, gradient, etc.), assert expected scores
  - **Verify**: `pytest tests/test_road_risk/ -v` all pass

---

## Phase 6 — Emergency Access (Module 6)

> **Goal**: Flood-aware routing, facility isolation detection, isochrones.  
> **Owner**: Person C | **Depends on**: Phase 5 (passability data)

- [ ] **6.1** — Build weighted road graph from OSM
  - Script: `src/emergency/graph.py::build_graph(roads_gpkg) -> nx.DiGraph`
  - Edge weights: travel_time = length / speed; speed from road class defaults
  - **Verify**: Graph has correct node/edge count; shortest path works on dry graph
- [ ] **6.2** — Implement flood-based edge removal and reweighting
  - Script: `src/emergency/graph.py::apply_flood(G, risk_gdf, vehicle_class) -> nx.DiGraph`
  - Remove impassable edges; reweight passable edges by speed reduction
  - **Verify**: Graph has fewer edges after flood; paths avoid flooded segments
- [ ] **6.3** — Implement facility isolation detection
  - Script: `src/emergency/isolation.py::detect_isolation(G_flood, facilities, entry_nodes) -> DataFrame`
  - A facility is isolated if no path from any boundary node
  - **Verify**: Manually block all roads to a hospital in test → detected as isolated
- [ ] **6.4** — Implement flood-aware routing (shortest safe path)
  - Script: `src/emergency/graph.py::safe_route(G_flood, origin, dest) -> GeoJSON`
  - Dijkstra on flood-modified graph
  - **Verify**: Route avoids flooded segments; longer but safe vs dry shortest path
- [ ] **6.5** — Implement isochrone computation
  - Script: `src/emergency/isochrone.py::compute_isochrone(G_flood, source, budgets) -> Dict[float, Polygon]`
  - Reachability polygon at 5, 10, 15 min from each facility
  - **Verify**: Polygons shrink during flood compared to dry conditions
- [ ] **6.6** — Per-time-step recomputation
  - Efficient: only update changed edges per step (diff the risk GeoDataFrames)
  - **Verify**: Processing 96 steps completes in < 60 seconds for the study area
- [ ] **6.7** — Integration tests
  - Build small synthetic graph (10 nodes), apply known flood, assert isolation + route results
  - **Verify**: `pytest tests/test_emergency/ -v` all pass

---

## Phase 7 — Planning Sandbox (Module 7)

> **Goal**: Edit terrain, re-run surrogate, see impact on flood risk.  
> **Owner**: Person D (API parts), Person B (surrogate parts) | **Depends on**: Phases 3 + 5

- [ ] **7.1** — Implement terrain edit operators
  - Script: `src/planning/edits.py` — `add_drain(dem, bbox, depth)`, `raise_road(dem, geom, height)`, `add_barrier(dem, line, height)`
  - Each returns a modified DEM numpy array
  - **Verify**: Edited DEM visually different from original in the right cells
- [ ] **7.2** — Implement surrogate re-run on edited terrain
  - Script: `src/planning/sandbox.py::run_whatif(edited_dem, rainfall, models) -> depth_series`
  - Swaps DEM channel in input tensor, runs ensemble inference
  - **Verify**: Output depth differs from baseline; makes physical sense (drain → less depth)
- [ ] **7.3** — Implement diff view
  - Script: `src/planning/diff.py::compute_diff(baseline_depth, edited_depth) -> delta_array`
  - Also compute: Δrisk scores, Δisolation status
  - **Verify**: Delta map shows negative values (less depth) near drain edits
- [ ] **7.4** — Generate terrain-edit training scenarios (20)
  - Apply random edits to DEM, run LISFLOOD-FP solver on each
  - Add to training data for fine-tuning the surrogate
  - **Verify**: 20 edit scenario `.npz` files; surrogate fine-tuned and improved on edits
- [ ] **7.5** — Implement solver verification for important what-if results
  - Run LISFLOOD-FP on the edited DEM, compare with surrogate prediction
  - Return `verification_status: "confirmed" | "unconfirmed"`
  - **Verify**: For a simple drain edit, surrogate and solver agree within 15% RMSE

---

## Phase 8 — Service & Dashboard (Module 8)

> **Goal**: REST API + React map dashboard.  
> **Owner**: Person D | **Depends on**: Modules 4–7 for full features; can start skeleton early

### API Development

- [ ] **8.1** — FastAPI application skeleton
  - Script: `src/service/api.py` — FastAPI app with CORS, `/health` endpoint
  - **Verify**: `uvicorn src.service.api:app` starts; `curl localhost:8000/health` → 200
- [ ] **8.2** — `/api/forecast` endpoint
  - POST: accepts rainfall array + duration → runs surrogate ensemble → returns depth grid series
  - Response format: JSON with time steps, or link to generated GeoTIFF/COG
  - **Verify**: curl POST with test rainfall → response with depth data
- [ ] **8.3** — `/api/risk/{time_step}` endpoint
  - GET: returns road segments with danger scores as GeoJSON for a given time step
  - Query param: `?vehicle_class=sedan`
  - **Verify**: GeoJSON loads in geojson.io; segments have `danger_score` property
- [ ] **8.4** — `/api/route` endpoint
  - POST: `{origin: [x,y], dest: [x,y], vehicle: "sedan", time_step: N}` → safe route GeoJSON
  - **Verify**: Route avoids flooded roads; response includes travel_time
- [ ] **8.5** — `/api/isolation/{time_step}` endpoint
  - GET: returns list of isolated facilities
  - **Verify**: Response includes facility name, location, is_isolated boolean
- [ ] **8.6** — `/api/isochrone/{facility_id}/{time_step}` endpoint
  - GET: `?budget_min=10&vehicle=emergency` → isochrone polygon GeoJSON
  - **Verify**: Polygon valid; shrinks compared to dry baseline
- [ ] **8.7** — `/api/planning/edit` endpoint
  - POST: `{edits: [{type: "add_drain", geometry: {...}, params: {depth: 2.0}}]}` → diff results
  - **Verify**: Returns delta depth + changed risk scores
- [ ] **8.8** — Forecast ingestion scheduler
  - Script: `src/service/scheduler.py` — cron-like job fetching Open-Meteo forecast hourly
  - URL: `https://api.open-meteo.com/v1/forecast?latitude=...&longitude=...&hourly=precipitation,rain`
  - **Verify**: Fetches JSON; parses hourly precipitation; stores result

### Dashboard Frontend

- [ ] **8.9** — Install Node.js 20 in WSL2 (if not done)
  - `curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash - && sudo apt install -y nodejs`
  - **Verify**: `node --version` → v20.x
- [ ] **8.10** — React app scaffold with MapLibre GL JS
  - `npx create-react-app dashboard --template typescript` (or Vite)
  - Install: `maplibre-gl`, `react-map-gl`
  - **Verify**: Map renders centered on study area
- [ ] **8.11** — Time slider component
  - Scrub through 96 time steps; play/pause button
  - **Verify**: Slider updates a state variable; map re-renders on change
- [ ] **8.12** — Flood depth heatmap layer
  - Fetch depth grid from API per time step; render as raster overlay with blue color ramp
  - **Verify**: Depth visible on map; changes with time slider
- [ ] **8.13** — Road risk layer (color-coded lines)
  - Fetch `/api/risk/{time_step}` → render roads as green/yellow/red
  - **Verify**: Road colors change with time; legend shows danger score mapping
- [ ] **8.14** — Vehicle class selector
  - Dropdown: sedan / SUV / truck / emergency / auto-rickshaw
  - Changes passability display and routing queries
  - **Verify**: Switching class changes which roads are shown as impassable
- [ ] **8.15** — Isochrone layer
  - Fetch isochrone polygons from API; render as semi-transparent fill
  - **Verify**: Polygons visible around hospitals; shrink during peak flood
- [ ] **8.16** — Explanation panel (sidebar)
  - Shows: confidence level, uncertainty range, risk summary for selected road/area
  - **Verify**: Clicking a road segment populates the panel
- [ ] **8.17** — What-if mode
  - Drawing tools to place drain / barrier edits on map
  - Submits edit to `/api/planning/edit`; shows diff overlay
  - **Verify**: Draw a drain → see reduced depth in that area
- [ ] **8.18** — Alert banner
  - Checks for roads with danger > 0.8 or isolated facilities
  - Shows top notification bar with count and details
  - **Verify**: Alerts appear during simulated flood event

### Deployment

- [ ] **8.19** — Dockerfile for API service
  - Multi-stage build: Python base, install deps, copy src, run uvicorn
  - **Verify**: `docker build -t flood-api . && docker run -p 8000:8000 flood-api` → health check passes
- [ ] **8.20** — Docker Compose for full stack
  - Services: api, postgres+postgis (optional), dashboard
  - **Verify**: `docker compose up` starts everything; dashboard connects to API

---

## Phase 9 — Validation & Integration

> **Goal**: All metrics computed, end-to-end pipeline verified.  
> **Owner**: All | **Depends on**: Phases 3–8

- [ ] **9.1** — Compute solver-vs-surrogate metrics on test set (25 held-out scenarios)
  - Metrics: RMSE, MAE, NSE, peak-depth error, CSI@0.1m/0.3m/0.5m, mass-balance error
  - Save results table to: `outputs/results/surrogate_metrics.csv`
  - **Verify**: Table exists with all metrics; logged to MLflow
- [ ] **9.2** — Compute uncertainty quality metrics on calibration set
  - Reliability diagram, CRPS, Brier score, interval coverage
  - Save plots to: `outputs/figures/`
  - **Verify**: 90% PI achieves ≥ 90% coverage (by conformal guarantee)
- [ ] **9.3** — Evaluate on Tier 3 extreme scenarios (extrapolation test)
  - Same metrics as 9.1, specifically on out-of-distribution events
  - **Verify**: Metrics exist; degradation vs in-distribution is documented
- [ ] **9.4** — Historical hindcast (August 2018 Kerala event)
  - Feed GPM IMERG rainfall into surrogate
  - Compare predicted flood extent with any available reports/satellite imagery
  - Document: `docs/adr/005-hindcast-validation.md`
  - **Verify**: ADR exists; qualitative comparison figures saved
- [ ] **9.5** — Road-level validation
  - Segment classification accuracy (passable/impassable)
  - Route optimality (flood-aware route length vs dry shortest)
  - **Verify**: Metrics computed and tabulated
- [ ] **9.6** — End-to-end integration test
  - Script: `tests/test_integration.py` — rainfall input → depth → risk → routing → API response
  - **Verify**: `pytest tests/test_integration.py -v` passes
- [ ] **9.7** — Performance benchmarks
  - Measure: API latency (forecast endpoint), dashboard load time, full pipeline wall-clock
  - **Verify**: Documented; forecast endpoint < 10 seconds

---

## Phase 10 — Documentation & Submission

> **Goal**: Report written, demo ready, code archived.  
> **Owner**: All | **Depends on**: Phase 9

- [ ] **10.1** — Write report chapter: Data & Study Area (Person A)
- [ ] **10.2** — Write report chapter: LISFLOOD-FP Solver Pipeline (Person A)
- [ ] **10.3** — Write report chapter: Neural Surrogate Model (Person B)
- [ ] **10.4** — Write report chapter: Uncertainty Quantification (Person B)
- [ ] **10.5** — Write report chapter: Road Risk & Emergency Access (Person C)
- [ ] **10.6** — Write report chapter: Service Architecture & Dashboard (Person D)
- [ ] **10.7** — Write report chapter: Results & Validation (All)
- [ ] **10.8** — Write report chapter: Conclusion & Future Work (All)
- [ ] **10.9** — Create final results tables and figures
  - All metrics, plots, architecture diagrams, screenshots
  - **Verify**: Figures render in report; no placeholder text
- [ ] **10.10** — Record demo video (3–5 min)
  - Show: dashboard, time slider, risk view, routing, what-if
  - **Verify**: Video plays; covers all key features
- [ ] **10.11** — Code cleanup & final README
  - Remove dead code, add docstrings, verify `scripts/check_env.sh` passes on fresh clone
  - **Verify**: Fresh clone → venv setup → `check_env.sh` → `pytest` → all green
- [ ] **10.12** — Tag final release `v1.0.0` and archive
  - `git tag -a v1.0.0 -m "Phase II submission"`
  - **Verify**: Tag pushed; repo is clean

---

## Quick Reference: Dependency Graph

```
Phase 0 (Env/Git)
  └── Phase 1 (Data)
       ├── Phase 2 (Solver)
       │    └── Phase 3 (Surrogate)  ←── Can start early with Tier-0 data
       │         └── Phase 4 (Uncertainty)
       │              └── Phase 5 (Road Risk)  ←── Can start early with synthetic depths
       │                   └── Phase 6 (Emergency Access)
       │                        └── Phase 7 (Planning Sandbox)
       └── Phase 8 (Service/Dashboard)  ←── Skeleton starts at Phase 1; grows with each module
            └── Phase 9 (Validation)
                 └── Phase 10 (Report)
```

**Parallelism**: Persons C and D can start their skeleton work (graph construction, API scaffold, React setup) during Phases 1–2 while Persons A and B handle data and solver.

---

> **Last updated**: <!-- Update this date when you check off a task -->  
> **Tasks**: 0 / 96 complete
