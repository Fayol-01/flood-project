# Environment Setup Guide

> AI-Driven Urban Flood & Traffic Risk Simulation System  
> Last verified: 2026-11-17

## Current Environment Audit Results

| Component | Status | Version / Detail |
|-----------|--------|------------------|
| **OS** | ✅ | Ubuntu 24.04.2 LTS (WSL2 on Windows) |
| **CPU** | ✅ | 16 cores |
| **RAM** | ✅ | 7.4 GB (WSL2 allocation — consider raising to 12+ GB) |
| **Disk** | ✅ | ~950 GB free on /home |
| **GPU** | ✅ | NVIDIA GeForce RTX 4060 Laptop, 8 GB VRAM |
| **NVIDIA driver** | ✅ | 592.82 (CUDA 13.1 capable) |
| **CUDA toolkit (nvcc)** | ⚠️ | Not installed — CPU-only builds for now |
| **Python** | ✅ | 3.12.3 |
| **pip** | ✅ | 24.0 |
| **python3-venv** | ✅ | Available |
| **conda/mamba/uv** | ⚠️ | Not installed (optional) |
| **Git** | ✅ | 2.43.0 |
| **GCC / G++** | ✅ | 13.3.0 |
| **Make** | ✅ | 4.3 |
| **CMake** | ✅ | 3.28.3 |
| **GDAL** | ❌ | Not installed |
| **PROJ** | ❌ | Not installed |
| **NetCDF** | ✅ | 4.9.2 (libnetcdf-dev) |
| **HDF5** | ✅ | 1.10.10 (libhdf5-dev) |
| **Docker** | ⚠️ | Not available in WSL2 (Docker Desktop integration off) |
| **Node.js** | ⚠️ | Not in WSL2 PATH (Windows npm 11.3.0 visible) |
| **PostgreSQL/PostGIS** | ⚠️ | Not installed |
| **LISFLOOD-FP** | ✅ | 8.1.0 (double precision, CPU build, verified with T025_Rain) |
| **PyTorch** | ❌ | Not installed |
| **All Python packages** | ❌ | Not installed (no venv created yet) |

## Prerequisites

Before starting, ensure WSL2 is running Ubuntu 24.04. All commands below run **inside WSL2**.

```bash
# Enter WSL
wsl -d Ubuntu
cd ~/flood-project
```

## Step 1: Install System Dependencies

These require `sudo`. Total download: ~200 MB.

```bash
sudo apt update && sudo apt install -y \
    libgdal-dev gdal-bin \
    libproj-dev proj-bin \
    libnetcdf-dev \
    libhdf5-dev \
    libnuma-dev \
    python3-venv python3-dev \
    libspatialindex-dev \
    libgeos-dev \
    jq curl wget
```

## Step 2: Create Python Virtual Environment

```bash
cd ~/flood-project
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

## Step 3: Install Python Packages

```bash
# Install PyTorch (CUDA 12.6 — compatible with driver 592.82)
# Note: PyTorch with CUDA support. The driver supports CUDA 13.1,
# and PyTorch's CUDA 12.6 build is forward-compatible.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install geospatial stack
pip install \
    numpy scipy \
    rasterio[s3] \
    geopandas \
    shapely \
    pyproj \
    osmnx \
    networkx \
    xarray netCDF4 h5py zarr \
    fiona

# Install ML/experiment tools
pip install \
    mlflow \
    dvc[s3] \
    tensorboard \
    scikit-learn \
    matplotlib seaborn

# Install API framework
pip install \
    fastapi uvicorn[standard] \
    pydantic \
    httpx \
    aiofiles

# Install utilities
pip install \
    tqdm rich \
    pyaml \
    python-dotenv \
    pytest pytest-cov \
    ruff mypy \
    pre-commit \
    jupyter jupyterlab

# Pin all versions
pip freeze > requirements-lock.txt
```

## Step 4: Verify LISFLOOD-FP Build

LISFLOOD-FP 8.x is already built from source at `software/LISFLOOD-FP/build-cpu/lisflood`.

### Build Details (for reference)
```bash
# Source: LISFLOOD-FP v8.2 (Zenodo DOI: 10.5281/zenodo.6912932)
# License: GPL v3 (non-commercial)

# Build steps (already completed):
cd ~/flood-project/software/LISFLOOD-FP
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu

# Compile flags (config.default.cmake):
#   _NETCDF=1          → NetCDF I/O enabled (required for dynamicrainfile)
#   _NUMERIC_MODE=1    → double precision
#   _ONLY_RECT=1       → rectangular channels only
#   _CALCULATE_Q_MODE=1 → discharge output
```

### Verification
```bash
# Check binary
./software/LISFLOOD-FP/build-cpu/lisflood -v
# → LISFLOOD-FP version 8.1.0 (double)

# Run test case
cd simulations/T025_Rain
../../software/LISFLOOD-FP/build-cpu/lisflood rain_flat.par
# → Completes in ~0.3s, produces 2507 output files in results_rain/
# → Output: res_rain-NNNN.wd (depth), .elev, .Qx, .Qy, .wdfp
```

### LISFLOOD-FP Key Parameters (Verified from Source)
| Parameter | Purpose | Format |
|-----------|---------|--------|
| `DEMfile` | DEM raster | ESRI ASCII .asc |
| `rainfall` | Uniform time-varying rain | ASCII time-series (mm/hr) |
| `dynamicrainfile` | Spatially varying rain | NetCDF .nc |
| `acceleration` | ACC solver (local inertial) | flag |
| `fv1` | FV1 solver (full SWE) | flag |
| `fpfric` | Uniform Manning's n | float |
| `manningfile` | Spatially varying Manning's n | .asc raster |
| `infiltration` | Uniform infiltration rate | float (mm/hr) |
| `infilfile` | Spatially varying infiltration | .asc raster (mm/hr) |
| `sim_time` | Simulation duration | seconds |
| `saveint` | Output save interval | seconds |
| `netcdf_out` | NetCDF output format | flag |
| `cuda` | Enable GPU execution | flag |

## Step 5: Optional — CUDA Toolkit (for GPU builds)

Only needed if you want to run LISFLOOD-FP on GPU or want PyTorch GPU support during training (PyTorch's pip wheel already includes CUDA runtime).

```bash
# Install CUDA toolkit 12.6 (matches PyTorch build)
# Download: ~2.5 GB — ASK BEFORE PROCEEDING
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-6

# Add to PATH
echo 'export PATH=/usr/local/cuda-12.6/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.6/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Rebuild LISFLOOD-FP with CUDA (RTX 4060 Laptop = Ada Lovelace, arch 89)
cd ~/flood-project/software/LISFLOOD-FP
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-gpu
```

## Step 6: Optional — Docker Desktop

Enable Docker Desktop's WSL2 integration:
1. Open Docker Desktop on Windows
2. Settings → Resources → WSL Integration → Enable for Ubuntu
3. Verify: `docker --version` inside WSL2

## Step 7: Optional — Node.js (for Dashboard)

```bash
# Install Node.js 20 LTS via NodeSource
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs

# Verify
node --version  # → v20.x
npm --version
```

## Step 8: Optional — PostgreSQL + PostGIS

```bash
sudo apt install -y postgresql postgresql-client postgis postgresql-16-postgis-3
sudo service postgresql start
sudo -u postgres createuser --superuser $USER
createdb flood_project
psql flood_project -c "CREATE EXTENSION postgis;"
```

## Step 9: Increase WSL2 Memory (Recommended)

Create/edit `%USERPROFILE%\.wslconfig` on Windows:

```ini
[wsl2]
memory=12GB
swap=4GB
processors=16
```

Then restart WSL: `wsl --shutdown` from PowerShell, then re-enter.

## Step 10: Run Environment Doctor

```bash
cd ~/flood-project
bash scripts/check_env.sh
```

This will display a pass/fail table for all components.

## Quick Start After Setup

```bash
wsl -d Ubuntu
cd ~/flood-project
source .venv/bin/activate

# Verify GPU in PyTorch
python3 -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

# Run env check
bash scripts/check_env.sh
```
