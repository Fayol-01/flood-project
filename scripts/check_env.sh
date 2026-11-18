#!/usr/bin/env bash
# =============================================================================
# check_env.sh — Environment Doctor for Flood-Traffic Simulation Project
# Usage: bash scripts/check_env.sh
# =============================================================================
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
PASS="${GREEN}PASS${NC}"; FAIL="${RED}FAIL${NC}"; WARN="${YELLOW}WARN${NC}"

TOTAL=0; PASSED=0; WARNED=0; FAILED=0

check() {
    local label="$1"; local status="$2"; local detail="$3"
    TOTAL=$((TOTAL+1))
    if [ "$status" = "PASS" ]; then
        PASSED=$((PASSED+1)); printf "  %-35s ${PASS}  %s\n" "$label" "$detail"
    elif [ "$status" = "WARN" ]; then
        WARNED=$((WARNED+1)); printf "  %-35s ${WARN}  %s\n" "$label" "$detail"
    else
        FAILED=$((FAILED+1)); printf "  %-35s ${FAIL}  %s\n" "$label" "$detail"
    fi
}

echo ""
echo "==========================================="
echo " Flood-Traffic Project — Environment Check"
echo "==========================================="
echo ""

# --- OS & Hardware ---
echo "── OS & Hardware ──"
OS_INFO=$(lsb_release -d 2>/dev/null | cut -f2 || cat /etc/os-release | grep PRETTY_NAME | cut -d= -f2 | tr -d '"')
check "OS" "PASS" "$OS_INFO"

CORES=$(nproc 2>/dev/null || echo "?")
check "CPU cores" "PASS" "$CORES"

RAM_GB=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')
if [ "$RAM_GB" -ge 8 ]; then
    check "RAM" "PASS" "${RAM_GB}GB (≥8GB)"
elif [ "$RAM_GB" -ge 4 ]; then
    check "RAM" "WARN" "${RAM_GB}GB (recommend ≥8GB)"
else
    check "RAM" "FAIL" "${RAM_GB}GB (need ≥8GB)"
fi

DISK_AVAIL=$(df -BG /home 2>/dev/null | awk 'NR==2{print $4}' | tr -d 'G')
if [ "${DISK_AVAIL:-0}" -ge 100 ]; then
    check "Free disk (/home)" "PASS" "${DISK_AVAIL}GB"
elif [ "${DISK_AVAIL:-0}" -ge 50 ]; then
    check "Free disk (/home)" "WARN" "${DISK_AVAIL}GB (recommend ≥100GB)"
else
    check "Free disk (/home)" "FAIL" "${DISK_AVAIL}GB (need ≥50GB)"
fi

# --- GPU ---
echo ""
echo "── GPU ──"
if command -v nvidia-smi &>/dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1)
    DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    CUDA_VER=$(nvidia-smi 2>/dev/null | grep "CUDA Version" | sed 's/.*CUDA Version: *\([0-9.]*\).*/\1/')
    check "GPU" "PASS" "$GPU_NAME ($GPU_MEM)"
    check "NVIDIA driver" "PASS" "$DRIVER"
    check "CUDA (driver)" "PASS" "$CUDA_VER"
else
    check "GPU (nvidia-smi)" "WARN" "Not found — CPU-only mode"
fi

if command -v nvcc &>/dev/null; then
    NVCC_VER=$(nvcc --version 2>/dev/null | grep release | awk '{print $NF}')
    check "CUDA toolkit (nvcc)" "PASS" "$NVCC_VER"
else
    check "CUDA toolkit (nvcc)" "WARN" "Not installed — GPU build unavailable"
fi

# --- Python ---
echo ""
echo "── Python ──"
if command -v python3 &>/dev/null; then
    PY_VER=$(python3 --version 2>&1 | awk '{print $2}')
    PY_MAJOR=$(echo "$PY_VER" | cut -d. -f1)
    PY_MINOR=$(echo "$PY_VER" | cut -d. -f2)
    if [ "$PY_MAJOR" -ge 3 ] && [ "$PY_MINOR" -ge 10 ]; then
        check "Python 3" "PASS" "$PY_VER"
    else
        check "Python 3" "WARN" "$PY_VER (recommend ≥3.10)"
    fi
else
    check "Python 3" "FAIL" "Not found"
fi

if command -v pip3 &>/dev/null; then
    PIP_VER=$(pip3 --version 2>&1 | awk '{print $2}')
    check "pip" "PASS" "$PIP_VER"
else
    check "pip" "FAIL" "Not found"
fi

# Check for venv
if python3 -m venv --help &>/dev/null; then
    check "python3-venv" "PASS" "Available"
else
    check "python3-venv" "FAIL" "Not installed"
fi

# Package managers
for mgr in conda mamba uv; do
    if command -v $mgr &>/dev/null; then
        VER=$($mgr --version 2>&1 | head -1)
        check "$mgr" "PASS" "$VER"
    else
        check "$mgr" "WARN" "Not found (optional)"
    fi
done

# --- Build Tools ---
echo ""
echo "── Build Tools ──"
for tool in git gcc g++ make cmake; do
    if command -v $tool &>/dev/null; then
        VER=$($tool --version 2>&1 | head -1)
        check "$tool" "PASS" "$VER"
    else
        check "$tool" "FAIL" "Not found"
    fi
done

# --- Geospatial Libraries ---
echo ""
echo "── Geospatial Libraries ──"
if command -v gdalinfo &>/dev/null; then
    VER=$(gdalinfo --version 2>&1)
    check "GDAL" "PASS" "$VER"
elif dpkg -l libgdal-dev &>/dev/null 2>&1; then
    check "GDAL" "WARN" "libgdal-dev installed but gdalinfo not in PATH"
else
    check "GDAL" "FAIL" "Not found — install libgdal-dev gdal-bin"
fi

if dpkg -l libproj-dev &>/dev/null 2>&1; then
    check "PROJ" "PASS" "libproj-dev installed"
elif command -v proj &>/dev/null; then
    check "PROJ" "PASS" "$(proj 2>&1 | head -1)"
else
    check "PROJ" "FAIL" "Not found — install libproj-dev"
fi

if command -v nc-config &>/dev/null; then
    VER=$(nc-config --version 2>&1)
    check "NetCDF" "PASS" "$VER"
elif dpkg -l libnetcdf-dev &>/dev/null 2>&1; then
    check "NetCDF" "PASS" "libnetcdf-dev installed"
else
    check "NetCDF" "FAIL" "Not found — install libnetcdf-dev"
fi

if dpkg -l libhdf5-dev &>/dev/null 2>&1; then
    check "HDF5" "PASS" "libhdf5-dev installed"
else
    check "HDF5" "FAIL" "Not found — install libhdf5-dev"
fi

# --- LISFLOOD-FP ---
echo ""
echo "── LISFLOOD-FP ──"
LISFLOOD_BIN="${LISFLOOD_BIN:-$(dirname "$0")/../software/LISFLOOD-FP/build-cpu/lisflood}"
if [ -x "$LISFLOOD_BIN" ]; then
    LF_VER=$("$LISFLOOD_BIN" -v 2>&1 | grep "version" | head -1 || echo "binary found")
    check "LISFLOOD-FP binary" "PASS" "$LF_VER"
else
    check "LISFLOOD-FP binary" "FAIL" "Not found at $LISFLOOD_BIN"
fi

# Quick run test with T025_Rain if available
T025_DIR="$(cd "$(dirname "$0")/../simulations/T025_Rain" 2>/dev/null && pwd)"
if [ -n "$T025_DIR" ] && [ -d "$T025_DIR" ] && [ -x "$LISFLOOD_BIN" ]; then
    LISFLOOD_ABS="$(cd "$(dirname "$LISFLOOD_BIN")" && pwd)/$(basename "$LISFLOOD_BIN")"
    if (cd "$T025_DIR" && timeout 30 "$LISFLOOD_ABS" rain_flat.par &>/dev/null); then
        OUTCOUNT=$(ls "$T025_DIR/results_rain/" 2>/dev/null | wc -l)
        check "LISFLOOD-FP run test" "PASS" "T025_Rain completed ($OUTCOUNT output files)"
    else
        check "LISFLOOD-FP run test" "FAIL" "T025_Rain did not complete"
    fi
else
    check "LISFLOOD-FP run test" "WARN" "Test case or binary not found, skipped"
fi

# --- Infrastructure ---
echo ""
echo "── Infrastructure ──"
if docker --version &>/dev/null; then
    VER=$(docker --version 2>&1)
    check "Docker" "PASS" "$VER"
else
    check "Docker" "WARN" "Not found — needed later for deployment"
fi

if node --version &>/dev/null; then
    VER=$(node --version 2>&1)
    check "Node.js" "PASS" "$VER"
else
    check "Node.js" "WARN" "Not found — install when dashboard work begins"
fi

if npm --version &>/dev/null; then
    VER=$(npm --version 2>&1)
    check "npm" "PASS" "$VER"
else
    check "npm" "WARN" "Not found"
fi

if psql --version &>/dev/null; then
    VER=$(psql --version 2>&1)
    check "PostgreSQL client" "PASS" "$VER"
else
    check "PostgreSQL" "WARN" "Not found — install when routing work begins"
fi

# --- Python Virtual Environment & Key Packages ---
echo ""
echo "── Python Packages (in venv) ──"
VENV_DIR="$(dirname "$0")/../.venv"
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate" 2>/dev/null
    for pkg in torch numpy scipy rasterio geopandas shapely osmnx networkx xarray fastapi uvicorn dvc mlflow; do
        if python3 -c "import $pkg" &>/dev/null; then
            VER=$(python3 -c "import $pkg; print(getattr($pkg, '__version__', 'ok'))" 2>/dev/null)
            check "py:$pkg" "PASS" "$VER"
        else
            check "py:$pkg" "FAIL" "Not importable"
        fi
    done
    deactivate 2>/dev/null || true
else
    check "Python venv" "WARN" "No .venv found — run: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
fi

# --- Summary ---
echo ""
echo "==========================================="
printf " Results: ${GREEN}%d passed${NC}, ${YELLOW}%d warnings${NC}, ${RED}%d failed${NC} / %d total\n" \
    "$PASSED" "$WARNED" "$FAILED" "$TOTAL"
echo "==========================================="
echo ""

if [ "$FAILED" -gt 0 ]; then
    echo "⚠  Some checks FAILED. See docs/ENV_SETUP.md for install instructions."
    exit 1
elif [ "$WARNED" -gt 0 ]; then
    echo "⚡ All critical checks passed. Some optional tools missing (see WARN above)."
    exit 0
else
    echo "✅ All checks passed!"
    exit 0
fi
