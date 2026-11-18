# ADR 003: Compute & Storage Audit

## Overview
This architectural decision record documents the storage and compute budget across all tiers of simulation generation and neural surrogate model development.

## Resource Allocation & Usage

### 1. Compute Infrastructure
- **Operating System**: Linux 6.6 (Ubuntu 24.04 LTS under WSL2)
- **CPU**: 8 physical / 16 logical cores
- **System Memory**: 11.2 GB allocated
- **GPU Accelerator**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB GDDR6 VRAM, CUDA 13.1, Driver 592.82)
- **PyTorch Environment**: PyTorch 2.14.1+cu126 with verified CUDA GPU support

### 2. Simulation Ensemble Breakdown

| Scenario Tier | Scenario Count | Simulation Duration | Outputs / Files | Storage Footprint | Solver CPU Time | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 0 (Sanity)** | 5 | 1.14 – 3.53 hr | ~100 raster grids | ~50 MB | ~0.5 CPU-hr | Running / Complete |
| **Tier 1 (Core)** | 25 | 1.0 – 4.0 hr | ~500 raster grids | ~250 MB | ~2.5 CPU-hr | Scheduled |
| **Tier 2 (Ensemble)**| 50 | 1.0 – 4.0 hr | ~1,000 raster grids | ~600 MB | ~5.0 CPU-hr | Scheduled |
| **Holdout (Val/Test)**| 10 | 1.5 – 3.5 hr | ~200 raster grids | ~120 MB | ~1.0 CPU-hr | Scheduled |
| **Extreme Events** | 5 | 4.0 – 6.0 hr | ~150 raster grids | ~90 MB | ~1.0 CPU-hr | Scheduled |
| **Total** | **95** | — | — | **~1.1 GB** | **~10.0 CPU-hr** | — |

### 3. Training & Model Storage
- Raw inputs/targets (`.npz` float32 compressed): ~85 MB per 10 scenarios
- Model checkpoints (`FloodUNet`, `FloodFNO2d`): ~15 MB per checkpoint
- MLflow run tracking metadata (`mlruns/`): ~50 MB
- Overall projected disk footprint for Module 2 & 3: **< 3 GB** (out of 939 GB available, < 0.4% total disk).
