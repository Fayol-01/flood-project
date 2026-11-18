"""PyTorch Dataset for urban flood surrogate modeling."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class FloodDataset(Dataset):
    """Autoregressive flood simulation dataset.

    Each item yields:
      input_tensor: (5, H, W) -> [dem, manning, infiltration, rain_t, depth_{t-1}]
      target_tensor: (1, H, W) -> [depth_t]
      meta: dict with scenario_id, timestep_idx, step_time_sec
    """

    def __init__(
        self,
        data_dir: Path,
        scenario_ids: Optional[List[str]] = None,
        norm_stats: Optional[Dict[str, Dict[str, float]]] = None,
        include_static_elevation: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.norm_stats = norm_stats or {}
        self.include_static_elevation = include_static_elevation

        # Find all available scenarios
        input_files = sorted(self.data_dir.glob("inputs_*.npz"))
        available_ids = [f.stem.replace("inputs_", "") for f in input_files]

        if scenario_ids is not None:
            self.scenario_ids = [s for s in scenario_ids if s in available_ids]
        else:
            self.scenario_ids = available_ids

        if not self.scenario_ids:
            logger.warning("No matching scenarios found in %s", self.data_dir)

        # Cache scenario data in memory or index steps
        # For our 150x150 grids (22.5k floats per frame), keeping 5-50 scenarios in RAM is tiny (~20-100 MB)
        self.samples = []  # list of (scenario_id, t_idx)
        self.scenario_data: Dict[str, Dict[str, np.ndarray]] = {}

        self._load_scenarios()

    def _load_scenarios(self):
        for sc_id in self.scenario_ids:
            in_path = self.data_dir / f"inputs_{sc_id}.npz"
            tgt_path = self.data_dir / f"targets_{sc_id}.npz"
            if not in_path.exists() or not tgt_path.exists():
                continue

            in_npz = np.load(in_path)
            tgt_npz = np.load(tgt_path)

            dem = in_npz["dem"].astype(np.float32)
            manning = in_npz["manning"].astype(np.float32)
            infil = in_npz["infiltration"].astype(np.float32)
            rainfall = in_npz["rainfall"].astype(np.float32)  # (T, H, W)
            water_depth = tgt_npz["water_depth"].astype(np.float32)  # (T, H, W)

            self.scenario_data[sc_id] = {
                "dem": dem,
                "manning": manning,
                "infiltration": infil,
                "rainfall": rainfall,
                "water_depth": water_depth,
                "n_steps": len(water_depth),
            }

            # Generate index pairs: for t in range(1, T)
            # t=0 is initial dry condition (depth=0)
            n_steps = len(water_depth)
            for t in range(1, n_steps):
                self.samples.append((sc_id, t))

        logger.info("Loaded %d scenarios with %d total time step samples.", len(self.scenario_data), len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Union[str, int, float]]]:
        sc_id, t = self.samples[idx]
        data = self.scenario_data[sc_id]

        dem = data["dem"]
        manning = data["manning"]
        infil = data["infiltration"]
        rain_t = data["rainfall"][t]
        depth_prev = data["water_depth"][t - 1]
        depth_curr = data["water_depth"][t]

        # Apply normalization if available
        if self.norm_stats:
            dem_norm = (dem - self.norm_stats["dem"]["mean"]) / (self.norm_stats["dem"]["std"] + 1e-6)
            man_norm = (manning - self.norm_stats["manning"]["mean"]) / (self.norm_stats["manning"]["std"] + 1e-6)
            inf_norm = (infil - self.norm_stats["infiltration"]["mean"]) / (self.norm_stats["infiltration"]["std"] + 1e-6)
            rain_norm = rain_t / (self.norm_stats.get("rainfall", {}).get("max", 100.0) + 1e-6)
            # Previous depth (kept in meters or scaled)
            depth_prev_norm = depth_prev
        else:
            dem_norm = (dem - np.mean(dem)) / (np.std(dem) + 1e-6)
            man_norm = manning
            inf_norm = infil / 100.0
            rain_norm = rain_t / 100.0
            depth_prev_norm = depth_prev

        # Stack into 5-channel input tensor (5, H, W)
        input_stack = np.stack([dem_norm, man_norm, inf_norm, rain_norm, depth_prev_norm], axis=0).astype(np.float32)
        target_stack = depth_curr[np.newaxis, :, :].astype(np.float32)

        meta = {
            "scenario_id": sc_id,
            "timestep_idx": t,
            "raw_rain_rate": float(np.mean(rain_t)),
            "raw_infil_rate": float(np.mean(infil)),
        }

        return torch.from_numpy(input_stack), torch.from_numpy(target_stack), meta


def compute_dataset_norm_stats(data_dir: Path, scenario_ids: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute channel-wise mean, std, min, max over training scenarios."""
    dem_vals, man_vals, inf_vals, rain_vals = [], [], [], []
    for sc_id in scenario_ids:
        in_path = data_dir / f"inputs_{sc_id}.npz"
        if not in_path.exists():
            continue
        npz = np.load(in_path)
        dem_vals.append(npz["dem"].flatten())
        man_vals.append(npz["manning"].flatten())
        inf_vals.append(npz["infiltration"].flatten())
        rain_vals.append(npz["rainfall"].flatten())

    stats = {
        "dem": {
            "mean": float(np.mean(np.concatenate(dem_vals))),
            "std": float(np.std(np.concatenate(dem_vals))),
        },
        "manning": {
            "mean": float(np.mean(np.concatenate(man_vals))),
            "std": float(np.std(np.concatenate(man_vals))),
        },
        "infiltration": {
            "mean": float(np.mean(np.concatenate(inf_vals))),
            "std": float(np.std(np.concatenate(inf_vals))),
        },
        "rainfall": {
            "max": float(np.max(np.concatenate(rain_vals))),
            "mean": float(np.mean(np.concatenate(rain_vals))),
        },
    }
    return stats
