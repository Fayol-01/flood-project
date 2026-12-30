#!/usr/bin/env python3
"""Generate 6 diverse 1.0-1.5h Lower Manhattan LHS scenarios and run LISFLOOD-FP."""
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.simulation.scenarios import build_scenario_files, sample_scenarios

sc_root = Path("data/scenarios_nyc")
if sc_root.exists():
    shutil.rmtree(sc_root)
sc_root.mkdir(parents=True, exist_ok=True)

bounds = {
    "duration_hours": (1.0, 1.5),
    "peak_intensity_mm_hr": (30.0, 140.0),
    "total_depth_mm": (35.0, 130.0),
    "r_factor": (0.25, 0.65),
    "manning_scale": (0.85, 1.15),
    "infil_scale": (0.80, 1.20),
}
df = sample_scenarios(n=6, seed=202, bounds=bounds, id_prefix="nyc")
df.to_csv(sc_root / "scenario_params_nyc.csv", index=False)

base_dir = Path("data/processed/nyc_lower_manhattan")
for _, row in df.iterrows():
    build_scenario_files(
        scenario=row.to_dict(),
        base_processed_dir=base_dir,
        scenario_dir=sc_root / row["scenario_id"],
        saveint_seconds=300.0,
        massint_seconds=300.0,
    )
print(f"Generated {len(df)} NYC scenarios (1.0-1.5h each).")
