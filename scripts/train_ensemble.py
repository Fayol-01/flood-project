#!/usr/bin/env python3
"""CLI script to train a Deep Ensemble (K=5) and run Conformal Calibration."""

import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.surrogate.train import train_surrogate
from src.uncertainty.conformal import ConformalCalibrator
from src.uncertainty.ensemble import load_ensemble, predict_ensemble
from src.uncertainty.metrics import compute_coverage_and_width, compute_crps_gaussian

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_ensemble")


def main():
    parser = argparse.ArgumentParser(description="Train Deep Ensemble and calibrate conformal intervals")
    parser.add_argument("--k", type=int, default=5, help="Number of ensemble members")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs per member")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--data-dir", type=str, default="data/training/thiruvananthapuram_central")
    parser.add_argument("--output-dir", type=str, default="models/ensemble")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42 + i for i in range(args.k)]
    member_paths = []

    for idx, seed in enumerate(seeds):
        member_name = f"member_{idx+1}"
        member_dir = out_dir / member_name
        logger.info("=== Training Ensemble Member %d/%d (Seed %d) ===", idx + 1, args.k, seed)
        train_surrogate(
            data_dir=data_dir,
            model_type="unet",
            epochs=args.epochs,
            batch_size=8,
            lr=1e-3,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=seed,
            output_model_dir=out_dir,
            experiment_name="flood-ensemble",
        )
        # Move best model to member_dir
        member_dir.mkdir(parents=True, exist_ok=True)
        best_src = out_dir / "unet" / "best.pt"
        if best_src.exists():
            import shutil
            shutil.copy2(best_src, member_dir / "best.pt")
            shutil.copy2(out_dir / "unet" / "norm_stats.json", member_dir / "norm_stats.json")
            member_paths.append(member_dir / "best.pt")

    logger.info("Successfully trained all %d ensemble members.", len(member_paths))

    # Conformal calibration using held-out scenarios
    import torch
    import numpy as np

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_ensemble(member_paths, device=device)

    # Use first 3 scenarios for calibration check
    input_files = sorted(data_dir.glob("inputs_*.npz"))[:3]
    all_y_true = []
    all_means = []
    all_stds = []

    with open(member_paths[0].parent / "norm_stats.json", "r") as f:
        norm_stats = json.load(f)

    for inf in input_files:
        sc_id = inf.stem.replace("inputs_", "")
        tgt_file = data_dir / f"targets_{sc_id}.npz"
        in_npz = np.load(inf)
        tgt_npz = np.load(tgt_file)

        dem = in_npz["dem"]
        man = in_npz["manning"]
        inf_r = in_npz["infiltration"]
        rain = in_npz["rainfall"]
        depth = tgt_npz["water_depth"]

        dem_norm = (dem - norm_stats["dem"]["mean"]) / (norm_stats["dem"]["std"] + 1e-6)
        man_norm = man
        inf_norm = inf_r / 100.0

        for t in range(1, len(depth)):
            rain_norm = rain[t] / (norm_stats.get("rainfall", {}).get("max", 100.0) + 1e-6)
            depth_prev = depth[t-1]
            inp = np.stack([dem_norm, man_norm, inf_norm, rain_norm, depth_prev], axis=0)
            inp_t = torch.from_numpy(inp).unsqueeze(0).float().to(device)

            mean_t, std_t = predict_ensemble(models, inp_t)
            all_means.append(mean_t.squeeze().cpu().numpy())
            all_stds.append(std_t.squeeze().cpu().numpy())
            all_y_true.append(depth[t])

    y_true_arr = np.stack(all_y_true)
    mean_arr = np.stack(all_means)
    std_arr = np.stack(all_stds)

    calibrator = ConformalCalibrator(alpha=0.10)  # 90% confidence intervals
    q_val = calibrator.calibrate(y_true_arr, mean_arr, std_arr)
    calibrator.save(out_dir / "conformal_calibrator.json")

    lower, upper = calibrator.predict_interval(mean_arr, std_arr)
    metrics = compute_coverage_and_width(y_true_arr, lower, upper)
    crps = compute_crps_gaussian(y_true_arr, mean_arr, std_arr)
    metrics["crps"] = crps
    metrics["conformal_quantile"] = q_val

    with open(out_dir / "ensemble_uq_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Ensemble Uncertainty Metrics (Target 90%% coverage): %s", metrics)


if __name__ == "__main__":
    main()
