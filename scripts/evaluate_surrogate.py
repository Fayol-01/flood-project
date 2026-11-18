#!/usr/bin/env python3
"""Evaluate trained surrogate model and generate ground truth vs prediction comparison plots."""

import argparse
import json
import logging
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.surrogate.dataset import FloodDataset
from src.surrogate.fno import FloodFNO2d
from src.surrogate.predict import autoregressive_rollout, evaluate
from src.surrogate.unet import FloodUNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_surrogate")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained surrogate model")
    parser.add_argument("--data-dir", type=str, default="data/training/thiruvananthapuram_central")
    parser.add_argument("--model-type", type=str, default="unet", choices=["unet", "fno"])
    parser.add_argument("--checkpoint", type=str, default="models/surrogate/unet/best.pt")
    parser.add_argument("--output-dir", type=str, default="outputs/surrogate_eval")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load norm stats
    norm_file = Path(args.checkpoint).parent / "norm_stats.json"
    norm_stats = {}
    if norm_file.exists():
        with open(norm_file, "r") as f:
            norm_stats = json.load(f)

    # Initialize model
    if args.model_type == "unet":
        model = FloodUNet(in_channels=5, out_channels=1, base_features=32)
    else:
        model = FloodFNO2d(in_channels=5, out_channels=1, modes1=16, modes2=16, width=32)

    if Path(args.checkpoint).exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        logger.info("Loaded model weights from %s", args.checkpoint)
    else:
        logger.warning("Checkpoint %s not found. Using untrained weights.", args.checkpoint)

    model = model.to(device)

    # Run evaluation on dataset
    dataset = FloodDataset(data_dir=data_dir, norm_stats=norm_stats)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    metrics = evaluate(model, loader, device=device)
    logger.info("Evaluation metrics on %d samples: %s", len(dataset), metrics)

    # Save metrics JSON
    with open(out_dir / f"metrics_{args.model_type}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Run autoregressive rollout on first scenario
    if dataset.scenario_ids:
        test_sc = dataset.scenario_ids[0]
        in_npz = np.load(data_dir / f"inputs_{test_sc}.npz")
        tgt_npz = np.load(data_dir / f"targets_{test_sc}.npz")

        dem = in_npz["dem"]
        manning = in_npz["manning"]
        infil = in_npz["infiltration"]
        rain = in_npz["rainfall"]
        true_depth = tgt_npz["water_depth"]  # (T, H, W)

        pred_depth = autoregressive_rollout(
            model=model,
            dem=dem,
            manning=manning,
            infiltration=infil,
            rainfall_series=rain,
            norm_stats=norm_stats,
            device=device,
        )

        # Plot peak comparison
        peak_idx = int(np.argmax(np.mean(true_depth, axis=(1, 2))))
        true_peak = true_depth[peak_idx]
        pred_peak = pred_depth[peak_idx]
        diff_peak = pred_peak - true_peak

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        vmax = max(float(true_peak.max()), float(pred_peak.max()), 0.5)

        im0 = axes[0].imshow(true_peak, cmap="Blues", vmin=0, vmax=vmax)
        axes[0].set_title(f"LISFLOOD-FP Ground Truth (t={peak_idx*5}m)")
        fig.colorbar(im0, ax=axes[0], label="Depth (m)")

        im1 = axes[1].imshow(pred_peak, cmap="Blues", vmin=0, vmax=vmax)
        axes[1].set_title(f"{args.model_type.upper()} Surrogate Prediction")
        fig.colorbar(im1, ax=axes[1], label="Depth (m)")

        v_err = max(0.1, float(np.max(np.abs(diff_peak))))
        im2 = axes[2].imshow(diff_peak, cmap="RdBu_r", vmin=-v_err, vmax=v_err)
        axes[2].set_title("Error Map (Pred - True)")
        fig.colorbar(im2, ax=axes[2], label="Error (m)")

        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])

        plt.tight_layout()
        plot_path = out_dir / f"rollout_comparison_{args.model_type}_{test_sc}.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        logger.info("Saved rollout comparison plot to %s", plot_path)


if __name__ == "__main__":
    main()
