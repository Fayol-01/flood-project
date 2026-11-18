"""Training pipeline for flood surrogate models with MLflow tracking and physics loss."""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional
import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.surrogate.dataset import FloodDataset, compute_dataset_norm_stats
from src.surrogate.fno import FloodFNO2d
from src.surrogate.loss import PhysicsInformedLoss
from src.surrogate.predict import evaluate
from src.surrogate.unet import FloodUNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_surrogate")


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: PhysicsInformedLoss,
    device: torch.device,
    scaler: Optional[Any] = None,
) -> Dict[str, float]:
    model.train()
    total_loss, total_data, total_mass = 0.0, 0.0, 0.0
    n_batches = len(dataloader)

    for inputs, targets, meta in dataloader:
        inputs = inputs.to(device)    # (B, 5, H, W)
        targets = targets.to(device)  # (B, 1, H, W)

        optimizer.zero_grad()
        prev_depth = inputs[:, 4:5, :, :]
        rain_rate = inputs[:, 3:4, :, :] * 100.0   # unscaled for physics
        infil_rate = inputs[:, 2:3, :, :] * 100.0

        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                preds = model(inputs)
                loss, breakdown = criterion(preds, targets, prev_depth, rain_rate, infil_rate)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(inputs)
            loss, breakdown = criterion(preds, targets, prev_depth, rain_rate, infil_rate)
            loss.backward()
            optimizer.step()

        total_loss += breakdown["loss_total"]
        total_data += breakdown["loss_data"]
        total_mass += breakdown["loss_mass"]

    return {
        "train_loss": total_loss / max(1, n_batches),
        "train_data_loss": total_data / max(1, n_batches),
        "train_mass_loss": total_mass / max(1, n_batches),
    }


def train_surrogate(
    data_dir: Path,
    model_type: str = "unet",
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-3,
    alpha_data: float = 1.0,
    alpha_mass: float = 0.05,
    val_split: float = 0.2,
    seed: int = 42,
    output_model_dir: Path = Path("models/surrogate"),
    experiment_name: str = "flood-surrogate",
) -> Dict[str, float]:
    """Train surrogate model, log to MLflow, and save checkpoints."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using compute device: %s", device)

    # 1. Discover scenarios and split
    data_dir = Path(data_dir)
    input_files = sorted(data_dir.glob("inputs_*.npz"))
    scenario_ids = [f.stem.replace("inputs_", "") for f in input_files]

    if not scenario_ids:
        raise ValueError(f"No scenario .npz files found in {data_dir}")

    # Random split by scenario ID
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(scenario_ids).tolist()
    n_val = max(1, int(len(shuffled) * val_split))
    val_ids = shuffled[:n_val]
    train_ids = shuffled[n_val:]
    if not train_ids:
        train_ids = val_ids  # fallback for tiny dataset

    logger.info("Dataset split: %d train scenarios, %d val scenarios.", len(train_ids), len(val_ids))

    # 2. Compute normalization stats from train scenarios
    norm_stats = compute_dataset_norm_stats(data_dir, train_ids)
    output_model_dir = Path(output_model_dir) / model_type
    output_model_dir.mkdir(parents=True, exist_ok=True)
    with open(output_model_dir / "norm_stats.json", "w") as f:
        json.dump(norm_stats, f, indent=2)

    # 3. Create datasets and loaders
    train_dataset = FloodDataset(data_dir, scenario_ids=train_ids, norm_stats=norm_stats)
    val_dataset = FloodDataset(data_dir, scenario_ids=val_ids, norm_stats=norm_stats)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 4. Initialize model
    if model_type.lower() == "unet":
        model = FloodUNet(in_channels=5, out_channels=1, base_features=32).to(device)
    elif model_type.lower() == "fno":
        model = FloodFNO2d(in_channels=5, out_channels=1, modes1=16, modes2=16, width=32).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Initialized %s with %d trainable parameters.", model_type.upper(), n_params)

    # 5. Loss, optimizer, scheduler
    criterion = PhysicsInformedLoss(alpha_data=alpha_data, alpha_mass=alpha_mass)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # Note: GradScaler does not support ComplexFloat parameters used in FNO spectral weights
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and model_type.lower() != "fno" else None

    # 6. MLflow Tracking Setup (SQLite database backend)
    Path("outputs/tracking").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///outputs/tracking/mlflow.db")
    mlflow.set_experiment(experiment_name)

    best_val_loss = float("inf")
    best_metrics = {}

    with mlflow.start_run(run_name=f"{model_type}_{int(time.time())}"):
        mlflow.log_params({
            "model_type": model_type,
            "parameters": n_params,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "alpha_data": alpha_data,
            "alpha_mass": alpha_mass,
            "n_train_scenarios": len(train_ids),
            "n_val_scenarios": len(val_ids),
        })

        for epoch in range(1, epochs + 1):
            train_res = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
            val_metrics = evaluate(model, val_loader, device)
            val_loss = val_metrics["rmse"]

            scheduler.step()

            # MLflow logging
            mlflow.log_metrics({
                "epoch": epoch,
                "train_loss": train_res["train_loss"],
                "train_data_loss": train_res["train_data_loss"],
                "train_mass_loss": train_res["train_mass_loss"],
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_csi_05cm": val_metrics.get("csi_05cm", 0.0),
                "val_csi_15cm": val_metrics.get("csi_15cm", 0.0),
                "lr": scheduler.get_last_lr()[0],
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_metrics = val_metrics
                torch.save(model.state_dict(), output_model_dir / "best.pt")
                logger.info(
                    "Epoch %02d: New best val RMSE = %.4f m (CSI@15cm = %.3f)",
                    epoch,
                    val_metrics["rmse"],
                    val_metrics.get("csi_15cm", 0.0),
                )

        # Save final model
        torch.save(model.state_dict(), output_model_dir / "last.pt")
        mlflow.log_artifact(str(output_model_dir / "best.pt"))
        mlflow.log_artifact(str(output_model_dir / "norm_stats.json"))

    logger.info("Training complete for %s. Best val metrics: %s", model_type, best_metrics)
    return best_metrics


def main():
    parser = argparse.ArgumentParser(description="Train flood surrogate neural network")
    parser.add_argument("--data-dir", type=str, default="data/training/thiruvananthapuram_central")
    parser.add_argument("--model-type", type=str, default="unet", choices=["unet", "fno"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=str, default="models/surrogate")
    args = parser.parse_args()

    train_surrogate(
        data_dir=Path(args.data_dir),
        model_type=args.model_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_model_dir=Path(args.output_dir),
    )


if __name__ == "__main__":
    main()
