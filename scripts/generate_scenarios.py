#!/usr/bin/env python3
"""CLI script to sample and generate simulation scenarios."""

import argparse
import logging
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.scenarios import build_scenario_files, sample_scenarios

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("generate_scenarios")


def main():
    parser = argparse.ArgumentParser(description="Generate Latin Hypercube flood scenarios")
    parser.add_argument("--count", "-n", type=int, default=25, help="Number of scenarios to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for LHS sampling")
    parser.add_argument(
        "--base-dir",
        type=str,
        default="data/processed/thiruvananthapuram_central",
        help="Directory containing base dem.asc, manning.asc, infiltration.asc",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/scenarios",
        help="Directory to save scenarios",
    )
    parser.add_argument("--prefix", type=str, default="sim", help="Scenario ID prefix")
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Sampling %d scenarios with seed %d...", args.count, args.seed)
    df = sample_scenarios(n=args.count, seed=args.seed, id_prefix=args.prefix)

    # Save scenario metadata table
    parquet_path = out_dir / f"scenario_params_{args.prefix}.parquet"
    csv_path = out_dir / f"scenario_params_{args.prefix}.csv"
    df.to_parquet(parquet_path)
    df.to_csv(csv_path, index=False)
    logger.info("Saved scenario parameters to %s and %s", parquet_path, csv_path)

    # Build directory for each scenario
    for _, row in df.iterrows():
        sc_id = row["scenario_id"]
        sc_dir = out_dir / sc_id
        build_scenario_files(
            scenario=row.to_dict(),
            base_processed_dir=base_dir,
            scenario_dir=sc_dir,
            saveint_seconds=300.0,
            massint_seconds=300.0,
        )

    logger.info("Successfully generated %d scenario directories in %s", len(df), out_dir)


if __name__ == "__main__":
    main()
