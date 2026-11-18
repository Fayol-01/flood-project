#!/usr/bin/env python3
"""CLI script to parse simulation outputs into training tensors."""

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.parser import assemble_scenario_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("parse_outputs")


def main():
    parser = argparse.ArgumentParser(description="Parse completed simulation runs to training tensors")
    parser.add_argument(
        "--scenarios-dir",
        type=str,
        default="data/scenarios",
        help="Directory containing scenario folders",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default="data/processed/thiruvananthapuram_central",
        help="Directory with base dem.asc, manning.asc, infiltration.asc",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/training/thiruvananthapuram_central",
        help="Target directory for .npz tensors",
    )
    args = parser.parse_args()

    sc_dir = Path(args.scenarios_dir)
    base_dir = Path(args.base_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario_dirs = sorted([
        d for d in sc_dir.iterdir()
        if d.is_dir() and (d / "results").exists() and list((d / "results").glob("*.wd"))
    ])

    logger.info("Found %d completed scenarios to process.", len(scenario_dirs))
    success_count = 0
    for sd in scenario_dirs:
        try:
            in_p, tgt_p = assemble_scenario_dataset(
                scenario_dir=sd,
                base_processed_dir=base_dir,
                output_dir=out_dir,
            )
            success_count += 1
        except Exception as e:
            logger.error("Failed assembling scenario %s: %s", sd.name, e)

    logger.info("Successfully converted %d/%d scenarios to tensors in %s", success_count, len(scenario_dirs), out_dir)


if __name__ == "__main__":
    main()
