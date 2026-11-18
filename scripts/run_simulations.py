#!/usr/bin/env python3
"""CLI script to run LISFLOOD-FP simulations in parallel."""

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation.runner import run_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_simulations")


def main():
    parser = argparse.ArgumentParser(description="Run LISFLOOD-FP scenarios in parallel")
    parser.add_argument(
        "--scenarios-dir",
        type=str,
        default="data/scenarios",
        help="Directory containing scenario folders",
    )
    parser.add_argument(
        "--binary",
        type=str,
        default="software/LISFLOOD-FP/build-cpu/lisflood",
        help="Path to lisflood executable",
    )
    parser.add_argument(
        "--workers",
        "-j",
        type=int,
        default=1,
        help="Number of parallel workers (default 1 to let OpenMP use all cores efficiently)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout in seconds per scenario",
    )
    parser.add_argument(
        "--log-csv",
        type=str,
        default="outputs/logs/solver_runs.csv",
        help="Path to output CSV log",
    )
    parser.add_argument("--force", action="store_true", help="Re-run already completed scenarios")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scenarios to run")
    args = parser.parse_args()

    sc_dir = Path(args.scenarios_dir)
    binary = Path(args.binary)

    if not binary.exists():
        logger.error("LISFLOOD-FP binary not found at %s", binary)
        sys.exit(1)

    # Collect subdirectories containing simulation.par
    scenario_dirs = sorted([d for d in sc_dir.iterdir() if d.is_dir() and (d / "simulation.par").exists()])
    if args.limit:
        scenario_dirs = scenario_dirs[:args.limit]

    logger.info("Found %d runnable scenario directories in %s", len(scenario_dirs), sc_dir)
    if not scenario_dirs:
        logger.warning("No scenarios found to run.")
        return

    df_results = run_all(
        scenario_dirs=scenario_dirs,
        lisflood_bin=binary,
        max_workers=args.workers,
        timeout_sec=args.timeout,
        force=args.force,
        log_csv_path=Path(args.log_csv),
    )

    passed = (df_results["status"].isin(["PASS", "ALREADY_COMPLETED"])).sum()
    logger.info("Simulation run finished: %d/%d successful.", passed, len(df_results))


if __name__ == "__main__":
    main()
