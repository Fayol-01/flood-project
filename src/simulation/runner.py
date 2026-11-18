"""Parallel LISFLOOD-FP simulation runner with resume capability and metrics logging."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import logging
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional
import pandas as pd

logger = logging.getLogger(__name__)


def is_scenario_completed(scenario_dir: Path, min_output_files: int = 1) -> bool:
    """Check if a scenario has already completed successfully."""
    results_dir = scenario_dir / "results"
    if not results_dir.exists():
        return False
    # Check for presence of .wd or .mass files
    wd_files = list(results_dir.glob("*.wd"))
    mass_files = list(results_dir.glob("*.mass"))
    return len(wd_files) >= min_output_files and len(mass_files) >= 1


def run_scenario(
    scenario_dir: Path,
    lisflood_bin: Path,
    timeout_sec: int = 600,
    force: bool = False,
) -> Dict[str, Any]:
    """Execute a single LISFLOOD-FP scenario run.

    Args:
        scenario_dir: Path to directory containing simulation.par.
        lisflood_bin: Path to the lisflood executable.
        timeout_sec: Maximum execution time before timeout.
        force: If True, re-run even if already completed.

    Returns:
        Dictionary containing execution metadata:
        {scenario_id, status, wall_time_sec, return_code, n_outputs, error_msg}
    """
    scenario_dir = Path(scenario_dir)
    par_file = scenario_dir / "simulation.par"
    scenario_id = scenario_dir.name

    if not par_file.exists():
        return {
            "scenario_id": scenario_id,
            "status": "MISSING_PAR",
            "wall_time_sec": 0.0,
            "return_code": -1,
            "n_outputs": 0,
            "error_msg": f"Missing {par_file}",
        }

    if not force and is_scenario_completed(scenario_dir):
        wd_count = len(list((scenario_dir / "results").glob("*.wd")))
        logger.info("Scenario %s already completed (%d .wd files), skipping.", scenario_id, wd_count)
        return {
            "scenario_id": scenario_id,
            "status": "ALREADY_COMPLETED",
            "wall_time_sec": 0.0,
            "return_code": 0,
            "n_outputs": wd_count,
            "error_msg": "",
        }

    cmd = [str(lisflood_bin.resolve()), str(par_file.resolve())]
    start_time = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(scenario_dir),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.time() - start_time
        wd_count = len(list((scenario_dir / "results").glob("*.wd")))

        if proc.returncode == 0:
            status = "PASS"
            err = ""
        else:
            status = "FAIL"
            err = proc.stderr.strip() or proc.stdout.strip()

        return {
            "scenario_id": scenario_id,
            "status": status,
            "wall_time_sec": round(elapsed, 2),
            "return_code": proc.returncode,
            "n_outputs": wd_count,
            "error_msg": err[:500] if err else "",
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        return {
            "scenario_id": scenario_id,
            "status": "TIMEOUT",
            "wall_time_sec": round(elapsed, 2),
            "return_code": -1,
            "n_outputs": len(list((scenario_dir / "results").glob("*.wd"))),
            "error_msg": f"Timed out after {timeout_sec}s",
        }
    except Exception as exc:
        elapsed = time.time() - start_time
        return {
            "scenario_id": scenario_id,
            "status": "ERROR",
            "wall_time_sec": round(elapsed, 2),
            "return_code": -1,
            "n_outputs": 0,
            "error_msg": str(exc),
        }


def _worker_wrapper(args):
    return run_scenario(*args)


def run_all(
    scenario_dirs: List[Path],
    lisflood_bin: Path,
    max_workers: int = 1,
    timeout_sec: int = 600,
    force: bool = False,
    log_csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Execute multiple scenarios sequentially or in small parallel batches.

    Note: LISFLOOD-FP is compiled with OpenMP and internally multi-threads across
    all available CPU cores. Running with max_workers=1 allows OpenMP to saturate
    the cores with zero process thrashing, running each 1-4 hour simulation in ~3-8 seconds!
    """
    lisflood_bin = Path(lisflood_bin).resolve()
    records = []

    logger.info("Starting simulation batch of %d scenarios (workers=%d)...", len(scenario_dirs), max_workers)

    if max_workers == 1:
        # Sequential execution
        for sc_p in scenario_dirs:
            res = run_scenario(sc_p, lisflood_bin, timeout_sec=timeout_sec, force=force)
            records.append(res)
            logger.info(
                "[%s] %s in %.2fs (%d outputs)",
                res["status"],
                res["scenario_id"],
                res["wall_time_sec"],
                res["n_outputs"],
            )
    else:
        tasks = [(Path(d), lisflood_bin, timeout_sec, force) for d in scenario_dirs]
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_worker_wrapper, t): t[0].name for t in tasks}
            for future in as_completed(futures):
                sc_id = futures[future]
                try:
                    res = future.result()
                    records.append(res)
                    logger.info(
                        "[%s] %s in %.2fs (%d outputs)",
                        res["status"],
                        res["scenario_id"],
                        res["wall_time_sec"],
                        res["n_outputs"],
                    )
                except Exception as e:
                    logger.error("Failed executing %s: %s", sc_id, e)
                    records.append({
                        "scenario_id": sc_id,
                        "status": "EXCEPTION",
                        "wall_time_sec": 0.0,
                        "return_code": -1,
                        "n_outputs": 0,
                        "error_msg": str(e),
                    })

    df = pd.DataFrame(records)
    if log_csv_path:
        log_csv_path = Path(log_csv_path)
        log_csv_path.parent.mkdir(parents=True, exist_ok=True)
        if log_csv_path.exists():
            # Append / update
            existing = pd.read_csv(log_csv_path)
            combined = pd.concat([existing, df]).drop_duplicates(subset=["scenario_id"], keep="last")
            combined.to_csv(log_csv_path, index=False)
        else:
            df.to_csv(log_csv_path, index=False)
        logger.info("Saved solver run summary to %s", log_csv_path)

    return df
