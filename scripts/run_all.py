"""
============================================================
MASTER ORCHESTRATION SCRIPT
Online Retail Analytics Project
============================================================
PURPOSE:
    Run all analytical pipeline modules in the correct dependency
    order. Each module is timed and any failure is logged with full
    traceback so debugging is straightforward.

EXECUTION ORDER:
    1. data_cleaning.py   ← prerequisite for all others
    2. eda.py
    3. rfm_analysis.py
    4. market_basket.py
    5. churn_prediction.py
    6. sales_forecasting.py
    7. business_insights.py  ← synthesises all previous outputs

USAGE:
    python scripts/run_all.py              # run all modules
    python scripts/run_all.py --skip-basket  # skip market basket (slow)

NOTES:
    • Run from the project root directory, not from scripts/
    • Place online_retail_II.xlsx in data/raw/ before running
    • Market basket analysis requires: pip install mlxtend
    • ARIMA forecasting requires:     pip install statsmodels
============================================================
"""

import argparse
import importlib.util
import logging
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
SCRIPTS    = BASE_DIR / "scripts"
LOGS_DIR   = BASE_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOGS_DIR / "run_all.log", mode="w"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ─── PIPELINE DEFINITION ─────────────────────────────────────────────────────
# Each entry: (module_filename, display_name, is_optional)
PIPELINE = [
    ("data_cleaning.py",    "Data Cleaning",          False),
    ("eda.py",              "Exploratory Data Analysis", False),
    ("rfm_analysis.py",     "RFM Segmentation",        False),
    ("market_basket.py",    "Market Basket Analysis",  True),   # requires mlxtend
    ("churn_prediction.py", "Churn Prediction",        False),
    ("sales_forecasting.py","Sales Forecasting",       True),   # requires statsmodels
    ("business_insights.py","Business Insights",       False),
]


def _run_module(script_path: Path, display_name: str) -> tuple:
    """
    Dynamically load and execute a script's main() function.
    Returns (success: bool, elapsed_seconds: float).
    """
    spec   = importlib.util.spec_from_file_location(script_path.stem, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    t0 = time.perf_counter()
    module.main()
    elapsed = time.perf_counter() - t0
    return True, elapsed


def run_pipeline(skip_optional: bool = False, skip_basket: bool = False) -> None:
    """
    Execute the full analytics pipeline.

    Parameters
    ----------
    skip_optional : bool
        Skip modules marked as optional (market basket, ARIMA).
    skip_basket : bool
        Skip market basket analysis specifically (it can be slow).
    """
    logger.info("=" * 70)
    logger.info("  RETAIL ANALYTICS PIPELINE — START")
    logger.info("  %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 70)

    summary = []
    pipeline_start = time.perf_counter()

    for filename, display_name, is_optional in PIPELINE:

        # Skip rules
        if skip_optional and is_optional:
            logger.info("  [SKIP] %s (optional module)", display_name)
            summary.append((display_name, "SKIPPED", 0.0))
            continue

        if skip_basket and filename == "market_basket.py":
            logger.info("  [SKIP] %s (--skip-basket flag)", display_name)
            summary.append((display_name, "SKIPPED", 0.0))
            continue

        script_path = SCRIPTS / filename
        if not script_path.exists():
            logger.error("  [MISSING] %s not found at %s", filename, script_path)
            summary.append((display_name, "MISSING", 0.0))
            continue

        logger.info("")
        logger.info("  ──────────────────────────────────────────────────")
        logger.info("  RUNNING: %s", display_name)
        logger.info("  ──────────────────────────────────────────────────")

        try:
            success, elapsed = _run_module(script_path, display_name)
            status = "OK"
            logger.info("  ✓ DONE: %s  (%.1fs)", display_name, elapsed)
        except FileNotFoundError as exc:
            elapsed = 0.0
            status  = "FAILED"
            logger.error("  ✗ FAILED: %s", display_name)
            logger.error("  %s", exc)
        except Exception:
            elapsed = 0.0
            status  = "FAILED"
            logger.error("  ✗ FAILED: %s", display_name)
            logger.error(traceback.format_exc())

        summary.append((display_name, status, elapsed))

        # If a non-optional module fails, abort — later modules depend on it
        if status == "FAILED" and not is_optional:
            logger.critical("  Non-optional module failed. Aborting pipeline.")
            break

    # ── Summary table ────────────────────────────────────────────────────────
    total_elapsed = time.perf_counter() - pipeline_start
    logger.info("")
    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE — SUMMARY")
    logger.info("=" * 70)
    logger.info("  %-30s  %-10s  %s", "Module", "Status", "Time")
    logger.info("  " + "─" * 52)

    n_ok      = 0
    n_failed  = 0
    n_skipped = 0

    for name, status, elapsed in summary:
        status_icon = {"OK": "✓", "FAILED": "✗", "SKIPPED": "–", "MISSING": "?"}.get(status, "?")
        time_str = f"{elapsed:.1f}s" if elapsed > 0 else "—"
        logger.info("  %s %-28s  %-10s  %s", status_icon, name, status, time_str)

        if status == "OK":      n_ok += 1
        elif status == "FAILED": n_failed += 1
        else:                    n_skipped += 1

    logger.info("  " + "─" * 52)
    logger.info("  Total time  : %.1fs", total_elapsed)
    logger.info("  Passed      : %d  |  Failed: %d  |  Skipped: %d",
                n_ok, n_failed, n_skipped)
    logger.info("=" * 70)

    if n_failed == 0:
        logger.info("")
        logger.info("  All outputs saved to: outputs/")
        logger.info("  Final report       : outputs/reports/final_business_insights.txt")
        logger.info("  Charts             : outputs/charts/")
        logger.info("  Models             : models/")
    else:
        logger.warning("")
        logger.warning("  %d module(s) failed. Check logs/ for details.", n_failed)

    sys.exit(0 if n_failed == 0 else 1)


# ─── CLI ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete Retail Analytics pipeline."
    )
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Skip optional modules (market basket, ARIMA forecasting).",
    )
    parser.add_argument(
        "--skip-basket",
        action="store_true",
        help="Skip market basket analysis only (it is the slowest step).",
    )
    args = parser.parse_args()
    run_pipeline(skip_optional=args.skip_optional, skip_basket=args.skip_basket)


if __name__ == "__main__":
    main()
