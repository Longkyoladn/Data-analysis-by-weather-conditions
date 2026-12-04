"""CLI entry point to run the TV2 data preprocessing and standardization pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.config import (  # noqa: E402
    DEFAULT_HOURLY_DIR,
    DEFAULT_LOCATIONS_PATH,
    DEFAULT_OUTPUT_DIR,
    PRECIP_HOUR_THRESHOLD_MM,
    RAIN_DAY_THRESHOLD_MM,
    PreprocessConfig,
)
from src.preprocessing.pipeline import run_preprocessing_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TV2 ERA5 hourly->daily preprocessing and export TV3/TV4 datasets."
    )
    parser.add_argument("--hourly-dir", type=Path, default=DEFAULT_HOURLY_DIR)
    parser.add_argument("--locations-path", type=Path, default=DEFAULT_LOCATIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--precip-hour-threshold", type=float, default=PRECIP_HOUR_THRESHOLD_MM)
    parser.add_argument("--rain-day-threshold", type=float, default=RAIN_DAY_THRESHOLD_MM)
    parser.add_argument("--skip-tv3", action="store_true", help="Skip generating TV3 clustering outputs")
    parser.add_argument("--skip-tv4", action="store_true", help="Skip generating TV4 prediction outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PreprocessConfig(
        hourly_dir=args.hourly_dir,
        locations_path=args.locations_path,
        output_dir=args.output_dir,
        precip_hour_threshold_mm=args.precip_hour_threshold,
        rain_day_threshold_mm=args.rain_day_threshold,
        build_tv3=not args.skip_tv3,
        build_tv4=not args.skip_tv4,
    )
    result = run_preprocessing_pipeline(cfg)
    summary = {
        "dataset_version": result["quality_report"]["dataset_version"],
        "hourly_rows": result["quality_report"]["hourly_audit"]["total_rows"],
        "rh_clipped_gt_100": result["quality_report"]["cleaning_log"]["rh_clipped_above_100"],
        "daily_validation": result["quality_report"]["daily_contract_validation"],
        "artifacts_written": [a["name"] for a in result["manifest"]["artifacts"]],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
