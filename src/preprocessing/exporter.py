"""Stage 6: Export validated datasets, TV3/TV4 directories, reports, and manifest."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    """Write parquet safely via temporary file and atomic replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(target)


def atomic_write_csv(df: pd.DataFrame, target: Path) -> None:
    """Write CSV safely via temporary file and atomic replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(target)


def atomic_write_json(payload: dict, target: Path) -> None:
    """Write JSON safely via temporary file and atomic replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(target)


def export_all_outputs(
    output_dir: Path,
    df_daily_contract: pd.DataFrame,
    df_daily_extended: pd.DataFrame,
    tv3_outputs: dict[str, pd.DataFrame] | None,
    tv4_outputs: dict[str, pd.DataFrame] | None,
    quality_report: dict,
    dataset_version: str,
) -> dict:
    """Write processed artifacts into standard, TV3, and TV4 folders with manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict] = []

    # 1. Core Data Contract output (task.md section 5.2)
    daily_path = output_dir / "weather_daily.parquet"
    atomic_write_parquet(df_daily_contract, daily_path)
    artifacts.append({"name": "weather_daily.parquet", "path": str(daily_path), "rows": len(df_daily_contract)})

    # Per-location coverage table for quality transparency
    coverage = (
        df_daily_extended.groupby(["city_id", "region"], as_index=False)
        .agg(
            days=("date", "count"),
            min_date=("date", "min"),
            max_date=("date", "max"),
            min_hours_in_day=("hours_in_day", "min"),
            max_hours_in_day=("hours_in_day", "max"),
            temp_mean=("temperature_mean", "mean"),
            precip_annual_approx=("precipitation_sum", lambda s: float(s.sum() / 15.0)),
        )
        .sort_values("city_id")
    )
    cov_path = output_dir / "location_coverage.csv"
    atomic_write_csv(coverage, cov_path)

    qr_path = output_dir / "quality_report.json"
    atomic_write_json(quality_report, qr_path)

    # 2. TV3 Clustering folder
    if tv3_outputs is not None:
        tv3_dir = output_dir / "tv3_clustering"
        tv3_dir.mkdir(parents=True, exist_ok=True)

        p_prof = tv3_dir / "city_climate_profiles.parquet"
        p_prof_csv = tv3_dir / "city_climate_profiles.csv"
        p_period = tv3_dir / "city_climate_profiles_by_period.parquet"
        p_period_csv = tv3_dir / "city_climate_profiles_by_period.csv"
        p_monthly = tv3_dir / "monthly_climatology.parquet"
        p_meta = tv3_dir / "city_metadata.csv"

        atomic_write_parquet(tv3_outputs["city_climate_profiles"], p_prof)
        atomic_write_csv(tv3_outputs["city_climate_profiles"], p_prof_csv)
        atomic_write_parquet(tv3_outputs["city_climate_profiles_by_period"], p_period)
        atomic_write_csv(tv3_outputs["city_climate_profiles_by_period"], p_period_csv)
        atomic_write_parquet(tv3_outputs["monthly_climatology"], p_monthly)
        atomic_write_csv(tv3_outputs["city_metadata"], p_meta)

        tv3_readme = tv3_dir / "README.md"
        tv3_readme.write_text(
            "# TV3 Clustering Inputs\n\n"
            f"- `dataset_version`: `{dataset_version}`\n"
            "- `city_climate_profiles.parquet` / `.csv`: 63-province climate features (2010–2024, excludes `region`, `latitude`, `longitude`, `elevation` so clustering does not leak geographic labels).\n"
            "- `city_climate_profiles_by_period.parquet` / `.csv`: Same 22 climate features computed separately for 3 five-year periods (`2010-2014`, `2015-2019`, `2020-2024`) to support TV3 temporal stability evaluation.\n"
            "- `monthly_climatology.parquet`: 63 provinces x 12 months climate normals.\n"
            "- `city_metadata.csv`: Geographic & administrative metadata for post-clustering interpretation and mapping.\n",
            encoding="utf-8",
        )
        for p in (p_prof, p_period, p_period_csv, p_monthly, p_meta):
            artifacts.append({"name": f"tv3_clustering/{p.name}", "path": str(p)})

    # 3. TV4 Prediction folder
    if tv4_outputs is not None:
        tv4_dir = output_dir / "tv4_prediction"
        tv4_dir.mkdir(parents=True, exist_ok=True)

        p_pred = tv4_dir / "daily_prediction_dataset.parquet"
        p_split = tv4_dir / "split_summary.csv"

        atomic_write_parquet(tv4_outputs["daily_prediction_dataset"], p_pred)
        atomic_write_csv(tv4_outputs["split_summary"], p_split)

        tv4_readme = tv4_dir / "README.md"
        tv4_readme.write_text(
            "# TV4 Rain Prediction Inputs\n\n"
            f"- `dataset_version`: `{dataset_version}`\n"
            "- `daily_prediction_dataset.parquet`: Time-ordered daily records per `city_id`, with `rain_today` and leakage-free per-city `rain_tomorrow` (`precipitation_sum >= 1.0 mm` next day).\n"
            "- `split` column follows `task.md`: `train` (2010–2021), `validation` (2022–2023), `test` (2024).\n"
            "- Note: The final date (`2024-12-31`) per city has `rain_tomorrow = <NA>`; filter `.dropna(subset=['rain_tomorrow'])` after computing `shift(1)` lag/rolling features.\n"
            "- `split_summary.csv`: Row counts and positive class balance per temporal split.\n",
            encoding="utf-8",
        )
        for p in (p_pred, p_split):
            artifacts.append({"name": f"tv4_prediction/{p.name}", "path": str(p)})

    # Compute checksums for manifest
    for item in artifacts:
        item["sha256"] = sha256_file(Path(item["path"]))

    manifest = {
        "dataset_version": dataset_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
    }
    atomic_write_json(manifest, output_dir / "manifest.json")
    return manifest
