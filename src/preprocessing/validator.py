"""Stage 2 & 5: Data quality auditing and Data Contract invariant validation."""

from __future__ import annotations

import pandas as pd

from src.preprocessing.config import DAILY_CONTRACT_COLUMNS, PRECIP_HOUR_THRESHOLD_MM


def audit_hourly_dataframe(df_hourly: pd.DataFrame, locations: pd.DataFrame) -> dict:
    """Audit hourly ERA5 dataframe before cleaning and return structured diagnostics."""
    n_rows = int(len(df_hourly))
    dups = int(df_hourly.duplicated(subset=["location_id", "timestamp_utc"]).sum())

    missing_by_col = {
        col: int(cnt)
        for col, cnt in df_hourly.isna().sum().items()
        if cnt > 0
    }

    rh = df_hourly["relative_humidity_2m_pct"]
    precip = df_hourly["total_precipitation_mm"]
    wind = df_hourly["wind_speed_10m_ms"]
    cloud = df_hourly["total_cloud_cover_fraction"]
    wdir = df_hourly["wind_direction_10m_deg"]

    # Detect negative-zero IEEE-754 floats for reporting clarity
    neg_zero_counts = {}
    for col in ("total_precipitation_mm", "wind_direction_10m_deg", "total_cloud_cover_fraction"):
        if col in df_hourly.columns:
            arr = df_hourly[col].to_numpy()
            # signbit is True for -0.0 and negative numbers
            import numpy as np
            neg_zero_counts[col] = int(np.sum((arr == 0.0) & np.signbit(arr)))

    hourly_locs = set(df_hourly["location_id"].unique())
    expected_locs = set(locations["city_id"].unique())

    return {
        "total_rows": n_rows,
        "location_count": len(hourly_locs),
        "missing_locations": sorted(expected_locs - hourly_locs),
        "unexpected_locations": sorted(hourly_locs - expected_locs),
        "duplicate_location_timestamp": dups,
        "missing_by_column": missing_by_col,
        "timestamp_utc_min": str(df_hourly["timestamp_utc"].min()),
        "timestamp_utc_max": str(df_hourly["timestamp_utc"].max()),
        "anomalies": {
            "rh_gt_100_count": int((rh > 100.0).sum()),
            "rh_lt_0_count": int((rh < 0.0).sum()),
            "rh_max": float(rh.max()),
            "rh_min": float(rh.min()),
            "precip_lt_0_count": int((precip < 0.0).sum()),
            "precip_trace_drizzle_0_to_01mm_count": int(((precip > 0.0) & (precip < PRECIP_HOUR_THRESHOLD_MM)).sum()),
            "precip_measurable_ge_01mm_count": int((precip >= PRECIP_HOUR_THRESHOLD_MM).sum()),
            "wind_lt_0_count": int((wind < 0.0).sum()),
            "cloud_lt_0_or_gt_1_count": int(((cloud < 0.0) | (cloud > 1.0)).sum()),
            "wind_dir_out_of_range_count": int(((wdir < 0.0) | (wdir >= 360.0)).sum()),
            "negative_zero_counts": neg_zero_counts,
        },
    }


def validate_daily_contract(
    df_daily: pd.DataFrame,
    expected_dataset_version: str,
    expected_cities: int,
) -> dict:
    """Enforce all task.md section 5.2 Data Contract invariants. Raises ValueError on failure."""
    errors: list[str] = []

    if list(df_daily.columns) != list(DAILY_CONTRACT_COLUMNS):
        errors.append(
            f"Columns mismatch. Expected {list(DAILY_CONTRACT_COLUMNS)}, got {list(df_daily.columns)}"
        )

    if df_daily.isna().any().any():
        null_cols = df_daily.columns[df_daily.isna().any()].tolist()
        errors.append(f"Unexpected null values in columns: {null_cols}")

    versions = df_daily["dataset_version"].unique().tolist()
    if versions != [expected_dataset_version]:
        errors.append(f"dataset_version mismatch: expected {[expected_dataset_version]}, got {versions}")

    n_cities = df_daily["city_id"].nunique()
    if n_cities != expected_cities:
        errors.append(f"Expected {expected_cities} cities, got {n_cities}")

    dup_keys = int(df_daily.duplicated(subset=["city_id", "date"]).sum())
    if dup_keys > 0:
        errors.append(f"Duplicate (city_id, date) keys found: {dup_keys}")

    temp_violation = int(
        (
            (df_daily["temperature_min"] > df_daily["temperature_mean"] + 1e-5)
            | (df_daily["temperature_mean"] > df_daily["temperature_max"] + 1e-5)
        ).sum()
    )
    if temp_violation > 0:
        errors.append(f"Temperature invariant violated on {temp_violation} rows")

    for col in ("precipitation_sum", "precipitation_hours", "wind_speed_max"):
        neg_cnt = int((df_daily[col] < 0).sum())
        if neg_cnt > 0:
            errors.append(f"Negative values in {col}: {neg_cnt}")

    for col in ("relative_humidity_mean", "cloud_cover_mean"):
        out_cnt = int(((df_daily[col] < 0) | (df_daily[col] > 100)).sum())
        if out_cnt > 0:
            errors.append(f"{col} outside [0, 100]: {out_cnt}")

    wdir_out = int(((df_daily["wind_direction"] < 0) | (df_daily["wind_direction"] >= 360)).sum())
    if wdir_out > 0:
        errors.append(f"wind_direction outside [0, 360): {wdir_out}")

    if errors:
        raise ValueError("Daily Data Contract validation failed:\n- " + "\n- ".join(errors))

    return {
        "status": "PASSED",
        "rows": int(len(df_daily)),
        "cities": int(n_cities),
        "date_min": str(df_daily["date"].min()),
        "date_max": str(df_daily["date"].max()),
        "duplicate_keys": dup_keys,
        "all_invariants_verified": True,
    }
