"""Stage 2 & 5: Data quality auditing and Data Contract invariant validation."""

from __future__ import annotations

import pandas as pd

from src.preprocessing.config import (
    DAILY_CONTRACT_COLUMNS,
    DATE_END,
    DATE_START,
    HOURLY_REQUIRED_COLUMNS,
    PRECIP_HOUR_THRESHOLD_MM,
    TARGET_TIMEZONE,
)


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


def validate_hourly_integrity(df_hourly: pd.DataFrame, locations: pd.DataFrame) -> dict:
    """Fail before cleaning/aggregation can conceal invalid source records."""
    missing_columns = set(HOURLY_REQUIRED_COLUMNS) - set(df_hourly.columns)
    if missing_columns:
        raise ValueError(f"Missing required hourly columns: {sorted(missing_columns)}")

    audit = audit_hourly_dataframe(df_hourly, locations)
    errors: list[str] = []
    if audit["duplicate_location_timestamp"]:
        errors.append(
            f"Duplicate (location_id, timestamp_utc) keys: {audit['duplicate_location_timestamp']}"
        )
    required_nulls = {
        col: count
        for col, count in audit["missing_by_column"].items()
        if col in HOURLY_REQUIRED_COLUMNS
    }
    if required_nulls:
        errors.append(f"Null values in required hourly columns: {required_nulls}")
    if audit["missing_locations"] or audit["unexpected_locations"]:
        errors.append(
            f"Location coverage mismatch: missing={audit['missing_locations']}, "
            f"unexpected={audit['unexpected_locations']}"
        )
    if errors:
        raise ValueError("Hourly integrity validation failed:\n- " + "\n- ".join(errors))
    return audit


def validate_hourly_coverage(df_clean: pd.DataFrame, locations: pd.DataFrame) -> dict:
    """Require every hour of the official local calendar after spillover removal.

    The source starts at 2010-01-01 00:00 UTC, so only the first local day
    intentionally has 17 hours (07:00..23:00). All later days require 24 hours.
    Compare per-city indexes rather than constructing a full city/hour product.
    """
    first_hour = pd.Timestamp(DATE_START, tz=TARGET_TIMEZONE) + pd.Timedelta(hours=7)
    last_hour = pd.Timestamp(DATE_END, tz=TARGET_TIMEZONE) + pd.Timedelta(hours=23)
    expected = pd.date_range(first_hour, last_hour, freq="h").tz_convert("UTC")
    by_city = df_clean.groupby("location_id")["timestamp_utc"]
    errors: list[str] = []
    for cid in locations["city_id"]:
        if cid not in by_city.groups:
            errors.append(f"{cid}: missing all {len(expected)} expected hours")
            continue
        actual = pd.DatetimeIndex(pd.to_datetime(by_city.get_group(cid), utc=True))
        missing = expected.difference(actual)
        unexpected = actual.difference(expected)
        duplicates = int(actual.duplicated().sum())
        if len(missing) or len(unexpected) or duplicates:
            errors.append(
                f"{cid}: missing_hours={len(missing)}, unexpected_hours={len(unexpected)}, "
                f"duplicate_hours={duplicates}; first missing={list(missing[:3])}"
            )
    unexpected_cities = set(by_city.groups) - set(locations["city_id"])
    if unexpected_cities:
        errors.append(f"Unexpected locations: {sorted(unexpected_cities)}")
    if errors:
        raise ValueError("Hourly calendar coverage validation failed:\n- " + "\n- ".join(errors))
    return {
        "status": "PASSED",
        "hours_per_city": len(expected),
        "date_range": [DATE_START, DATE_END],
        "first_local_day_hours": 17,
    }


def validate_daily_contract(
    df_daily: pd.DataFrame,
    expected_dataset_version: str,
    expected_cities: int,
    *,
    expected_start_date: str | None = None,
    expected_end_date: str | None = None,
    expected_city_ids: set[str] | None = None,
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

    if expected_city_ids is not None and set(df_daily["city_id"]) != expected_city_ids:
        errors.append("Daily city_id set does not match expected locations")

    # Generic unit helpers may validate small fixtures; orchestration supplies the
    # fixed official range so missing days/years cannot be exported as PASSED.
    if (expected_start_date is None) != (expected_end_date is None):
        raise ValueError("Both expected_start_date and expected_end_date are required")
    if expected_start_date is not None:
        expected_dates = pd.date_range(expected_start_date, expected_end_date, freq="D")
        if expected_dates.empty:
            raise ValueError("Expected daily calendar must not be empty")
        for cid, dates in df_daily.groupby("city_id")["date"]:
            actual = pd.DatetimeIndex(pd.to_datetime(dates))
            missing = expected_dates.difference(actual)
            unexpected = actual.difference(expected_dates)
            if len(missing) or len(unexpected):
                errors.append(
                    f"{cid}: daily calendar coverage mismatch: missing_days={len(missing)}, "
                    f"unexpected_days={len(unexpected)}"
                )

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
