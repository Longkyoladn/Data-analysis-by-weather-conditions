"""Stage 3: Transparent, reproducible cleaning of hourly ERA5 records."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.config import DATE_END, DATE_START, TARGET_TIMEZONE


def clean_hourly_dataframe(df_hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean hourly dataframe without modifying source files on disk.

    Actions performed and logged:
    1. Convert `timestamp_utc` to `Asia/Ho_Chi_Minh` local time and extract `date`.
    2. Filter strictly to target calendar range [2010-01-01, 2024-12-31] in local time,
       logging boundary partial-day hours dropped from 2025-01-01 spillover.
    3. Clip `relative_humidity_2m_pct` to [0.0, 100.0] (fixes slight supersaturation > 100%).
    4. Normalize IEEE-754 negative zeros (-0.0 -> +0.0) on non-negative meteorological fields.
    5. Normalize `wind_direction_10m_deg` into [0.0, 360.0) and convert cloud cover to [0, 100]%.
    6. Preserve physical meteorological extremes (typhoons/heatwaves) without IQR removal.
    """
    df = df_hourly.copy()

    # 1. Timezone conversion UTC -> Asia/Ho_Chi_Minh
    ts_utc = pd.to_datetime(df["timestamp_utc"], utc=True)
    ts_local = ts_utc.dt.tz_convert(TARGET_TIMEZONE)
    df["timestamp_local"] = ts_local
    df["date"] = ts_local.dt.date

    start_date = pd.to_datetime(DATE_START).date()
    end_date = pd.to_datetime(DATE_END).date()
    in_range_mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    dropped_spillover = int((~in_range_mask).sum())
    df = df.loc[in_range_mask].copy()

    # 2. Fix relative humidity > 100% (or < 0%)
    rh_above_100 = int((df["relative_humidity_2m_pct"] > 100.0).sum())
    rh_below_0 = int((df["relative_humidity_2m_pct"] < 0.0).sum())
    df["relative_humidity_2m_pct"] = df["relative_humidity_2m_pct"].clip(lower=0.0, upper=100.0)

    # 3. Clip cloud cover fraction to [0, 1] and normalize -0.0 -> +0.0
    df["total_cloud_cover_fraction"] = df["total_cloud_cover_fraction"].clip(lower=0.0, upper=1.0)
    df["total_precipitation_mm"] = df["total_precipitation_mm"].clip(lower=0.0)
    df["wind_speed_10m_ms"] = df["wind_speed_10m_ms"].clip(lower=0.0)

    for col in ("total_precipitation_mm", "total_cloud_cover_fraction", "wind_speed_10m_ms", "wind_direction_10m_deg"):
        arr = df[col].to_numpy(copy=True)
        arr[arr == 0.0] = 0.0
        df[col] = arr

    # 4. Normalize wind direction strictly into [0, 360)
    df["wind_direction_10m_deg"] = np.mod(df["wind_direction_10m_deg"].to_numpy(), 360.0)
    # Handle float rounding edge where mod returns 360.0
    df.loc[df["wind_direction_10m_deg"] >= 360.0, "wind_direction_10m_deg"] = 0.0

    # 5. Derived clean hourly units aligned with daily contract
    df["wind_speed_10m_kmh"] = df["wind_speed_10m_ms"] * 3.6
    df["cloud_cover_pct"] = df["total_cloud_cover_fraction"] * 100.0
    df["solar_radiation_mj_m2"] = df["surface_solar_radiation_downwards_j_m2"].clip(lower=0.0) / 1e6

    # Verify expected hours on boundary dates
    hours_2010_01_01 = int((df["date"] == start_date).sum() / max(1, df["location_id"].nunique()))

    cleaning_log = {
        "timezone_converted_to": TARGET_TIMEZONE,
        "date_range": [DATE_START, DATE_END],
        "rows_dropped_outside_range_spillover": dropped_spillover,
        "rows_after_date_filter": int(len(df)),
        "first_day_hours_per_city_due_to_utc_offset": hours_2010_01_01,
        "rh_clipped_above_100": rh_above_100,
        "rh_clipped_below_0": rh_below_0,
        "outliers_removed_by_iqr": 0,
        "outlier_policy": "Preserved all natural meteorological extremes; inspected by province & season in 01_data_quality.ipynb",
    }
    return df, cleaning_log
