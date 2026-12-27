"""Stage 4: Aggregate hourly weather data into daily datasets for TV2, TV3, and TV4."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.config import (
    DAILY_CONTRACT_COLUMNS,
    DRY_MONTH_THRESHOLD_MM,
    HEAVY_RAIN_DAY_THRESHOLD_MM,
    PRECIP_HOUR_THRESHOLD_MM,
    RAIN_DAY_THRESHOLD_MM,
    TEST_YEAR,
    TRAIN_END_YEAR,
    VAL_YEARS,
)


def compute_meteorological_wind_direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Compute meteorological wind direction (deg in [0, 360), direction FROM) from u, v components."""
    direction = np.mod(np.degrees(np.arctan2(-u, -v)), 360.0)
    direction[direction >= 360.0] = 0.0
    direction[direction == 0.0] = 0.0
    return direction


def aggregate_to_daily(
    df_clean: pd.DataFrame,
    locations: pd.DataFrame,
    precip_hour_threshold_mm: float = PRECIP_HOUR_THRESHOLD_MM,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate cleaned hourly data to daily resolution in Asia/Ho_Chi_Minh timezone.

    Returns:
        df_daily_contract: Exact 22-column DataFrame matching task.md section 5.2.
        df_daily_extended: Daily DataFrame including safe synoptic predictors for TV4 and EDA.
    """
    work = df_clean.copy()
    work["is_precip_hour"] = (work["total_precipitation_mm"] >= precip_hour_threshold_mm).astype(np.int8)

    grouped = work.groupby(["location_id", "date"], sort=True, as_index=False).agg(
        dataset_version=("dataset_version", "first"),
        hours_in_day=("temperature_2m_c", "count"),
        temperature_mean=("temperature_2m_c", "mean"),
        temperature_min=("temperature_2m_c", "min"),
        temperature_max=("temperature_2m_c", "max"),
        dewpoint_mean=("dewpoint_2m_c", "mean"),
        relative_humidity_mean=("relative_humidity_2m_pct", "mean"),
        precipitation_sum=("total_precipitation_mm", "sum"),
        precipitation_hours=("is_precip_hour", "sum"),
        wind_speed_max=("wind_speed_10m_kmh", "max"),
        wind_speed_mean_kmh=("wind_speed_10m_kmh", "mean"),
        u_wind_mean_ms=("u_wind_10m_ms", "mean"),
        v_wind_mean_ms=("v_wind_10m_ms", "mean"),
        pressure_mean=("surface_pressure_hpa", "mean"),
        pressure_msl_mean=("mean_sea_level_pressure_hpa", "mean"),
        cloud_cover_mean=("cloud_cover_pct", "mean"),
        cape_max=("cape_j_kg", "max"),
        tcwv_mean=("total_column_water_vapour_kg_m2", "mean"),
        solar_radiation_sum_mj=("solar_radiation_mj_m2", "sum"),
    )

    grouped = grouped.rename(columns={"location_id": "city_id"})

    # Circular vector-mean wind direction & cyclical encodings
    wind_dir = compute_meteorological_wind_direction(
        grouped["u_wind_mean_ms"].to_numpy(),
        grouped["v_wind_mean_ms"].to_numpy(),
    )
    wind_rad = np.deg2rad(wind_dir)
    grouped["wind_direction"] = wind_dir
    grouped["wind_sin"] = np.sin(wind_rad)
    grouped["wind_cos"] = np.cos(wind_rad)

    # Calendar features from local date
    dt_index = pd.to_datetime(grouped["date"])
    grouped["date"] = dt_index.dt.date
    grouped["month"] = dt_index.dt.month.astype(np.int32)
    grouped["quarter"] = dt_index.dt.quarter.astype(np.int32)
    grouped["day_of_year"] = dt_index.dt.dayofyear.astype(np.int32)
    grouped["year"] = dt_index.dt.year.astype(np.int32)

    # Derived thermodynamic predictor for EDA & TV4
    grouped["dewpoint_depression"] = grouped["temperature_mean"] - grouped["dewpoint_mean"]

    # Join static location metadata (latitude, longitude, elevation, region)
    loc_meta = locations[["city_id", "latitude", "longitude", "elevation", "region"]]
    merged = grouped.merge(loc_meta, on="city_id", how="left", validate="many_to_one")

    # Enforce float64 cleanliness & non-negative zero normalization
    merged["precipitation_hours"] = merged["precipitation_hours"].astype(np.float64)
    merged["precipitation_sum"] = merged["precipitation_sum"].clip(lower=0.0)
    merged["wind_speed_max"] = merged["wind_speed_max"].clip(lower=0.0)
    merged["relative_humidity_mean"] = merged["relative_humidity_mean"].clip(lower=0.0, upper=100.0)
    merged["cloud_cover_mean"] = merged["cloud_cover_mean"].clip(lower=0.0, upper=100.0)

    # Guarantee temperature invariant against any float32->float64 rounding drift
    merged["temperature_min"] = np.minimum(merged["temperature_min"], merged["temperature_mean"])
    merged["temperature_max"] = np.maximum(merged["temperature_max"], merged["temperature_mean"])

    merged = merged.sort_values(["city_id", "date"]).reset_index(drop=True)
    df_daily_contract = merged[list(DAILY_CONTRACT_COLUMNS)].copy()
    return df_daily_contract, merged


TV3_TEMPORAL_PERIODS: tuple[tuple[str, int, int], ...] = (
    ("2010-2014", 2010, 2014),
    ("2015-2019", 2015, 2019),
    ("2020-2024", 2020, 2024),
)


def _compute_climate_profile_and_monthly(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute city-level climate profiles (22 features) and 12-month climatology for a daily slice."""
    monthly_year = df.groupby(["city_id", "year", "month"], as_index=False).agg(
        monthly_precip_mm=("precipitation_sum", "sum"),
        monthly_temp_mean=("temperature_mean", "mean"),
        monthly_temp_min=("temperature_min", "mean"),
        monthly_temp_max=("temperature_max", "mean"),
        monthly_humidity_mean=("relative_humidity_mean", "mean"),
        monthly_wind_speed_max=("wind_speed_max", "mean"),
        monthly_wind_speed_mean=("wind_speed_mean_kmh", "mean"),
        monthly_u_wind=("u_wind_mean_ms", "mean"),
        monthly_v_wind=("v_wind_mean_ms", "mean"),
        monthly_pressure_mean=("pressure_mean", "mean"),
        monthly_pressure_msl_mean=("pressure_msl_mean", "mean"),
        monthly_cloud_cover_mean=("cloud_cover_mean", "mean"),
        monthly_rain_days=("is_rain_day", "sum"),
    )

    monthly_climatology = monthly_year.groupby(["city_id", "month"], as_index=False).agg(
        precip_mm=("monthly_precip_mm", "mean"),
        temp_mean=("monthly_temp_mean", "mean"),
        temp_min=("monthly_temp_min", "mean"),
        temp_max=("monthly_temp_max", "mean"),
        humidity_mean=("monthly_humidity_mean", "mean"),
        wind_speed_max=("monthly_wind_speed_max", "mean"),
        wind_speed_mean=("monthly_wind_speed_mean", "mean"),
        u_wind_mean=("monthly_u_wind", "mean"),
        v_wind_mean=("monthly_v_wind", "mean"),
        pressure_mean=("monthly_pressure_mean", "mean"),
        pressure_msl_mean=("monthly_pressure_msl_mean", "mean"),
        cloud_cover_mean=("monthly_cloud_cover_mean", "mean"),
        rain_days=("monthly_rain_days", "mean"),
    )
    monthly_climatology["wind_direction"] = compute_meteorological_wind_direction(
        monthly_climatology["u_wind_mean"].to_numpy(),
        monthly_climatology["v_wind_mean"].to_numpy(),
    )

    yearly = df.groupby(["city_id", "year"], as_index=False).agg(
        annual_precip_mm=("precipitation_sum", "sum"),
        annual_rain_days=("is_rain_day", "sum"),
        annual_heavy_rain_days=("is_heavy_rain_day", "sum"),
    )
    yearly_means = yearly.groupby("city_id", as_index=False).agg(
        precip_annual_mean_mm=("annual_precip_mm", "mean"),
        precip_annual_std_mm=("annual_precip_mm", "std"),
        rainy_days_per_year=("annual_rain_days", "mean"),
        heavy_rain_days_per_year=("annual_heavy_rain_days", "mean"),
    )

    def _seasonality_stats(sub: pd.DataFrame) -> pd.Series:
        p = sub["precip_mm"].to_numpy()
        p_sum = float(np.sum(p))
        top3_ratio = float(np.sort(p)[-3:].sum() / p_sum) if p_sum > 0 else 0.0
        # Walsh & Lawler (1981) Precipitation Seasonality Index: sum(|p_m - P/12|) / P
        si = float(np.sum(np.abs(p - (p_sum / 12.0))) / p_sum) if p_sum > 0 else 0.0
        dry_months = int(np.sum(p < DRY_MONTH_THRESHOLD_MM))
        temp_annual_range = float(sub["temp_mean"].max() - sub["temp_mean"].min())
        return pd.Series(
            {
                "top3_wettest_months_ratio": top3_ratio,
                "precip_seasonality_index": si,
                "dry_months_count": dry_months,
                "temp_annual_range": temp_annual_range,
            }
        )

    seasonal_stats = monthly_climatology.groupby("city_id", as_index=False).apply(
        _seasonality_stats, include_groups=False
    )

    daily_stats = df.groupby("city_id", as_index=False).agg(
        dataset_version=("dataset_version", "first"),
        temp_mean_annual=("temperature_mean", "mean"),
        temp_min_mean=("temperature_min", "mean"),
        temp_max_mean=("temperature_max", "mean"),
        diurnal_temp_range_mean=("diurnal_temp_range", "mean"),
        temp_std_daily=("temperature_mean", "std"),
        precip_std_daily=("precipitation_sum", "std"),
        humidity_mean_annual=("relative_humidity_mean", "mean"),
        wind_speed_mean_annual=("wind_speed_mean_kmh", "mean"),
        wind_speed_max_mean=("wind_speed_max", "mean"),
        wind_speed_max_p95=("wind_speed_max", lambda s: float(np.percentile(s, 95))),
        pressure_mean_annual=("pressure_mean", "mean"),
        cloud_cover_mean_annual=("cloud_cover_mean", "mean"),
        solar_radiation_daily_mean_mj=("solar_radiation_sum_mj", "mean"),
        tcwv_mean_annual=("tcwv_mean", "mean"),
    )

    profiles = (
        daily_stats.merge(yearly_means, on="city_id", how="inner")
        .merge(seasonal_stats, on="city_id", how="inner")
        .sort_values("city_id")
        .reset_index(drop=True)
    )
    return profiles, monthly_climatology


def build_tv3_clustering_datasets(
    df_daily_extended: pd.DataFrame,
    locations: pd.DataFrame,
    rain_day_threshold_mm: float = RAIN_DAY_THRESHOLD_MM,
) -> dict[str, pd.DataFrame]:
    """Build city-level climate profiles (full & 5-year periods) and monthly climatology for TV3.

    Per task.md section 8.4:
    - Clustering features exclude `region`, `latitude`, `longitude`, and `city_id` name bias.
    - Geographic metadata is separated cleanly into `city_metadata`.
    """
    df = df_daily_extended.copy()
    df["is_rain_day"] = (df["precipitation_sum"] >= rain_day_threshold_mm).astype(np.int32)
    df["is_heavy_rain_day"] = (df["precipitation_sum"] >= HEAVY_RAIN_DAY_THRESHOLD_MM).astype(np.int32)
    df["diurnal_temp_range"] = df["temperature_max"] - df["temperature_min"]

    profiles, monthly_climatology = _compute_climate_profile_and_monthly(df)

    # 5-year period slices for TV3 temporal stability audit (2010-2014, 2015-2019, 2020-2024)
    period_frames: list[pd.DataFrame] = []
    for period_label, y_start, y_end in TV3_TEMPORAL_PERIODS:
        sub = df[(df["year"] >= y_start) & (df["year"] <= y_end)]
        if sub.empty:
            continue
        p_prof, _ = _compute_climate_profile_and_monthly(sub)
        p_prof.insert(2, "period", period_label)
        p_prof.insert(3, "year_start", y_start)
        p_prof.insert(4, "year_end", y_end)
        period_frames.append(p_prof)

    profiles_by_period = (
        pd.concat(period_frames, ignore_index=True)
        if period_frames
        else pd.DataFrame(columns=["city_id", "dataset_version", "period", "year_start", "year_end"])
    )

    metadata = locations[
        ["city_id", "display_name", "province_name", "latitude", "longitude", "elevation", "region", "geojson_name"]
    ].sort_values("city_id").reset_index(drop=True)

    return {
        "city_climate_profiles": profiles,
        "city_climate_profiles_by_period": profiles_by_period,
        "monthly_climatology": monthly_climatology,
        "city_metadata": metadata,
    }


def build_tv4_prediction_datasets(
    df_daily_extended: pd.DataFrame,
    rain_day_threshold_mm: float = RAIN_DAY_THRESHOLD_MM,
) -> dict[str, pd.DataFrame]:
    """Build clean time-ordered daily dataset and temporal split summary for TV4.

    Target `rain_tomorrow` requires the next calendar day within the same city.
    """
    df = df_daily_extended.sort_values(["city_id", "date"]).reset_index(drop=True).copy()
    df["rain_today"] = (df["precipitation_sum"] >= rain_day_threshold_mm).astype(np.int8)

    if df.duplicated(["city_id", "date"]).any():
        raise ValueError("Duplicate (city_id, date) keys in TV4 prediction input")
    # A group shift is safe only when the following row is exactly tomorrow.
    by_city = df.groupby("city_id", sort=False)
    next_date = pd.to_datetime(by_city["date"].shift(-1))
    is_tomorrow = next_date.eq(pd.to_datetime(df["date"]) + pd.Timedelta(days=1))
    next_day_precip = by_city["precipitation_sum"].shift(-1).where(is_tomorrow)
    df["rain_tomorrow_precip_mm"] = next_day_precip
    df["rain_tomorrow"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    valid_target = next_day_precip.notna()
    df.loc[valid_target, "rain_tomorrow"] = (next_day_precip[valid_target] >= rain_day_threshold_mm).astype("Int8")

    # Temporal split tags aligned with task.md section 9.4
    conditions = [
        df["year"] <= TRAIN_END_YEAR,
        df["year"].isin(VAL_YEARS),
        df["year"] == TEST_YEAR,
    ]
    choices = ["train", "validation", "test"]
    df["split"] = np.select(conditions, choices, default="other")

    ordered_cols = list(DAILY_CONTRACT_COLUMNS) + [
        "year",
        "dewpoint_mean",
        "dewpoint_depression",
        "pressure_msl_mean",
        "wind_speed_mean_kmh",
        "cape_max",
        "tcwv_mean",
        "solar_radiation_sum_mj",
        "hours_in_day",
        "rain_today",
        "rain_tomorrow_precip_mm",
        "rain_tomorrow",
        "split",
    ]
    df_pred = df[ordered_cols].copy()

    # Summarize splits for rows that have a valid rain_tomorrow target
    labeled = df_pred[df_pred["rain_tomorrow"].notna()].copy()
    labeled["rain_tomorrow_int"] = labeled["rain_tomorrow"].astype(int)
    split_summary = (
        labeled.groupby("split", as_index=False)
        .agg(
            rows=("rain_tomorrow_int", "count"),
            cities=("city_id", "nunique"),
            date_min=("date", "min"),
            date_max=("date", "max"),
            rain_positive_count=("rain_tomorrow_int", "sum"),
            rain_positive_rate=("rain_tomorrow_int", "mean"),
        )
        .sort_values("date_min")
        .reset_index(drop=True)
    )

    return {
        "daily_prediction_dataset": df_pred,
        "split_summary": split_summary,
    }
