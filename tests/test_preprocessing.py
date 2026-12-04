"""Unit and contract tests for TV2 preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.aggregator import (
    aggregate_to_daily,
    build_tv3_clustering_datasets,
    build_tv4_prediction_datasets,
    compute_meteorological_wind_direction,
)
from src.preprocessing.cleaner import clean_hourly_dataframe
from src.preprocessing.config import DAILY_CONTRACT_COLUMNS
from src.preprocessing.validator import validate_daily_contract


def _sample_locations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "city_id": "ha_noi",
                "display_name": "Hà Nội",
                "province_name": "Hà Nội",
                "latitude": 21.0,
                "longitude": 105.75,
                "elevation": 12.0,
                "region": "Đồng bằng sông Hồng",
                "geojson_name": "Ha Noi city",
            },
            {
                "city_id": "da_nang",
                "display_name": "Đà Nẵng",
                "province_name": "Đà Nẵng",
                "latitude": 16.0,
                "longitude": 108.25,
                "elevation": 8.0,
                "region": "Duyên hải Nam Trung Bộ",
                "geojson_name": "Da Nang city",
            },
        ]
    )


def _sample_hourly() -> pd.DataFrame:
    # 2024-12-30 17:00 UTC .. 2024-12-31 18:00 UTC
    # In Asia/Ho_Chi_Minh (+07:00): covers 2024-12-31 (24h) + 2025-01-01 00:00..01:00 (spillover)
    ts = pd.date_range("2024-12-30 17:00:00+00:00", "2024-12-31 18:00:00+00:00", freq="1h")
    rows = []
    for cid in ("ha_noi", "da_nang"):
        for i, t in enumerate(ts):
            rows.append(
                {
                    "timestamp_utc": t,
                    "location_id": cid,
                    "province_name": cid,
                    "representative_city": cid,
                    "grid_latitude": 21.0 if cid == "ha_noi" else 16.0,
                    "grid_longitude": 105.75 if cid == "ha_noi" else 108.25,
                    "temperature_2m_c": 20.0 + (i % 5),
                    "dewpoint_2m_c": 18.0,
                    "relative_humidity_2m_pct": 101.2 if i == 0 else 80.0,
                    "total_precipitation_mm": -0.0 if i == 0 else (0.5 if i == 2 else 0.05),
                    "surface_pressure_hpa": 1012.0,
                    "mean_sea_level_pressure_hpa": 1014.0,
                    "u_wind_10m_ms": -2.0,
                    "v_wind_10m_ms": -2.0,
                    "wind_speed_10m_ms": float(np.hypot(-2.0, -2.0)),
                    "wind_direction_10m_deg": 360.0 if i == 0 else 45.0,
                    "total_cloud_cover_fraction": 0.5,
                    "cape_j_kg": 100.0,
                    "total_column_water_vapour_kg_m2": 35.0,
                    "surface_solar_radiation_downwards_j_m2": 1e6,
                    "dataset_version": "test_v1",
                }
            )
    return pd.DataFrame(rows)


def test_wind_direction_convention():
    u = np.array([0.0, -1.0, 0.0, 1.0])
    v = np.array([-1.0, 0.0, 1.0, 0.0])
    dirs = compute_meteorological_wind_direction(u, v)
    assert np.allclose(dirs, [0.0, 90.0, 180.0, 270.0])


def test_cleaner_and_daily_contract():
    locs = _sample_locations()
    df_h = _sample_hourly()
    df_clean, log = clean_hourly_dataframe(df_h)

    assert log["rh_clipped_above_100"] == 2
    assert log["rows_dropped_outside_range_spillover"] == 4  # 2 hours * 2 cities on 2025-01-01
    assert df_clean["relative_humidity_2m_pct"].max() <= 100.0
    assert (df_clean["wind_direction_10m_deg"] < 360.0).all()

    df_daily, df_ext = aggregate_to_daily(df_clean, locs, precip_hour_threshold_mm=0.1)
    assert list(df_daily.columns) == list(DAILY_CONTRACT_COLUMNS)
    assert len(df_daily) == 2
    # Only hour i=2 has precip >= 0.1 mm (i=0 is 0.0, others are 0.05 trace)
    assert (df_daily["precipitation_hours"] == 1.0).all()
    assert np.isclose(df_daily["cloud_cover_mean"].iloc[0], 50.0)
    assert np.isclose(df_daily["wind_speed_max"].iloc[0], np.hypot(2.0, 2.0) * 3.6)

    res = validate_daily_contract(df_daily, expected_dataset_version="test_v1", expected_cities=2)
    assert res["status"] == "PASSED"


def test_validator_rejects_duplicates_and_bad_rh():
    locs = _sample_locations()
    df_clean, _ = clean_hourly_dataframe(_sample_hourly())
    df_daily, _ = aggregate_to_daily(df_clean, locs)

    bad_dup = pd.concat([df_daily, df_daily.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_daily_contract(bad_dup, "test_v1", 2)

    bad_rh = df_daily.copy()
    bad_rh.loc[0, "relative_humidity_mean"] = 100.5
    with pytest.raises(ValueError, match="outside \\[0, 100\\]"):
        validate_daily_contract(bad_rh, "test_v1", 2)


def test_tv3_excludes_geo_and_tv4_no_cross_city_leakage():
    locs = _sample_locations()
    # Build 2 consecutive days per city
    dates = pd.to_datetime(["2024-12-30", "2024-12-31"]).date
    rows = []
    for cid in ("ha_noi", "da_nang"):
        for idx, d in enumerate(dates):
            rows.append(
                {
                    "dataset_version": "test_v1",
                    "city_id": cid,
                    "date": d,
                    "latitude": 21.0,
                    "longitude": 105.75,
                    "elevation": 10.0,
                    "region": "Đồng bằng sông Hồng",
                    "temperature_mean": 22.0,
                    "temperature_min": 18.0,
                    "temperature_max": 26.0,
                    "relative_humidity_mean": 80.0,
                    "precipitation_sum": 0.0 if (cid == "ha_noi" and idx == 0) else 5.0,
                    "precipitation_hours": 2.0,
                    "wind_speed_max": 20.0,
                    "wind_direction": 90.0,
                    "wind_sin": 1.0,
                    "wind_cos": 0.0,
                    "pressure_mean": 1012.0,
                    "cloud_cover_mean": 60.0,
                    "month": 12,
                    "quarter": 4,
                    "day_of_year": 365 + idx,
                    "year": 2024,
                    "dewpoint_mean": 18.0,
                    "dewpoint_depression": 4.0,
                    "pressure_msl_mean": 1014.0,
                    "wind_speed_mean_kmh": 12.0,
                    "u_wind_mean_ms": -3.0,
                    "v_wind_mean_ms": 0.0,
                    "cape_max": 200.0,
                    "tcwv_mean": 30.0,
                    "solar_radiation_sum_mj": 12.0,
                    "hours_in_day": 24,
                }
            )
    df_ext = pd.DataFrame(rows)

    tv3 = build_tv3_clustering_datasets(df_ext, locs)
    prof_cols = set(tv3["city_climate_profiles"].columns)
    assert prof_cols.isdisjoint({"region", "latitude", "longitude", "elevation"})

    tv4 = build_tv4_prediction_datasets(df_ext)
    pred = tv4["daily_prediction_dataset"]
    # For each city, the last day (2024-12-31) MUST have NA rain_tomorrow (no leakage from next city)
    for cid in ("ha_noi", "da_nang"):
        sub = pred[pred["city_id"] == cid].sort_values("date")
        assert pd.isna(sub.iloc[-1]["rain_tomorrow"])
        assert int(sub.iloc[0]["rain_tomorrow"]) == 1
