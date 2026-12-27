"""Unit and contract tests for TV2 preprocessing pipeline."""

from __future__ import annotations

from unittest.mock import Mock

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
from src.preprocessing.config import DAILY_CONTRACT_COLUMNS, PreprocessConfig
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
    period_df = tv3["city_climate_profiles_by_period"]
    assert "period" in period_df.columns
    assert set(period_df["period"]) == {"2020-2024"}
    assert set(period_df.columns) - {"period", "year_start", "year_end"} == prof_cols

    tv4 = build_tv4_prediction_datasets(df_ext)
    pred = tv4["daily_prediction_dataset"]
    # For each city, the last day (2024-12-31) MUST have NA rain_tomorrow (no leakage from next city)
    for cid in ("ha_noi", "da_nang"):
        sub = pred[pred["city_id"] == cid].sort_values("date")
        assert pd.isna(sub.iloc[-1]["rain_tomorrow"])
        assert int(sub.iloc[0]["rain_tomorrow"]) == 1


def _mock_pipeline_inputs(monkeypatch, frame, locations):
    from src.preprocessing import pipeline

    monkeypatch.setattr(pipeline, "load_locations", Mock(return_value=locations))
    monkeypatch.setattr(
        pipeline, "load_hourly_dataset",
        Mock(return_value=(frame, {"dataset_version": "test_v1"})),
    )
    return pipeline


@pytest.mark.parametrize(
    "defect",
    ["duplicate", "null_rain", "null_temperature", "null_timestamp", "null_location", "null_version"],
)
def test_pipeline_rejects_invalid_hourly_before_aggregation_or_export(monkeypatch, tmp_path, defect):
    frame = _sample_hourly()
    if defect == "duplicate":
        frame = pd.concat([frame, frame.iloc[[2]]], ignore_index=True)
    else:
        column = {
            "null_rain": "total_precipitation_mm",
            "null_temperature": "temperature_2m_c",
            "null_timestamp": "timestamp_utc",
            "null_location": "location_id",
            "null_version": "dataset_version",
        }[defect]
        frame.loc[0, column] = None
    pipeline = _mock_pipeline_inputs(monkeypatch, frame, _sample_locations())
    aggregate = Mock()
    export = Mock()
    monkeypatch.setattr(pipeline, "aggregate_to_daily", aggregate)
    monkeypatch.setattr(pipeline, "export_all_outputs", export)

    with pytest.raises(ValueError, match="Duplicate|Null values in required hourly"):
        pipeline.run_preprocessing_pipeline(PreprocessConfig(output_dir=tmp_path / "out"))
    aggregate.assert_not_called()
    export.assert_not_called()
    assert not (tmp_path / "out").exists()


@pytest.fixture(scope="module")
def official_hourly():
    """One synthetic city covering all source UTC hours, including 2025 spillover."""
    timestamps = pd.date_range("2010-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    template = _sample_hourly().iloc[1].to_dict()
    frame = pd.DataFrame(template, index=range(len(timestamps)))
    frame["timestamp_utc"] = timestamps
    frame["cin_j_kg"] = np.nan  # Optional physical missingness must remain acceptable.
    return frame


@pytest.mark.parametrize("defect", ["hour", "day", "year", "first_year", "last_year", "first_hour", "last_hour", "off_grid"])
def test_pipeline_rejects_incomplete_hourly_calendar(monkeypatch, tmp_path, official_hourly, defect):
    timestamps = official_hourly["timestamp_utc"]
    if defect == "off_grid":
        frame = official_hourly.copy()
        index = frame.index[len(frame) // 2]
        frame.loc[index, "timestamp_utc"] += pd.Timedelta(minutes=30)
    else:
        if defect == "hour":
            missing = timestamps.eq(pd.Timestamp("2020-06-15 10:00", tz="UTC"))
        elif defect == "day":
            missing = timestamps.dt.tz_convert("Asia/Ho_Chi_Minh").dt.date == pd.Timestamp("2020-06-15").date()
        elif defect in ("year", "first_year", "last_year"):
            year = {"year": 2015, "first_year": 2010, "last_year": 2024}[defect]
            missing = timestamps.dt.year == year
        else:
            stamp = "2010-01-01 00:00" if defect == "first_hour" else "2024-12-31 16:00"
            missing = timestamps.eq(pd.Timestamp(stamp, tz="UTC"))
        frame = official_hourly.loc[~missing]
    pipeline = _mock_pipeline_inputs(monkeypatch, frame, _sample_locations().iloc[[0]])
    export = Mock()
    monkeypatch.setattr(pipeline, "export_all_outputs", export)

    with pytest.raises(ValueError, match="Hourly calendar coverage"):
        pipeline.run_preprocessing_pipeline(PreprocessConfig(output_dir=tmp_path / "out"))
    export.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_pipeline_accepts_documented_boundary_and_exports_readable_tv4(
    monkeypatch, tmp_path, official_hourly,
):
    from src.prediction.config import TV2_PREDICTION_DATASET_COLUMNS
    from src.prediction.data_loader import load_daily_prediction_dataset

    pipeline = _mock_pipeline_inputs(monkeypatch, official_hourly, _sample_locations().iloc[[0]])
    result = pipeline.run_preprocessing_pipeline(
        PreprocessConfig(output_dir=tmp_path, build_tv3=False),
    )
    report = result["quality_report"]
    assert report["hourly_coverage"]["status"] == "PASSED"
    assert report["hourly_audit"]["missing_by_column"]["cin_j_kg"] == len(official_hourly)
    assert report["cleaning_log"]["rows_dropped_outside_range_spillover"] == 7
    assert report["daily_contract_validation"]["status"] == "PASSED"

    path = tmp_path / "tv4_prediction" / "daily_prediction_dataset.parquet"
    produced = pd.read_parquet(path)
    assert tuple(produced.columns) == TV2_PREDICTION_DATASET_COLUMNS
    assert len(produced) == len(pd.date_range("2010-01-01", "2024-12-31"))
    assert produced.iloc[0]["hours_in_day"] == 17
    assert produced.iloc[1:]["hours_in_day"].eq(24).all()
    assert str(produced.iloc[-1]["date"]) == "2024-12-31"
    assert pd.isna(produced.iloc[-1]["rain_tomorrow"])
    # Dev loader reads only <= 2023, never evaluating the real holdout.
    consumed = load_daily_prediction_dataset(path, "test_v1")
    assert str(consumed["obs_date"].max()) == "2023-12-31"


def test_daily_contract_can_require_complete_official_calendar():
    clean, _ = clean_hourly_dataframe(_sample_hourly())
    daily, _ = aggregate_to_daily(clean, _sample_locations())
    # Existing generic helper remains usable for small fixtures.
    assert validate_daily_contract(daily, "test_v1", 2)["status"] == "PASSED"
    with pytest.raises(ValueError, match="daily calendar coverage"):
        validate_daily_contract(
            daily, "test_v1", 2,
            expected_start_date="2010-01-01", expected_end_date="2024-12-31",
            expected_city_ids=set(_sample_locations()["city_id"]),
        )


def test_daily_contract_rejects_one_city_gap_even_when_global_dates_are_complete():
    clean, _ = clean_hourly_dataframe(_sample_hourly())
    daily, _ = aggregate_to_daily(clean, _sample_locations())
    full = pd.concat([daily.assign(date=day.date()) for day in pd.date_range("2020-01-01", "2020-01-03")])
    gap = full.loc[~((full["city_id"] == "ha_noi") & (full["date"] == pd.Timestamp("2020-01-02").date()))]
    with pytest.raises(ValueError, match="ha_noi: daily calendar coverage"):
        validate_daily_contract(
            gap, "test_v1", 2,
            expected_start_date="2020-01-01", expected_end_date="2020-01-03",
        )


def test_tv4_labels_do_not_jump_over_missing_calendar_day():
    clean, _ = clean_hourly_dataframe(_sample_hourly())
    _, extended = aggregate_to_daily(clean, _sample_locations())
    consecutive = pd.concat([
        extended.assign(date=day.date(), precipitation_sum=float(day.day))
        for day in pd.date_range("2024-12-28", "2024-12-31")
    ], ignore_index=True)
    gap = consecutive.loc[
        ~((consecutive["city_id"] == "ha_noi") & (consecutive["date"] == pd.Timestamp("2024-12-29").date()))
    ]
    prediction = build_tv4_prediction_datasets(gap)["daily_prediction_dataset"].set_index(["city_id", "date"])
    before_gap = prediction.loc[("ha_noi", pd.Timestamp("2024-12-28").date())]
    assert pd.isna(before_gap["rain_tomorrow"])
    assert pd.isna(before_gap["rain_tomorrow_precip_mm"])
    assert prediction.loc[("da_nang", pd.Timestamp("2024-12-28").date()), "rain_tomorrow_precip_mm"] == 29.0
    assert prediction.loc[("ha_noi", pd.Timestamp("2024-12-30").date()), "rain_tomorrow_precip_mm"] == 31.0
    with pytest.raises(ValueError, match="Duplicate"):
        build_tv4_prediction_datasets(pd.concat([consecutive, consecutive.iloc[[0]]]))
