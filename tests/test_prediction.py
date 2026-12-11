"""TV4 contract tests using generated data and offline artifacts."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta
from functools import partial
from itertools import permutations
from threading import Barrier, Event
from unittest.mock import Mock

import pytest


VERSION = "synthetic_tv4_v1"
MODEL_VERSION = "synthetic_model_v1"
CITIES = ("city_a", "city_b")
CORE_KEY = "a" * 64
VAL_KEY = "b" * 64
STAMP = "2024-01-01T00:00:00+00:00"
HISTORY_START = date(2023, 12, 24)
TEST_START = date(2024, 1, 1)
TEST_END = date(2024, 12, 31)
KEYS = ["city_id", "obs_date"]
MODEL_KEYS = ["dataset_version", *KEYS, "target_date"]
LABELS = ["target_date", "rain_tomorrow", "rain_tomorrow_precip_mm"]
EXTENDED_SOURCES = [
    "dewpoint_mean", "dewpoint_depression", "pressure_msl_mean",
    "wind_speed_mean_kmh", "cape_max", "tcwv_mean", "solar_radiation_sum_mj",
]


def _daily(start, end, cities=CITIES, *, extended=True):
    import pandas as pd

    rows = []
    for city_index, city in enumerate(cities):
        for day_index, stamp in enumerate(pd.date_range(start, end)):
            day = stamp.date()
            temp = 20.0 + city_index * 7 + day_index % 5
            rain = float((day_index + city_index) % 4)
            row = {
                "dataset_version": VERSION,
                "city_id": city,
                "obs_date": day,
                "region": "synthetic_region",
                "latitude": 21.0 + city_index,
                "longitude": 105.0,
                "elevation": 12.0,
                "hours_in_day": 24,
                "month": day.month,
                "quarter": stamp.quarter,
                "day_of_year": stamp.day_of_year,
                "temperature_mean": temp,
                "temperature_min": temp - 2,
                "temperature_max": temp + 3,
                "relative_humidity_mean": 70.0 + day_index % 6,
                "precipitation_sum": rain,
                "precipitation_hours": rain,
                "wind_speed_max": 15.0,
                "wind_sin": 1.0,
                "wind_cos": 0.0,
                "pressure_mean": 1012.0,
                "cloud_cover_mean": 55.0,
            }
            if extended:
                row.update(
                    dewpoint_mean=temp - 4,
                    dewpoint_depression=4.0,
                    pressure_msl_mean=1014.0,
                    wind_speed_mean_kmh=10.0,
                    cape_max=12.0,
                    tcwv_mean=25.0,
                    solar_radiation_sum_mj=3.0,
                )
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def dev_window():
    return {
        "train_end_date": date(2021, 12, 31),
        "val_start_date": date(2022, 1, 1),
        "val_end_date": date(2022, 1, 12),
        "test_start_date": date(2022, 1, 13),
    }


@pytest.fixture
def dev_daily(dev_window):
    return _daily(date(2021, 12, 18), dev_window["val_end_date"])


def _labeled_features(frame, profile="core"):
    from src.prediction.features import build_prediction_features
    from src.prediction.labeling import build_strict_next_day_label

    return build_prediction_features(
        build_strict_next_day_label(frame), feature_set=profile, include_label_cols=True,
    )


def _keys_sha256(frame):
    keys = frame.sort_values(KEYS)[KEYS].itertuples(index=False, name=None)
    content = "\n".join(f"{city},{day.isoformat()}" for city, day in keys)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _assert_date_normalization(frame):
    import pandas as pd
    from src.prediction.data_loader import normalize_obs_date_column

    raw = frame.rename(columns={"obs_date": "date"})
    normalized = normalize_obs_date_column(raw)
    pd.testing.assert_frame_equal(normalized[frame.columns], frame)
    assert "date" not in normalized
    assert all(type(value) is date for value in normalized["obs_date"])
    pd.testing.assert_frame_equal(normalize_obs_date_column(frame), frame)
    return raw


def _assert_dev_parquet_filter(tmp_path, monkeypatch):
    import pandas as pd
    import pyarrow as pa
    from src.prediction import data_loader

    day_end = date(2023, 12, 31)
    raw = pd.DataFrame({
        "dataset_version": [VERSION, VERSION],
        "city_id": [CITIES[0], CITIES[0]],
        "date": [day_end, TEST_START],
        "precipitation_sum": [0.0, 2.0],
    })
    mixed_path = tmp_path / "mixed.parquet"
    holdout_only_path = tmp_path / "synthetic_holdout_only.parquet"
    data_loader.pq.write_table(pa.Table.from_pandas(raw), mixed_path)
    data_loader.pq.write_table(pa.Table.from_pandas(raw.iloc[1:]), holdout_only_path)

    reads = Mock(wraps=data_loader.pq.read_table)
    monkeypatch.setattr(data_loader.pq, "read_table", reads)
    loaded = data_loader.load_daily_prediction_dataset(mixed_path, VERSION)
    empty = data_loader.load_daily_prediction_dataset(holdout_only_path, VERSION)
    assert loaded["obs_date"].tolist() == [day_end]
    assert empty.empty and "obs_date" in empty
    assert "date" not in loaded and "date" not in empty
    assert reads.call_count == 2
    for read in reads.call_args_list:
        assert ("date", "<=", day_end) in read.kwargs["filters"]

    reads.reset_mock()
    for invalid_window in (
        {"max_obs_date": None},
        {"max_obs_date": TEST_START},
        {"min_obs_date": TEST_START},
    ):
        with pytest.raises(ValueError):
            data_loader.load_daily_prediction_dataset(mixed_path, VERSION, **invalid_window)

    missing_version_path = tmp_path / "missing_version.parquet"
    data_loader.pq.write_table(pa.Table.from_pandas(raw.drop(columns="dataset_version")), missing_version_path)
    with pytest.raises(ValueError):
        data_loader.load_daily_prediction_dataset(missing_version_path, VERSION)
    reads.assert_not_called()

    earlier = date(2023, 12, 30)
    dev = raw.assign(date=[day_end, earlier])
    for i, versions in enumerate(([VERSION, None], [VERSION, "other"], ["other", "other"])):
        invalid_path = tmp_path / f"invalid_version_{i}.parquet"
        data_loader.pq.write_table(pa.Table.from_pandas(dev.assign(dataset_version=versions)), invalid_path)
        with pytest.raises(ValueError):
            data_loader.load_daily_prediction_dataset(invalid_path, VERSION)


@pytest.mark.stage_data
def test_data_01_t006a_calendar_and_strict_next_day_label(tmp_path, monkeypatch):
    """TC-DATA-01: TC-LABEL-01/02 and executable T-006a interface checks."""
    import pandas as pd
    from src.prediction.data_loader import normalize_obs_date_column, validate_input_continuity
    from src.prediction.labeling import build_strict_next_day_label

    start, end = date(2020, 2, 27), date(2020, 3, 1)
    leap_day = date(2020, 2, 29)
    frame = _daily(start, end, extended=False)
    raw = _assert_date_normalization(frame)
    assert normalize_obs_date_column(raw.assign(obs_date=raw["date"]))["obs_date"].tolist() == frame["obs_date"].tolist()
    with pytest.raises(ValueError):
        normalize_obs_date_column(raw.assign(obs_date=start))
    for invalid_date in (None, True, 20200227, "not-a-date", datetime(2020, 2, 27, 1)):
        with pytest.raises(ValueError):
            normalize_obs_date_column(pd.DataFrame({"date": [invalid_date]}))
    _assert_dev_parquet_filter(tmp_path, monkeypatch)

    continuity = {
        "expected_cities": set(CITIES),
        "expected_start_date": start,
        "expected_end_date": end,
        "strict": True,
    }
    assert validate_input_continuity(raw, **continuity)["status"] == "PASSED"
    gap = frame.loc[~((frame["city_id"] == CITIES[0]) & (frame["obs_date"] == leap_day))]
    for broken in (
        gap,
        frame.loc[frame["city_id"] == CITIES[0]],
        frame.loc[frame["obs_date"] != start],
        frame.loc[frame["obs_date"] != end],
        pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
    ):
        with pytest.raises(ValueError):
            validate_input_continuity(broken, **continuity)

    gap_labels = build_strict_next_day_label(gap).set_index(KEYS)
    assert pd.isna(gap_labels.loc[(CITIES[0], date(2020, 2, 28)), "rain_tomorrow"])
    assert pd.isna(gap_labels.loc[(CITIES[0], date(2020, 2, 28)), "rain_tomorrow_precip_mm"])
    assert gap_labels.loc[(CITIES[1], date(2020, 2, 28)), "rain_tomorrow"] == 1

    boundary = frame.copy()
    boundary["precipitation_sum"] = [0.0, 0.99, 1.0, float("nan"), 8.0, 0.0, 0.0, 0.0]
    result = build_strict_next_day_label(boundary).set_index(KEYS)
    assert str(result["rain_tomorrow"].dtype) == "Int8"
    assert str(result["rain_tomorrow_precip_mm"].dtype) == "float64"
    assert result.loc[(CITIES[0], start), "rain_tomorrow"] == 0
    assert result.loc[(CITIES[0], start), "rain_tomorrow_precip_mm"] == 0.99
    assert result.loc[(CITIES[0], date(2020, 2, 28)), "rain_tomorrow"] == 1
    assert result.loc[(CITIES[0], date(2020, 2, 28)), "rain_tomorrow_precip_mm"] == 1.0
    assert result.loc[(CITIES[0], date(2020, 2, 28)), "target_date"] == leap_day
    for key in ((CITIES[0], leap_day), (CITIES[0], end), (CITIES[1], end)):
        assert pd.isna(result.loc[key, "rain_tomorrow"])
        assert pd.isna(result.loc[key, "rain_tomorrow_precip_mm"])
    with pytest.raises(ValueError):
        build_strict_next_day_label(boundary.assign(precipitation_sum=-0.01))


@pytest.mark.stage_data
def test_data_02_calendar_rolling_and_city_isolation():
    """TC-DATA-02: lag/rolling exclude today, tomorrow, other cities and gaps."""
    import pandas as pd
    from src.prediction.features import build_prediction_features

    frame = _daily(date(2021, 1, 1), date(2021, 1, 12))
    today = date(2021, 1, 9)
    key = (CITIES[0], today)
    rolled = [
        "precipitation_sum_lag1", "precipitation_sum_lag7",
        "precipitation_sum_roll_sum_3", "precipitation_sum_roll_mean_7",
    ]
    features = build_prediction_features(frame.sample(frac=1, random_state=42)).set_index(KEYS)
    past = frame.loc[
        (frame["city_id"] == CITIES[0]) & frame["obs_date"].between(today - timedelta(days=7), today - timedelta(days=1)),
        "precipitation_sum",
    ]
    assert features.loc[key, rolled].tolist() == [
        past.iloc[-1], past.iloc[0], past.iloc[-3:].sum(), past.mean(),
    ]
    for mask in (
        (frame["city_id"] == CITIES[0]) & (frame["obs_date"] == today),
        (frame["city_id"] == CITIES[0]) & (frame["obs_date"] == today + timedelta(days=1)),
        frame["city_id"] == CITIES[1],
    ):
        changed = frame.copy()
        changed.loc[mask, "precipitation_sum"] = 500.0
        changed_features = build_prediction_features(changed).set_index(KEYS)
        pd.testing.assert_series_equal(changed_features.loc[key, rolled], features.loc[key, rolled])

    assert not features.loc[CITIES[0], "history_complete"].iloc[:7].any()
    assert bool(features.loc[(CITIES[0], date(2021, 1, 8)), "history_complete"])
    missing_key = (CITIES[0], today - timedelta(days=3))
    gap = frame.set_index(KEYS).drop(index=missing_key).reset_index()
    gap_features = build_prediction_features(gap).set_index(KEYS)
    assert gap_features.index.tolist() == gap.sort_values(KEYS).set_index(KEYS).index.tolist()
    assert missing_key not in gap_features.index
    assert not bool(gap_features.loc[key, "history_complete"])
    assert pd.isna(gap_features.loc[key, "precipitation_sum_roll_sum_3"])
    assert bool(gap_features.loc[(CITIES[1], today), "history_complete"])


def _assert_xy(split, feature_names):
    import pandas as pd

    assert split["X"].columns.tolist() == [*MODEL_KEYS, *feature_names]
    assert str(split["y"].dtype) == "int8"
    assert split["y"].index.equals(pd.RangeIndex(len(split["X"])))
    assert split["X"].index.equals(split["y"].index)


@pytest.mark.stage_data
def test_data_03_isolate_dev_and_holdout_splits(tmp_path, monkeypatch, dev_daily, dev_window):
    """TC-DATA-03: separate windows, boundary removal, and clean inference matrices."""
    import pandas as pd
    from src.prediction.config import CORE_FEATURE_NAMES
    from src.prediction.splits import assign_strict_splits

    _assert_dev_parquet_filter(tmp_path, monkeypatch)
    names = list(CORE_FEATURE_NAMES)
    dev = _labeled_features(dev_daily)
    assert set(LABELS).issubset(dev.columns)
    assert max(dev["obs_date"]) < TEST_START
    pa_a = assign_strict_splits(dev, names, stage="dev", **dev_window)
    pa_b = assign_strict_splits(dev, names, stage="dev", drop_initial_days=7, **dev_window)
    assert pa_a["test"] is pa_a["inference_last_day"] is pa_a["test_key_sha256"] is None
    for split in (pa_a["train"], pa_a["val"], pa_b["train"], pa_b["val"]):
        _assert_xy(split, names)
    assert max(pa_a["train"]["X"]["target_date"]) <= dev_window["train_end_date"]
    assert min(pa_a["val"]["X"]["obs_date"]) == dev_window["val_start_date"]
    assert max(pa_a["val"]["X"]["target_date"]) <= dev_window["val_end_date"]
    assert pa_a["counts"]["dropped_cross_boundary_train"] == len(CITIES)
    assert pa_a["counts"]["dropped_cross_boundary_val"] == len(CITIES)
    assert pa_a["counts"]["dropped_initial_days_train"] == 8 * len(CITIES)
    assert pa_b["counts"]["dropped_initial_days_train"] == 7 * len(CITIES)
    assert len(pa_b["train"]["X"]) - len(pa_a["train"]["X"]) == len(CITIES)
    assert pa_a["val_key_sha256"] == pa_b["val_key_sha256"]
    first_days = dev_daily["obs_date"] == min(dev_daily["obs_date"])
    partial = dev_daily.copy()
    partial.loc[first_days, "hours_in_day"] = 17
    pa_b_partial = assign_strict_splits(
        _labeled_features(partial), names, stage="dev", drop_initial_days=7, **dev_window,
    )
    assert pa_b_partial["counts"]["dropped_partial_24h_train"] == len(CITIES)
    assert pa_b_partial["train_key_sha256"] == pa_a["train_key_sha256"]

    synthetic_end = date(2024, 1, 5)
    holdout = _labeled_features(_daily(HISTORY_START, synthetic_end))
    with pytest.raises(ValueError):
        assign_strict_splits(pd.concat([dev, holdout], ignore_index=True), names, stage="dev", **dev_window)
    for locked_key in (None, "invalid"):
        with pytest.raises(ValueError):
            assign_strict_splits(holdout, names, stage="test", locked_train_key_sha256=locked_key, test_end_date=synthetic_end)
    test = assign_strict_splits(holdout, names, stage="test", locked_train_key_sha256=CORE_KEY, test_end_date=synthetic_end)
    assert test["train"] is test["val"] is test["val_key_sha256"] is None
    assert test["train_key_sha256"] == CORE_KEY
    _assert_xy(test["test"], names)
    assert min(test["test"]["X"]["obs_date"]) == TEST_START
    assert max(test["test"]["X"]["target_date"]) == synthetic_end
    assert test["counts"]["history_only_rows"] == 8 * len(CITIES)
    inference = test["inference_last_day"]
    assert inference["y"] is None
    assert inference["X"].columns.tolist() == [*MODEL_KEYS, *names]
    assert inference["X"]["obs_date"].tolist() == [synthetic_end] * len(CITIES)


@pytest.mark.stage_data
def test_data_04_core_inference_from_eight_days():
    """TC-DATA-04: minimal CORE history accepts both date column names."""
    import pandas as pd
    from src.prediction.config import CORE_FEATURE_NAMES
    from src.prediction.features import build_single_city_inference_row

    latest = date(2021, 1, 8)
    frame = _daily(date(2021, 1, 1), latest, CITIES[:1], extended=False)
    frame.loc[frame["obs_date"] == latest, "precipitation_sum"] = 1.0
    assert set(EXTENDED_SOURCES).isdisjoint(frame)
    raw = _assert_date_normalization(frame)
    args = (CITIES[0], latest, VERSION)
    canonical = build_single_city_inference_row(frame, *args)
    pd.testing.assert_frame_equal(canonical, build_single_city_inference_row(raw, *args))
    assert list(canonical.columns) == [*MODEL_KEYS, *CORE_FEATURE_NAMES]
    assert len(CORE_FEATURE_NAMES) == 50 and len(canonical) == 1
    assert canonical[list(CORE_FEATURE_NAMES)].dtypes.astype(str).eq("float64").all()
    assert canonical.iloc[0]["rain_today"] == 1.0
    assert canonical.iloc[0]["target_date"] == latest + timedelta(days=1)
    assert {"rain_tomorrow", "rain_tomorrow_precip_mm"}.isdisjoint(canonical)


@pytest.mark.stage_data
def test_data_05_nonfinite_extended_cannot_shrink_cohort(dev_daily, dev_window):
    """TC-DATA-05: NaN in an EXTENDED input stops either split before fit."""
    import pandas as pd
    from src.prediction.config import CORE_FEATURE_NAMES, EXTENDED_FEATURE_NAMES
    from src.prediction.splits import assign_strict_splits

    core_names, extended_names = list(CORE_FEATURE_NAMES), list(EXTENDED_FEATURE_NAMES)
    clean = assign_strict_splits(_labeled_features(dev_daily), core_names, **dev_window)
    for split_name, day in (("train", date(2021, 12, 28)), ("val", date(2022, 1, 4))):
        bad = dev_daily.copy()
        bad.loc[(bad["city_id"] == CITIES[0]) & (bad["obs_date"] == day), "dewpoint_mean"] = float("nan")
        core, extended = _labeled_features(bad), _labeled_features(bad, "extended")
        flag_cols = [*KEYS, "history_complete", "window_all_24h"]
        pd.testing.assert_frame_equal(core[flag_cols], extended[flag_cols])
        key = (CITIES[0], day)
        assert bool(core.set_index(KEYS).loc[key, "features_all_finite"])
        assert not bool(extended.set_index(KEYS).loc[key, "features_all_finite"])
        core_split = assign_strict_splits(core, core_names, **dev_window)
        for subset in ("train", "val"):
            pd.testing.assert_frame_equal(core_split[subset]["X"], clean[subset]["X"])
        assert day in core_split[split_name]["X"]["obs_date"].values
        with pytest.raises(ValueError) as error:
            assign_strict_splits(extended, extended_names, **dev_window)
        assert split_name in str(error.value).lower()
        assert "dewpoint_mean" in str(error.value)


@pytest.mark.stage_data
def test_data_06_core_and_extended_keep_identical_key_hashes(dev_daily, dev_window):
    """TC-DATA-06: both profiles match independently computed cohort hashes."""
    import pandas as pd
    from src.prediction.config import CORE_FEATURE_NAMES, EXTENDED_FEATURE_NAMES
    from src.prediction.splits import assign_strict_splits

    core, extended = _labeled_features(dev_daily), _labeled_features(dev_daily, "extended")
    core_splits = assign_strict_splits(core, list(CORE_FEATURE_NAMES), **dev_window)
    expected = {}
    for split in ("train", "val"):
        expected[f"expected_{split}_key_sha256"] = _keys_sha256(core_splits[split]["X"])
        assert core_splits[f"{split}_key_sha256"] == expected[f"expected_{split}_key_sha256"]
    names = list(EXTENDED_FEATURE_NAMES)
    extended_splits = assign_strict_splits(extended, names, **dev_window, **expected)
    for split in ("train", "val"):
        assert extended_splits[f"{split}_key_sha256"] == core_splits[f"{split}_key_sha256"]
        pd.testing.assert_frame_equal(extended_splits[split]["X"][KEYS], core_splits[split]["X"][KEYS])
        with pytest.raises(ValueError, match="(?i)cohort key SHA-256 mismatch"):
            assign_strict_splits(extended, names, **dev_window, **(expected | {f"expected_{split}_key_sha256": "0" * 64}))



def _baseline_payload(train_count, train_key):
    return {
        "schema_version": "1.0",
        "dataset_version": VERSION,
        "created_at": STAMP,
        "train_row_count": train_count,
        "train_key_sha256": train_key,
        "majority_class": {"predicted_class": 1, "train_positive_rate": 0.75},
        "historical_prior": {
            "global_rate": 0.75,
            "by_city": dict.fromkeys(CITIES, 0.75),
            "by_city_month": {city: {str(month): 0.75 for month in range(1, 13)} for city in CITIES},
            "default_threshold": 0.5,
            "val_f1_optimal_threshold": 0.5,
        },
        "persistence": {
            "p_rain_given_rain_today_1": 0.75,
            "p_rain_given_rain_today_0": 0.50,
            "binary_rule": "rain_today",
        },
    }


@pytest.mark.stage_train
def test_train_01_fit_uses_train_only(tmp_path, dev_daily, dev_window):
    """TC-TRAIN-01: three baselines and a fitted LR ignore validation/holdout changes."""
    import numpy as np
    import pandas as pd
    from src.prediction import models
    from src.prediction.config import CORE_FEATURE_NAMES, EXTENDED_FEATURE_NAMES
    from src.prediction.splits import assign_strict_splits

    names = list(CORE_FEATURE_NAMES)
    core = _labeled_features(dev_daily)
    extended = assign_strict_splits(
        _labeled_features(dev_daily, "extended"), list(EXTENDED_FEATURE_NAMES), **dev_window,
    )
    holdout = _labeled_features(_daily(HISTORY_START, date(2024, 1, 6)))
    changed_holdout = holdout.assign(temperature_mean=-999.0, rain_tomorrow=1)
    changed_dev = core.copy()
    val_rows = changed_dev["obs_date"] >= dev_window["val_start_date"]
    changed_dev.loc[val_rows, "temperature_mean"] = 999.0
    changed_dev.loc[val_rows & changed_dev["rain_tomorrow"].notna(), "rain_tomorrow"] = 0

    def fit_snapshot(dev_features, holdout_features, path):
        combined = pd.concat([dev_features, holdout_features], ignore_index=True)
        dev_only = combined.loc[combined["obs_date"] < dev_window["test_start_date"]]
        splits = assign_strict_splits(dev_only, names, **dev_window)
        train = splits["train"]
        # T-008/T-009 entry points are provisional until the production signatures land.
        models.fit_baselines(train, output_path=path)
        candidate = models.fit_candidate(
            train, model_family="logistic_regression", hyperparams={"C": 1.0, "class_weight": None},
        )
        return train, json.loads(path.read_text(encoding="utf-8")), candidate

    train, baselines, fitted = fit_snapshot(core, holdout, tmp_path / "baselines_bundle.json")
    changed_train, changed_baselines, changed_fit = fit_snapshot(
        changed_dev, changed_holdout, tmp_path / "changed_baselines_bundle.json",
    )
    pd.testing.assert_frame_equal(train["X"], changed_train["X"])
    pd.testing.assert_series_equal(train["y"], changed_train["y"])
    assert baselines["dataset_version"] == VERSION
    assert baselines["train_row_count"] == len(train["X"]) == len(extended["train"]["X"])
    assert baselines["train_key_sha256"] == _keys_sha256(train["X"]) == extended["train_key_sha256"]
    y = train["y"]
    rain_today = train["X"]["rain_today"]
    majority = baselines["majority_class"]
    prior = baselines["historical_prior"]
    persistence = baselines["persistence"]
    assert majority["predicted_class"] == int(y.mean() >= 0.5)
    assert majority["train_positive_rate"] == pytest.approx(y.mean())
    assert prior["global_rate"] == pytest.approx(y.mean())
    for city in CITIES:
        assert prior["by_city"][city] == pytest.approx(y[train["X"]["city_id"] == city].mean())
    for today in (0, 1):
        assert persistence[f"p_rain_given_rain_today_{today}"] == pytest.approx(y[rain_today == today].mean())
    for name in ("majority_class", "persistence", "dataset_version", "train_row_count", "train_key_sha256"):
        assert changed_baselines[name] == baselines[name]
    for name in ("global_rate", "by_city", "by_city_month"):
        assert changed_baselines["historical_prior"][name] == prior[name]

    np.testing.assert_allclose(fitted["preprocessor"].mean_, train["X"][names].mean(), rtol=0, atol=1e-12)
    for part, attrs in (("preprocessor", ("mean_", "scale_")), ("model", ("coef_", "intercept_", "classes_"))):
        for attr in attrs:
            np.testing.assert_allclose(getattr(fitted[part], attr), getattr(changed_fit[part], attr), rtol=0, atol=1e-12)


@pytest.fixture
def candidates():
    import pandas as pd

    return pd.DataFrame([
        {
            "candidate_id": candidate_id,
            "feature_set_name": "core",
            "model_family": "logistic_regression",
            "class_weight": "none",
            "C": 1.0,
            "val_pr_auc": ap,
            "val_roc_auc": roc,
            "val_brier_score": 0.2,
            "train_key_sha256": CORE_KEY,
            "val_key_sha256": VAL_KEY,
            "train_row_count": 16,
            "val_row_count": 8,
        }
        for candidate_id, ap, roc in (("A", 0.7000, 0.810), ("B", 0.7015, 0.805), ("C", 0.7030, 0.800))
    ])


@pytest.mark.stage_select
def test_sel_01_order_independent_selection_and_ties(candidates):
    """TC-SEL-01: both max-anchored pools and deterministic final tie breaks."""
    import pandas as pd
    from src.prediction.evaluate import select_best_candidate, select_best_threshold

    for order in permutations(range(len(candidates))):
        winner = select_best_candidate(candidates.iloc[list(order)])
        assert winner["candidate_id"] == "B"
        assert (winner["pool_1_count"], winner["pool_2_count"]) == (2, 1)
        assert (winner["train_key_sha256"], winner["val_key_sha256"]) == (CORE_KEY, VAL_KEY)

    tied = candidates.assign(val_pr_auc=0.7, val_roc_auc=0.7)
    for order in permutations(range(len(tied))):
        winner = select_best_candidate(tied.iloc[list(order)])
        assert winner["candidate_id"] == "A"
        assert (winner["pool_1_count"], winner["pool_2_count"]) == (3, 3)
    sweeps = pd.DataFrame({"threshold": [0.55, 0.45], "f1": 0.6, "recall": 0.7, "precision": 0.6})
    assert select_best_threshold(sweeps)["threshold"] == 0.45
    assert select_best_threshold(sweeps.iloc[::-1])["threshold"] == 0.45


@pytest.mark.stage_select
def test_sel_02_strict_positive_tolerance_and_zero_tolerance(candidates):
    """TC-SEL-02: equality at positive tolerance is excluded, including 0.602/0.600."""
    import pandas as pd
    from src.prediction.evaluate import select_best_candidate, select_best_threshold

    for score, other, best, tolerance, count in (
        ("val_pr_auc", 0.700001, 0.702, 0.002, 2),
        ("val_pr_auc", 0.700, 0.702, 0.002, 1),
        ("val_pr_auc", 0.699999, 0.702, 0.002, 1),
        ("val_pr_auc", 0.600, 0.602, 0.002, 1),
        ("val_pr_auc", 0.701999, 0.702, 0.0, 1),
        ("val_pr_auc", 0.702, 0.702, 0.0, 2),
        ("val_roc_auc", 0.600001, 0.602, 0.002, 2),
        ("val_roc_auc", 0.600, 0.602, 0.002, 1),
        ("val_roc_auc", 0.601999, 0.602, 0.0, 1),
        ("val_roc_auc", 0.602, 0.602, 0.0, 2),
    ):
        frame = candidates.iloc[:2].assign(val_pr_auc=0.7, val_roc_auc=0.7)
        frame[score] = [other, best]
        tol_key, pool_key = (
            ("ap_tol", "pool_1_count") if score == "val_pr_auc" else ("roc_tol", "pool_2_count")
        )
        winner = select_best_candidate(frame, **{tol_key: tolerance})
        assert winner[pool_key] == count, (score, other, best, tolerance)
        if count == 1:
            assert winner["candidate_id"] == "B"

    for second, tolerance, expected_count, expected_threshold in (
        (0.7000001, 1e-6, 2, 0.6),
        (0.700000, 1e-6, 1, 0.4),
        (0.6999999, 1e-6, 1, 0.4),
        (0.700000999, 0.0, 1, 0.4),
        (0.700001, 0.0, 2, 0.6),
    ):
        sweep = pd.DataFrame({
            "threshold": [0.4, 0.6], "f1": [0.700001, second],
            "recall": [0.7, 0.9], "precision": [0.7, 0.6],
        })
        winner = select_best_threshold(sweep, f1_tol=tolerance)
        assert winner["pool_count"] == expected_count
        assert winner["threshold"] == expected_threshold


@pytest.mark.stage_select
def test_sel_03_reject_bad_metrics_profiles_and_hashes(candidates):
    """TC-SEL-03: official selection requires both hashes and valid metrics."""
    import pandas as pd
    from src.prediction.evaluate import select_best_candidate, select_best_threshold

    frame = candidates.assign(feature_set_name=["core", "extended", "core"])
    assert select_best_candidate(frame)["train_key_sha256"] == CORE_KEY
    for column, bad_values in {
        "val_pr_auc": (float("nan"), float("inf"), True, 1.01),
        "val_roc_auc": (float("nan"), float("inf"), False, -0.01),
        "val_brier_score": (float("nan"), float("inf"), True, -0.01, 1.01),
        "C": (0, -1, float("inf"), float("nan"), True),
        "feature_set_name": ("experimental_unverified_ssrd",),
        "candidate_id": ("",),
        "model_family": ("unknown",),
        "class_weight": ("unknown",),
    }.items():
        for value in bad_values:
            with pytest.raises(ValueError):
                select_best_candidate(frame.assign(**{column: value}))

    for key in ("ap_tol", "roc_tol"):
        for invalid in (-0.1, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                select_best_candidate(frame, **{key: invalid})
    with pytest.raises(ValueError):
        select_best_candidate(frame, require_cohort_hashes=1)

    hashes = ["train_key_sha256", "val_key_sha256"]
    for missing in ([hashes[0]], [hashes[1]], hashes):
        with pytest.raises(ValueError):
            select_best_candidate(frame.drop(columns=missing))
    metric_only = frame.drop(columns=hashes)
    assert select_best_candidate(metric_only, require_cohort_hashes=False)["candidate_id"] == "B"
    for column in hashes:
        for invalid in (None, "not-a-hash", "A" * 64, "9" * 63):
            poisoned = frame.assign(**{column: invalid})
            for require in (True, False):
                with pytest.raises(ValueError):
                    select_best_candidate(poisoned, require_cohort_hashes=require)
        changed = frame.copy()
        changed.loc[changed["feature_set_name"] == "extended", column] = "e" * 64
        with pytest.raises(ValueError):
            select_best_candidate(changed)
        with pytest.raises(ValueError):
            select_best_candidate(changed.drop(columns=[key for key in hashes if key != column]), require_cohort_hashes=False)

    sweep = pd.DataFrame({"threshold": [0.5], "f1": [0.6], "recall": [0.7], "precision": [0.5]})
    for column in ("f1", "recall", "precision", "threshold"):
        for invalid in (float("nan"), float("inf"), True, -0.01, 1.01):
            with pytest.raises(ValueError):
                select_best_threshold(sweep.assign(**{column: invalid}))
    for invalid in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            select_best_threshold(sweep, f1_tol=invalid)



def _write_json(path, contents):
    path.write_text(json.dumps(contents, sort_keys=True), encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_state(root):
    return {
        path.relative_to(root).as_posix(): None if path.is_dir() else _sha256(path)
        for path in root.rglob("*")
    }


def _model_bundle(feature_names):
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    sample = pd.DataFrame(0.0, index=range(4), columns=feature_names)
    sample["temperature_mean"] = [0.0, 1.0, 2.0, 3.0]
    preprocessor = StandardScaler().fit(sample)
    model = DecisionTreeClassifier(max_depth=1, random_state=42)
    model.fit(preprocessor.transform(sample), [0, 0, 1, 1])
    return {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "threshold": 0.5,
        "dataset_version": VERSION,
        "model_version": MODEL_VERSION,
        "created_at": STAMP,
        "schema_version": "1.0",
        "candidate_id": "synthetic_candidate",
        "feature_set_name": "core",
        "feature_dtypes": dict.fromkeys(feature_names, "float64"),
        "positive_class_label": 1,
        "rain_threshold_mm": 1.0,
        "history_window_days": 7,
        "require_full_24h": True,
        "train_row_count": 4,
        "train_key_sha256": CORE_KEY,
        "cutoff_convention": "synthetic_daily",
        "random_seed": 42,
        "git_commit": None,
        "library_versions": {},
    }


@pytest.fixture
def holdout_files(tmp_path, monkeypatch):
    from src.prediction import artifacts
    from src.prediction.config import CORE_FEATURE_NAMES

    def create(name):
        import pandas as pd

        root = tmp_path / name
        root.mkdir()
        registry = root / "registry"
        monkeypatch.setattr(artifacts, "DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR", registry)
        bundle = _model_bundle(list(CORE_FEATURE_NAMES))
        bundle_path = root / "rain_model_bundle.joblib"
        baselines_path = root / "baselines_bundle.json"
        lock_path = root / "locked_selection.json"
        artifacts.save_model_bundle(bundle, bundle_path)
        _write_json(baselines_path, _baseline_payload(bundle["train_row_count"], bundle["train_key_sha256"]))
        _write_json(lock_path, {
            "schema_version": "1.0",
            "lock_id": f"lock-{name}",
            "supersedes_lock_id": None,
            "dataset_version": VERSION,
            "model_version": MODEL_VERSION,
            "candidate_id": bundle["candidate_id"],
            "feature_set_name": bundle["feature_set_name"],
            "feature_names_sha256": hashlib.sha256("\n".join(bundle["feature_names"]).encode()).hexdigest(),
            "model_family": "decision_tree",
            "hyperparams": {"max_depth": 1, "min_samples_leaf": 1},
            "threshold": bundle["threshold"],
            "train_row_count": bundle["train_row_count"],
            "train_key_sha256": bundle["train_key_sha256"],
            "val_row_count": 3,
            "val_key_sha256": VAL_KEY,
            "val_metrics": {"pr_auc": 0.7, "roc_auc": 0.7, "f1": 0.7},
            "bundle_path_rel": bundle_path.name,
            "bundle_sha256": _sha256(bundle_path),
            "bundle_size_bytes": bundle_path.stat().st_size,
            "baselines_path_rel": baselines_path.name,
            "baselines_sha256": _sha256(baselines_path),
            "baselines_size_bytes": baselines_path.stat().st_size,
            "random_seed": 42,
            "locked_at_utc": STAMP,
            "approved_by_user": True,
        })
        loader = Mock(return_value=pd.DataFrame({"synthetic": [1]}))
        evaluator = Mock(side_effect=_write_holdout_stub)
        run_args = {
            "lock_path": lock_path,
            "bundle_path": bundle_path,
            "baselines_path": baselines_path,
            "dataset_path": root / "only_a_spy_reads_this.parquet",
            "output_dir": root / "out_a",
            "expected_dataset_version": VERSION,
            "loader_fn": loader,
            "evaluator_fn": evaluator,
        }
        return root, registry, run_args

    return create


def _write_holdout_stub(auth_ctx, df_holdout, output_dir):
    assert df_holdout["synthetic"].tolist() == [1]
    bundle = auth_ctx["bundle"]
    metrics = {
        "dataset_version": VERSION,
        "model_version": MODEL_VERSION,
        "candidate_id": bundle["candidate_id"],
        "threshold": bundle["threshold"],
    }
    _write_json(output_dir / "metrics.json", metrics)
    (output_dir / "metrics_by_city.csv").write_text(
        "city_id,n_samples\ncity_a,1\n", encoding="utf-8", newline="\n",
    )
    return {
        "metrics": metrics,
        "metrics_path_rel": "metrics.json",
        "artifact_paths_rel": ["metrics.json", "metrics_by_city.csv"],
    }


def _receipt_path(registry, lock_path):
    return registry / f"test_eval_receipt__{_sha256(lock_path)[:32]}.json"


def _seed_receipt(registry, args, status):
    from uuid import uuid4

    lock_path = args["lock_path"]
    lock = _read_json(lock_path)
    registry.mkdir(exist_ok=True)
    path = _receipt_path(registry, lock_path)
    _write_json(path, {
        "schema_version": "1.0",
        "run_id": str(uuid4()),
        "pid": 1,
        "lock_id": lock["lock_id"],
        "lock_sha256": _sha256(lock_path),
        "bundle_sha256": lock["bundle_sha256"],
        "baselines_sha256": lock["baselines_sha256"],
        "dataset_version": VERSION,
        "status": status,
        "target_output_dir": str(args["output_dir"].resolve()),
        "published_output_dir": str(args["output_dir"].resolve()) if status == "COMPLETED" else None,
        "eval_window": {
            "history_start_date": HISTORY_START.isoformat(),
            "test_start_date": TEST_START.isoformat(),
            "test_end_date": TEST_END.isoformat(),
        },
        "loader_invoked": status != "IN_PROGRESS",
        "started_at_utc": STAMP,
        "completed_at_utc": STAMP if status == "COMPLETED" else None,
        "failed_at_utc": STAMP if status == "FAILED" else None,
        "error_summary": "synthetic failure" if status == "FAILED" else None,
        "metrics_path_rel": None,
        "metrics_sha256": None,
        "artifact_checksums": {},
    })
    return path


@pytest.mark.stage_select
def test_sel_04_invalid_holdout_inputs_have_no_side_effects(holdout_files):
    """TC-SEL-04: lock validation and official registry policy precede side effects."""
    import joblib
    from src.prediction.artifacts import run_holdout_evaluation

    for name, changes, error in (
        ("missing", {}, FileNotFoundError),
        ("unapproved", {"approved_by_user": False}, RuntimeError),
        ("integer_approval", {"approved_by_user": 1}, RuntimeError),
        ("string_approval", {"approved_by_user": "true"}, RuntimeError),
        ("wrong_candidate", {"candidate_id": "different_candidate"}, ValueError),
        ("wrong_threshold", {"threshold": 0.51}, ValueError),
        ("experimental", {"feature_set_name": "experimental_unverified_ssrd"}, ValueError),
        ("reused", {"val_row_count": 4}, ValueError),
        ("override", {}, ValueError),
    ):
        root, registry, args = holdout_files(name)
        path = args["lock_path"]
        lock = _read_json(path)
        if name == "reused":
            _seed_receipt(registry, args, "IN_PROGRESS")
        if name == "missing":
            path.unlink()
        elif changes:
            lock.update(changes)
            if name == "experimental":
                bundle_path = args["bundle_path"]
                bundle = joblib.load(bundle_path)
                bundle.update(changes)
                joblib.dump(bundle, bundle_path)
                lock.update(bundle_sha256=_sha256(bundle_path), bundle_size_bytes=bundle_path.stat().st_size)
            _write_json(path, lock)
        if name == "override":
            args["receipt_dir"] = root / "manual_registry"
        before = _file_state(root)
        with pytest.raises(error):
            run_holdout_evaluation(**args)
        args["loader_fn"].assert_not_called()
        args["evaluator_fn"].assert_not_called()
        assert _file_state(root) == before, name


@pytest.mark.stage_select
def test_sel_05_baseline_provenance_checked_even_with_matching_file_hash(holdout_files):
    """TC-SEL-05: each baseline provenance field is independently checked."""
    from src.prediction.artifacts import run_holdout_evaluation

    for field, value in (
        ("dataset_version", "stale_version"),
        ("train_row_count", 5),
        ("train_key_sha256", "c" * 64),
    ):
        root, _, args = holdout_files(field)
        baselines_path, lock_path = args["baselines_path"], args["lock_path"]
        baselines = _read_json(baselines_path)
        baselines[field] = value
        _write_json(baselines_path, baselines)
        lock = _read_json(lock_path)
        lock.update(baselines_sha256=_sha256(baselines_path), baselines_size_bytes=baselines_path.stat().st_size)
        _write_json(lock_path, lock)
        before = _file_state(root)
        with pytest.raises(ValueError):
            run_holdout_evaluation(**args)
        args["loader_fn"].assert_not_called()
        args["evaluator_fn"].assert_not_called()
        assert _file_state(root) == before, field


@pytest.mark.stage_select
def test_sel_06_concurrent_calls_share_registry_from_first_use(holdout_files, monkeypatch):
    """TC-SEL-06: atomic one-shot claim from absent registry with one or two outputs."""
    from src.prediction.artifacts import run_holdout_evaluation

    for distinct_outputs in (False, True):
        root, registry, args = holdout_files(f"race_{distinct_outputs}")
        monkeypatch.chdir(root)
        assert not registry.exists()
        out_a = args["output_dir"]
        out_b = root / "out_b" if distinct_outputs else out_a
        start_together = Barrier(2, timeout=10)
        loader_entered, release_loader = Event(), Event()
        original_frame = args["loader_fn"].return_value

        def pause_in_loader(**kwargs):
            loader_entered.set()
            assert release_loader.wait(timeout=10), "The test did not release the holdout loader"
            return original_frame

        def call(output_dir):
            start_together.wait()
            return run_holdout_evaluation(**(args | {"output_dir": output_dir, "receipt_dir": None}))

        args["loader_fn"].side_effect = pause_in_loader
        with ThreadPoolExecutor(max_workers=2) as executor:
            runs = {executor.submit(call, out_a): out_a, executor.submit(call, out_b): out_b}
            try:
                assert loader_entered.wait(timeout=10)
                done, _ = wait(runs, timeout=5, return_when=FIRST_COMPLETED)
                assert len(done) == 1, "The losing invocation must fail while the winner holds the lease"
                loser = next(iter(done))
                with pytest.raises(RuntimeError):
                    loser.result()
                assert args["loader_fn"].call_count == 1
            finally:
                release_loader.set()
            winner = next(future for future in runs if future is not loser)
            result = winner.result(timeout=10)

        assert result["status"] == "COMPLETED"
        assert result["loader_called"] is True
        assert result["published_output_dir"] == str(runs[winner].resolve())
        assert args["loader_fn"].call_count == args["evaluator_fn"].call_count == 1
        assert list(registry.iterdir()) == [_receipt_path(registry, args["lock_path"])]
        assert _read_json(_receipt_path(registry, args["lock_path"]))["status"] == "COMPLETED"
        if distinct_outputs:
            assert not list(runs[loser].glob("*"))


@pytest.mark.stage_select
def test_sel_07_repeat_or_failed_lock_never_reloads(holdout_files, monkeypatch):
    """TC-SEL-07: existing, copied or failed locks cannot open another evaluation."""
    from src.prediction.artifacts import run_holdout_evaluation

    for status in ("IN_PROGRESS", "FAILED", "COMPLETED"):
        root, registry, args = holdout_files(status)
        _seed_receipt(registry, args, status)
        before = _file_state(root)
        with pytest.raises(RuntimeError):
            run_holdout_evaluation(**args)
        args["loader_fn"].assert_not_called()
        args["evaluator_fn"].assert_not_called()
        assert _file_state(root) == before

    root, registry, args = holdout_files("repeat")
    assert run_holdout_evaluation(**args)["status"] == "COMPLETED"
    copy = root / "copied_lock.json"
    copy.write_bytes(args["lock_path"].read_bytes())
    other_cwd = root / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    before = _file_state(root)
    for lock_path in (args["lock_path"], copy):
        with pytest.raises(RuntimeError):
            run_holdout_evaluation(**(args | {"lock_path": lock_path, "output_dir": root / "out_b"}))
    assert args["loader_fn"].call_count == args["evaluator_fn"].call_count == 1
    assert _file_state(root) == before

    root, registry, args = holdout_files("crash")
    failure = OSError("synthetic evaluator interruption")
    args["evaluator_fn"].side_effect = failure
    with pytest.raises(OSError) as error:
        run_holdout_evaluation(**args)
    assert error.value is failure
    receipt = _read_json(_receipt_path(registry, args["lock_path"]))
    assert receipt["status"] == "FAILED"
    assert receipt["loader_invoked"] is True
    assert receipt["failed_at_utc"]
    assert receipt["published_output_dir"] is None
    before = _file_state(root)
    with pytest.raises(RuntimeError):
        run_holdout_evaluation(**args)
    assert args["loader_fn"].call_count == args["evaluator_fn"].call_count == 1
    assert _file_state(root) == before


@pytest.mark.stage_select
def test_sel_08_recovery_is_read_only_for_all_outcomes(holdout_files):
    """TC-SEL-08: recover only the published directory and exact window, without writes."""
    from src.prediction.artifacts import run_holdout_evaluation

    for scenario, expected_error in (
        ("intact", None),
        ("changed_metrics", ValueError),
        ("changed_artifact", ValueError),
        ("missing_artifact", FileNotFoundError),
        ("IN_PROGRESS", RuntimeError),
        ("FAILED", RuntimeError),
        ("no_receipt", FileNotFoundError),
        ("wrong_output_dir", ValueError),
        ("wrong_window", ValueError),
    ):
        root, registry, args = holdout_files(f"recover_{scenario}")
        recovery_args = args | {"mode": "recover_completed"}
        if scenario == "wrong_output_dir":
            recovery_args["output_dir"] = root / "out_b"
        if scenario == "wrong_window":
            recovery_args["test_start_date"] = TEST_START + timedelta(days=1)
        if scenario in ("IN_PROGRESS", "FAILED"):
            _seed_receipt(registry, args, scenario)
        elif scenario != "no_receipt":
            completed = run_holdout_evaluation(**args)
            output_dir = args["output_dir"]
            if scenario == "changed_metrics":
                metrics_path = output_dir / "metrics.json"
                original = metrics_path.read_bytes()
                changed = original.replace(b": ", b":\t", 1)
                assert changed != original
                metrics_path.write_bytes(changed)
            if scenario == "changed_artifact":
                artifact_path = output_dir / "metrics_by_city.csv"
                original = artifact_path.read_bytes()
                assert original.endswith(b"1\n")
                artifact_path.write_bytes(original[:-2] + b"2\n")
            if scenario == "missing_artifact":
                (output_dir / "metrics_by_city.csv").unlink()

        args["loader_fn"].reset_mock()
        args["evaluator_fn"].reset_mock()
        before = _file_state(root)
        if expected_error is None:
            result = run_holdout_evaluation(**recovery_args)
            assert result["status"] == "RECOVERED"
            assert result["loader_called"] is False
            for field in ("lock_sha256", "receipt_path", "published_output_dir", "eval_window", "metrics", "artifact_checksums"):
                assert result[field] == completed[field]
            assert set(result["artifact_checksums"]) == {"metrics.json", "metrics_by_city.csv"}
        else:
            with pytest.raises(expected_error):
                run_holdout_evaluation(**recovery_args)
        assert _file_state(root) == before, scenario
        args["loader_fn"].assert_not_called()
        args["evaluator_fn"].assert_not_called()



@pytest.mark.stage_select
def test_sel_09_authorized_window_reaches_evaluator_and_splits(holdout_files):
    """TC-SEL-09: use the approved window in the real evaluator with in-memory input."""
    from src.prediction.artifacts import run_holdout_evaluation
    from src.prediction.evaluate import evaluate_holdout_snapshot

    shifted_start = TEST_START + timedelta(days=1)
    frame = _daily(HISTORY_START, TEST_END)
    metrics = []
    for start in (TEST_START, shifted_start):
        _, registry, args = holdout_files(f"window_{start.isoformat()}")
        args["loader_fn"].return_value = frame.copy(deep=True)
        evaluator = Mock(wraps=partial(evaluate_holdout_snapshot, expected_cities=set(CITIES)))
        args["evaluator_fn"] = evaluator
        result = run_holdout_evaluation(**args, test_start_date=start)
        args["loader_fn"].assert_called_once_with(
            path=args["dataset_path"],
            expected_dataset_version=VERSION,
            min_obs_date=HISTORY_START,
            max_obs_date=TEST_END,
            allow_holdout_2024=True,
        )
        evaluator.assert_called_once()
        auth_ctx = evaluator.call_args.args[0]
        assert auth_ctx["eval_window"] == {
            "history_start_date": HISTORY_START, "test_start_date": start, "test_end_date": TEST_END,
        }
        receipt = _read_json(_receipt_path(registry, args["lock_path"]))
        assert receipt["eval_window"] == {key: day.isoformat() for key, day in auth_ctx["eval_window"].items()}
        metrics.append(result["metrics"])

    assert metrics[0]["split_counts"]["history_only_rows"] == 8 * len(CITIES)
    assert metrics[1]["split_counts"]["history_only_rows"] == 9 * len(CITIES)
    assert metrics[0]["n_samples_test"] == (TEST_END - TEST_START).days * len(CITIES)
    assert metrics[1]["n_samples_test"] == (TEST_END - shifted_start).days * len(CITIES)

    root, _, args = holdout_files("invalid_windows")
    before = _file_state(root)
    for bad_window in (
        {"history_start_date": TEST_START - timedelta(days=6)},
        {"test_start_date": TEST_END},
        {"test_start_date": TEST_END + timedelta(days=1)},
        {"history_start_date": datetime.combine(HISTORY_START, datetime.min.time())},
        {"test_start_date": datetime.combine(TEST_START, datetime.min.time())},
        {"test_end_date": datetime.combine(TEST_END, datetime.min.time())},
    ):
        with pytest.raises(ValueError):
            run_holdout_evaluation(**args, **bad_window)
        assert _file_state(root) == before
        args["loader_fn"].assert_not_called()
        args["evaluator_fn"].assert_not_called()


@pytest.mark.stage_select
@pytest.mark.parametrize("defect", ["missing", "unexpected"])
def test_holdout_default_evaluator_rejects_noncanonical_cohort(holdout_files, defect):
    """Synthetic input must not be sealed COMPLETED with a missing/replaced province."""
    from src.prediction.artifacts import run_holdout_evaluation
    from src.prediction.config import EXPECTED_CITY_COUNT, load_expected_cities

    cities = sorted(load_expected_cities())
    assert len(cities) == EXPECTED_CITY_COUNT == 63
    broken = cities[:-1] if defect == "missing" else [*cities[:-1], "not_a_canonical_province"]
    _, registry, args = holdout_files(f"cohort_{defect}")
    args["loader_fn"].return_value = _daily(HISTORY_START, TEST_END, cities=broken)
    args["evaluator_fn"] = None  # Exercise the official default, with only the loader replaced.
    with pytest.raises(ValueError, match="missing_cities"):
        run_holdout_evaluation(**args)
    receipt = _read_json(_receipt_path(registry, args["lock_path"]))
    assert receipt["status"] == "FAILED"
    assert receipt["published_output_dir"] is None
    assert not (args["output_dir"] / "metrics.json").exists()
    assert not (args["output_dir"] / "test_predictions.parquet").exists()


@pytest.mark.stage_select
def test_holdout_default_evaluator_accepts_canonical_synthetic_cohort(holdout_files):
    from src.prediction.artifacts import run_holdout_evaluation
    from src.prediction.config import load_expected_cities
    import pandas as pd

    cities = sorted(load_expected_cities())
    _, registry, args = holdout_files("canonical_cohort")
    args["loader_fn"].return_value = _daily(HISTORY_START, TEST_END, cities=cities)
    args["evaluator_fn"] = None
    result = run_holdout_evaluation(**args)
    assert result["status"] == "COMPLETED"
    assert result["metrics"]["n_samples_test"] == (TEST_END - TEST_START).days * len(cities)
    by_city = pd.read_csv(args["output_dir"] / "metrics_by_city.csv")
    assert set(by_city["city_id"]) == set(cities)
    assert _read_json(_receipt_path(registry, args["lock_path"]))["status"] == "COMPLETED"


@pytest.mark.stage_data
def test_preprocessing_prediction_default_paths_agree_outside_repo_cwd(tmp_path, monkeypatch):
    from scripts.run_prediction import build_parser, DEFAULT_DEV_OUTPUT_DIR
    from src.prediction import config
    from src.preprocessing.config import PreprocessConfig

    monkeypatch.chdir(tmp_path)
    producer_output = PreprocessConfig().output_dir
    expected_input = producer_output / "tv4_prediction" / "daily_prediction_dataset.parquet"
    assert config.DEFAULT_PROCESSED_DIR == producer_output
    assert config.DEFAULT_PREDICTION_DATASET_PATH == expected_input
    parser = build_parser()
    assert parser.parse_args(["--stage", "dev"]).dataset_path == expected_input
    assert parser.parse_args(["--stage", "evaluate-test"]).dataset_path == expected_input
    custom_path = tmp_path / "custom" / "daily_prediction_dataset.parquet"
    assert parser.parse_args(["--stage", "dev", "--dataset-path", str(custom_path)]).dataset_path == custom_path
    assert config.DEFAULT_OUTPUT_DIR == config.REPO_ROOT.parent / "_work_data" / "models" / "prediction"
    assert DEFAULT_DEV_OUTPUT_DIR == config.DEFAULT_OUTPUT_DIR.parent / "prediction_dev"
    assert config.DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR == config.REPO_ROOT.parent / "_work_data" / "holdout_receipt_registry"


@pytest.mark.stage_artifact
def test_art_01_predict_validates_inputs_and_uses_positive_class(monkeypatch):
    """TC-ART-01: validate schema, transform once, keep keys and map class 1 by label."""
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from src.prediction.artifacts import predict_rain

    bundle = _model_bundle(["temperature_mean"])
    features = pd.DataFrame({
        "dataset_version": [VERSION, VERSION],
        "city_id": [CITIES[1], CITIES[0]],
        "obs_date": [date(2020, 1, 2), date(2020, 1, 1)],
        "target_date": [date(2020, 1, 3), date(2020, 1, 2)],
        "temperature_mean": [3.0, 0.0],
    })
    for invalid in (
        features.drop(columns="dataset_version"),
        features.assign(dataset_version=[VERSION, None]),
        features.assign(dataset_version="wrong_version"),
        features.assign(dataset_version=[VERSION, "wrong_version"]),
        pd.concat([features, features[["temperature_mean"]]], axis=1),
        features.drop(columns="temperature_mean"),
        features.assign(rain_tomorrow=[1, 0]),
        features.assign(rain_tomorrow_precip_mm=[2.0, 0.0]),
        features.assign(unknown_column=0),
    ):
        with pytest.raises(ValueError):
            predict_rain(bundle, invalid, VERSION)

    model = bundle["model"]
    with pytest.raises(ValueError):
        predict_rain(bundle | {"model": Pipeline([("classifier", model)])}, features, VERSION)
    missing_classes = _model_bundle(["temperature_mean"])["model"]
    del missing_classes.classes_
    with pytest.raises(ValueError):
        predict_rain(bundle | {"model": missing_classes}, features, VERSION)
    no_positive_class = _model_bundle(["temperature_mean"])["model"]
    no_positive_class.classes_ = np.array([0, 2])
    with pytest.raises(ValueError):
        predict_rain(bundle | {"model": no_positive_class}, features, VERSION)

    original_proba = model.predict_proba
    monkeypatch.setattr(model, "classes_", np.array([1, 0]))
    monkeypatch.setattr(model, "predict_proba", lambda matrix: original_proba(matrix)[:, ::-1])
    transform = Mock(wraps=bundle["preprocessor"].transform)
    monkeypatch.setattr(bundle["preprocessor"], "transform", transform)
    result = predict_rain(bundle, features, VERSION)
    transform.assert_called_once()
    keys = [*KEYS, "target_date"]
    pd.testing.assert_frame_equal(result[keys], features[keys])
    np.testing.assert_allclose(result["prob_rain"], [1.0, 0.0], rtol=0, atol=1e-12)
    assert result["prob_rain"].dtype == np.dtype("float64")
    assert result["pred_rain"].dtype == np.dtype("int8")
    assert result["pred_rain"].tolist() == [1, 0]
    assert result["threshold"].tolist() == [0.5, 0.5]
    assert result["dataset_version"].tolist() == [VERSION, VERSION]
    assert result["model_version"].tolist() == [MODEL_VERSION, MODEL_VERSION]


@pytest.mark.stage_artifact
def test_art_02_threshold_contract_and_serialized_inference_parity(tmp_path):
    """TC-ART-02: compare exact threshold cases and predictions after bundle reload."""
    import numpy as np
    import pandas as pd
    from src.prediction.artifacts import (
        load_model_bundle,
        predict_rain,
        save_model_bundle,
        verify_bundle_matches_metrics,
    )
    from src.prediction.config import CORE_FEATURE_NAMES
    from src.prediction.features import build_single_city_inference_row

    names = list(CORE_FEATURE_NAMES)
    bundle = _model_bundle(names)
    metrics = {"dataset_version": VERSION, "model_version": MODEL_VERSION, "threshold": 0.5}
    assert verify_bundle_matches_metrics(bundle, metrics) is None
    for invalid in (0.51, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError):
            verify_bundle_matches_metrics(bundle, metrics | {"threshold": invalid})
        with pytest.raises(ValueError):
            verify_bundle_matches_metrics(bundle | {"threshold": invalid}, metrics)

    path = tmp_path / "rain_model_bundle.joblib"
    saved = save_model_bundle(bundle, path)
    assert saved["sha256"] == _sha256(path)
    assert saved["size_bytes"] == path.stat().st_size
    restored = load_model_bundle(path, expected_dataset_version=VERSION)
    history = _daily(date(2021, 1, 1), date(2021, 1, 8), extended=False)
    latest = date(2021, 1, 8)
    history.loc[history["obs_date"] == latest, "temperature_mean"] = [0.0, 3.0]
    batch = _labeled_features(history)
    batch = batch.loc[batch["obs_date"] == latest, [*MODEL_KEYS, *names]].reset_index(drop=True)
    assert len(batch) == len(CITIES)
    before_save = predict_rain(bundle, batch, VERSION)
    assert before_save["pred_rain"].tolist() == [0, 1]
    after_load = predict_rain(restored, batch, VERSION)
    single_rows = [
        build_single_city_inference_row(
            history.loc[history["city_id"] == city], city, latest, VERSION, feature_names=names,
        )
        for city in CITIES
    ]
    singles = pd.concat([predict_rain(restored, row, VERSION) for row in single_rows], ignore_index=True)
    keys = [*KEYS, "target_date"]
    assert len(singles) == len(after_load) == len(CITIES)
    for observed in (after_load, singles):
        pd.testing.assert_frame_equal(observed[keys], before_save[keys])
        np.testing.assert_allclose(observed["prob_rain"], before_save["prob_rain"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(observed["pred_rain"], before_save["pred_rain"])
