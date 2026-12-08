"""Lag, rolling (shift(1)), calendar feature builders and single-city inference for TV4."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from src.prediction.config import (
    CORE_BASE_DAY_COLUMNS,
    CORE_LAG1_SOURCE_COLUMNS,
    CORE_LAG_MULTI_SOURCE_COLUMNS,
    CORE_REQUIRED_SOURCE_COLUMNS,
    EXTENDED_EXTRA_SOURCE_COLUMNS,
    EXTENDED_REQUIRED_SOURCE_COLUMNS,
    EXTENDED_TEMPORAL_SOURCE_COLUMNS,
    FEATURE_SET_COLUMNS,
    FULL_DAY_HOURS,
    HISTORY_WINDOW_DAYS,
    LABEL_COLUMNS,
    LAG_STEPS_MULTI,
    OFFICIAL_FEATURE_SETS,
    RAIN_THRESHOLD_MM,
    ROLLING_WINDOWS,
)
from src.prediction.data_loader import (
    _parse_date_series,
    _validate_city_id_series,
    _validate_exact_date,
    normalize_obs_date_column,
)


def _to_float64_no_bool(series: pd.Series, col_name: str) -> np.ndarray:
    """Convert a Series to float64 numpy array, rejecting boolean dtypes/scalars."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column '{col_name}' must be numeric, not bool")
    if series.dtype == "object":
        for val in series.tolist():
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(f"Column '{col_name}' cannot contain bool values")
    try:
        return series.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Column '{col_name}' must contain numeric values") from exc


def _validate_single_dataset_version(
    series: pd.Series, expected_dataset_version: str | None = None
) -> str:
    """Ensure dataset_version has zero nulls, valid non-empty str, and a single value."""
    if series.isna().any():
        raise ValueError("Column 'dataset_version' contains null values")
    unique_versions = set(series.tolist())
    if any(not isinstance(v, str) or not v.strip() for v in unique_versions):
        raise ValueError("Column 'dataset_version' contains non-string or blank values")
    if len(unique_versions) != 1:
        raise ValueError(
            f"Column 'dataset_version' contains mixed versions: {sorted(unique_versions)!r}"
        )
    actual = next(iter(unique_versions))
    if expected_dataset_version is not None and actual != expected_dataset_version:
        raise ValueError(
            f"dataset_version mismatch: expected {expected_dataset_version!r}, "
            f"got {actual!r}"
        )
    return actual


def _compute_city_temporal_block(
    ords: np.ndarray,
    arrays: dict[str, np.ndarray],
    hours: np.ndarray | None,
    feature_set: str,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, np.ndarray]]:
    """Compute calendar flags, lags, and shift(1) rollings on continuous daily grid.

    Returns arrays aligned strictly to the original input rows (no synthetic rows).
    """
    n_orig = len(ords)
    start_ord = int(ords[0])
    end_ord = int(ords[-1])
    span = end_ord - start_ord + 1
    is_contiguous = span == n_orig

    if is_contiguous:
        row_present = np.ones(n_orig, dtype=np.float64)
        grid_arrays = arrays
        grid_hours = hours
        orig_positions: np.ndarray | None = None
    else:
        orig_positions = ords - start_ord
        row_present = np.zeros(span, dtype=np.float64)
        row_present[orig_positions] = 1.0
        grid_arrays = {}
        for col, vals in arrays.items():
            buf = np.full(span, np.nan, dtype=np.float64)
            buf[orig_positions] = vals
            grid_arrays[col] = buf
        if hours is not None:
            grid_hours = np.full(span, np.nan, dtype=np.float64)
            grid_hours[orig_positions] = hours
        else:
            grid_hours = None

    # Calendar-only completeness: all 7 preceding calendar days exist (profile-independent!)
    present_s = pd.Series(row_present, dtype=np.float64)
    hist_complete_grid = (
        present_s.shift(1)
        .rolling(HISTORY_WINDOW_DAYS, min_periods=HISTORY_WINDOW_DAYS)
        .sum()
        .to_numpy(dtype=np.float64)
        == float(HISTORY_WINDOW_DAYS)
    )

    # Full 24h window: all 8 calendar days [obs_date - 7d .. obs_date] have hours_in_day == 24
    win_24h_grid: np.ndarray | None = None
    if grid_hours is not None:
        is_24h = (
            (row_present == 1.0)
            & np.isfinite(grid_hours)
            & (grid_hours == float(FULL_DAY_HOURS))
        ).astype(np.float64)
        win_len = HISTORY_WINDOW_DAYS + 1
        win_24h_grid = (
            pd.Series(is_24h, dtype=np.float64)
            .rolling(win_len, min_periods=win_len)
            .sum()
            .to_numpy(dtype=np.float64)
            == float(win_len)
        )

    out_cols: dict[str, np.ndarray] = {}

    def _slice(arr: np.ndarray) -> np.ndarray:
        return arr if orig_positions is None else arr[orig_positions]

    # Pre-create pandas Series only for columns that participate in lag/rolling
    series_cache: dict[str, pd.Series] = {}

    def _get_series(col: str) -> pd.Series:
        if col not in series_cache:
            series_cache[col] = pd.Series(grid_arrays[col], dtype=np.float64)
        return series_cache[col]

    # CORE multi-lags (1, 2, 3, 7)
    for col in CORE_LAG_MULTI_SOURCE_COLUMNS:
        s = _get_series(col)
        for lag in LAG_STEPS_MULTI:
            out_cols[f"{col}_lag{lag}"] = _slice(s.shift(lag).to_numpy(dtype=np.float64))

    # CORE lag-1
    for col in CORE_LAG1_SOURCE_COLUMNS:
        s = _get_series(col)
        out_cols[f"{col}_lag1"] = _slice(s.shift(1).to_numpy(dtype=np.float64))

    # CORE strict shift(1) rollings (windows 3, 7)
    precip_shifted = _get_series("precipitation_sum").shift(1)
    for w in ROLLING_WINDOWS:
        out_cols[f"precipitation_sum_roll_sum_{w}"] = _slice(
            precip_shifted.rolling(w, min_periods=w).sum().to_numpy(dtype=np.float64)
        )
    for w in ROLLING_WINDOWS:
        out_cols[f"precipitation_sum_roll_mean_{w}"] = _slice(
            precip_shifted.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float64)
        )
    for col in ("relative_humidity_mean", "temperature_mean"):
        shifted = _get_series(col).shift(1)
        for w in ROLLING_WINDOWS:
            out_cols[f"{col}_roll_mean_{w}"] = _slice(
                shifted.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float64)
            )

    # EXTENDED temporal features (lags 1,2,3,7 + shift(1) rolling mean 3,7)
    if feature_set == "extended":
        for col in EXTENDED_TEMPORAL_SOURCE_COLUMNS:
            s = _get_series(col)
            for lag in LAG_STEPS_MULTI:
                out_cols[f"{col}_lag{lag}"] = _slice(
                    s.shift(lag).to_numpy(dtype=np.float64)
                )
        for col in EXTENDED_TEMPORAL_SOURCE_COLUMNS:
            shifted = _get_series(col).shift(1)
            for w in ROLLING_WINDOWS:
                out_cols[f"{col}_roll_mean_{w}"] = _slice(
                    shifted.rolling(w, min_periods=w).mean().to_numpy(dtype=np.float64)
                )

    return (
        _slice(hist_complete_grid).astype(bool, copy=False),
        None if win_24h_grid is None else _slice(win_24h_grid).astype(bool, copy=False),
        out_cols,
    )


def build_prediction_features(
    df: pd.DataFrame,
    feature_set: Literal["core", "extended"] = "core",
    include_label_cols: bool = False,
) -> pd.DataFrame:
    """Build strictly causal lag/rolling float64 features with decoupled diagnostic flags.

    Separates three boolean flags:
      - history_complete: purely calendar row existence over [obs_date-7d .. obs_date-1d]
        (profile-independent; ignores numeric NaN/inf).
      - window_all_24h (when hours_in_day is present): all 8 days [obs_date-7d .. obs_date]
        exist with hours_in_day == 24 (profile-independent).
      - features_all_finite: profile-specific diagnostic True iff every column in the
        selected allow-list is finite (never used by splits.py to silently drop rows).
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df).__name__}")
    if not isinstance(feature_set, str) or feature_set not in OFFICIAL_FEATURE_SETS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of "
            f"{sorted(OFFICIAL_FEATURE_SETS)}"
        )
    if not isinstance(include_label_cols, bool):
        raise ValueError(
            "Parameter 'include_label_cols' must be bool, "
            f"got {type(include_label_cols).__name__}"
        )
    if len(df.columns) != len(set(df.columns)):
        raise ValueError("Input DataFrame contains duplicate column names")

    work = normalize_obs_date_column(df)
    required_sources = (
        CORE_REQUIRED_SOURCE_COLUMNS
        if feature_set == "core"
        else EXTENDED_REQUIRED_SOURCE_COLUMNS
    )
    missing = [c for c in required_sources if c not in work.columns]
    if include_label_cols:
        missing.extend(c for c in LABEL_COLUMNS if c not in work.columns)
    if missing:
        raise ValueError(
            f"Missing required column(s) for feature_set={feature_set!r}: {missing}"
        )

    feature_names = list(FEATURE_SET_COLUMNS[feature_set])
    has_hours = "hours_in_day" in work.columns
    has_region = "region" in work.columns
    has_target_date = "target_date" in work.columns

    if len(work) == 0:
        data: dict[str, pd.Series] = {
            "dataset_version": pd.Series([], dtype="object"),
            "city_id": pd.Series([], dtype="object"),
            "obs_date": pd.Series([], dtype="object"),
        }
        if include_label_cols:
            data["target_date"] = pd.Series([], dtype="object")
            data["rain_tomorrow"] = pd.Series([], dtype="Int8")
            data["rain_tomorrow_precip_mm"] = pd.Series([], dtype="float64")
        elif has_target_date:
            data["target_date"] = pd.Series([], dtype="object")
        if has_region:
            data["region"] = pd.Series([], dtype="object")
        if has_hours:
            data["hours_in_day"] = pd.Series([], dtype="float64")
        data["history_complete"] = pd.Series([], dtype="bool")
        if has_hours:
            data["window_all_24h"] = pd.Series([], dtype="bool")
        data["features_all_finite"] = pd.Series([], dtype="bool")
        for col in feature_names:
            data[col] = pd.Series([], dtype="float64")
        return pd.DataFrame(data)

    _validate_city_id_series(work["city_id"])
    _validate_single_dataset_version(work["dataset_version"])

    if bool(work.duplicated(subset=["city_id", "obs_date"]).any()):
        dup_count = int(work.duplicated(subset=["city_id", "obs_date"]).sum())
        raise ValueError(
            f"Found {dup_count} duplicate (city_id, obs_date) key row(s)"
        )

    work = work.sort_values(["city_id", "obs_date"], kind="mergesort").reset_index(
        drop=True
    )
    n_rows = len(work)

    # Convert required numeric inputs to float64 (rejecting booleans)
    numeric_cols: list[str] = [
        "latitude",
        "longitude",
        "elevation",
        "month",
        "quarter",
        "day_of_year",
        *CORE_BASE_DAY_COLUMNS,
    ]
    if feature_set == "extended":
        numeric_cols.extend(EXTENDED_EXTRA_SOURCE_COLUMNS)

    num_data: dict[str, np.ndarray] = {
        col: _to_float64_no_bool(work[col], col) for col in numeric_cols
    }

    precip = num_data["precipitation_sum"]
    finite_precip = np.isfinite(precip)
    if bool((precip[finite_precip] < 0.0).any()):
        neg_count = int((precip[finite_precip] < 0.0).sum())
        raise ValueError(
            f"Column 'precipitation_sum' contains {neg_count} negative value(s)"
        )

    # Derive rain_today (keeping NaN whenever precipitation_sum is NaN)
    rain_today = np.where(
        np.isnan(precip), np.nan, (precip >= RAIN_THRESHOLD_MM).astype(np.float64)
    )
    if "rain_today" in work.columns:
        existing_rt = _to_float64_no_bool(work["rain_today"], "rain_today")
        nan_mismatch = np.isnan(existing_rt) != np.isnan(rain_today)
        both_not_nan = ~np.isnan(existing_rt) & ~np.isnan(rain_today)
        invalid_vals = both_not_nan & (existing_rt != 0.0) & (existing_rt != 1.0)
        val_mismatch = both_not_nan & (existing_rt != rain_today)
        if bool((nan_mismatch | invalid_vals | val_mismatch).any()):
            bad = int((nan_mismatch | invalid_vals | val_mismatch).sum())
            raise ValueError(
                f"Existing 'rain_today' contradicts 'precipitation_sum >= {RAIN_THRESHOLD_MM}' "
                f"on {bad} row(s)"
            )
    num_data["rain_today"] = rain_today

    hours_arr = _to_float64_no_bool(work["hours_in_day"], "hours_in_day") if has_hours else None

    # Same-day derived features (float64)
    doy = num_data["day_of_year"]
    angle = 2.0 * np.pi * doy / 365.25
    feature_arrays: dict[str, np.ndarray] = {
        "latitude": num_data["latitude"],
        "longitude": num_data["longitude"],
        "elevation": num_data["elevation"],
        "month": num_data["month"],
        "quarter": num_data["quarter"],
        "doy_sin": np.sin(angle),
        "doy_cos": np.cos(angle),
        **{col: num_data[col] for col in CORE_BASE_DAY_COLUMNS},
        "rain_today": rain_today,
        "diurnal_temp_range": num_data["temperature_max"] - num_data["temperature_min"],
    }
    if feature_set == "extended":
        for col in EXTENDED_EXTRA_SOURCE_COLUMNS:
            feature_arrays[col] = num_data[col]

    # Allocate temporal feature buffers
    temporal_source_cols = list(
        dict.fromkeys(
            [
                *CORE_LAG_MULTI_SOURCE_COLUMNS,
                *CORE_LAG1_SOURCE_COLUMNS,
                *(EXTENDED_TEMPORAL_SOURCE_COLUMNS if feature_set == "extended" else ()),
            ]
        )
    )
    temporal_feature_names = [c for c in feature_names if c not in feature_arrays]
    for col in temporal_feature_names:
        feature_arrays[col] = np.full(n_rows, np.nan, dtype=np.float64)

    hist_complete = np.zeros(n_rows, dtype=bool)
    win_all_24h = np.zeros(n_rows, dtype=bool) if has_hours else None

    # Compute city-by-city using contiguous index slices (work is already sorted!)
    city_vals = work["city_id"].to_numpy()
    ord_vals = np.fromiter(
        (d.toordinal() for d in work["obs_date"].tolist()),
        dtype=np.int64,
        count=n_rows,
    )
    split_points = np.flatnonzero(city_vals[1:] != city_vals[:-1]) + 1
    starts = np.concatenate(([0], split_points))
    ends = np.concatenate((split_points, [n_rows]))

    for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
        city_inputs = {col: num_data[col][s_idx:e_idx] for col in temporal_source_cols}
        city_hours = None if hours_arr is None else hours_arr[s_idx:e_idx]
        c_hist, c_24h, c_feats = _compute_city_temporal_block(
            ord_vals[s_idx:e_idx], city_inputs, city_hours, feature_set
        )
        hist_complete[s_idx:e_idx] = c_hist
        if win_all_24h is not None and c_24h is not None:
            win_all_24h[s_idx:e_idx] = c_24h
        for col, vals in c_feats.items():
            feature_arrays[col][s_idx:e_idx] = vals

    # Profile-specific finiteness diagnostic (NEVER mixed into history_complete!)
    all_finite = np.ones(n_rows, dtype=bool)
    for col in feature_names:
        all_finite &= np.isfinite(feature_arrays[col])

    # Assemble clean output DataFrame
    out_dict: dict[str, object] = {
        "dataset_version": work["dataset_version"].tolist(),
        "city_id": work["city_id"].tolist(),
        "obs_date": work["obs_date"].tolist(),
    }
    if include_label_cols:
        out_dict["target_date"] = _parse_date_series(
            work["target_date"], "target_date"
        ).tolist()
        out_dict["rain_tomorrow"] = work["rain_tomorrow"].astype("Int8").to_numpy()
        out_dict["rain_tomorrow_precip_mm"] = _to_float64_no_bool(
            work["rain_tomorrow_precip_mm"], "rain_tomorrow_precip_mm"
        )
    elif has_target_date:
        out_dict["target_date"] = _parse_date_series(
            work["target_date"], "target_date"
        ).tolist()
    if has_region:
        out_dict["region"] = work["region"].tolist()
    if has_hours:
        out_dict["hours_in_day"] = work["hours_in_day"].copy().reset_index(drop=True)
    out_dict["history_complete"] = hist_complete
    if win_all_24h is not None:
        out_dict["window_all_24h"] = win_all_24h
    out_dict["features_all_finite"] = all_finite
    for col in feature_names:
        out_dict[col] = feature_arrays[col].astype(np.float64, copy=False)

    out = pd.DataFrame(out_dict)
    if include_label_cols:
        out["rain_tomorrow"] = out["rain_tomorrow"].astype("Int8")
    return out


def build_single_city_inference_row(
    df_history: pd.DataFrame,
    city_id: str,
    obs_date: date,
    expected_dataset_version: str,
    feature_set: Literal["core", "extended"] = "core",
    feature_names: list[str] | None = None,
    require_full_24h: bool = True,
) -> pd.DataFrame:
    """Build a single clean float64 inference row for (city_id, obs_date) from 8-day history.

    Requires strictly the 8 consecutive calendar days [obs_date - 7d .. obs_date] for a
    single city with no future rows, matching dataset_version, optional full 24h hours,
    and all profile features finite. Raises ValueError with distinct cause messages.
    """
    if not isinstance(df_history, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df_history).__name__}")
    if not isinstance(city_id, str) or not city_id.strip():
        raise ValueError("Parameter 'city_id' must be a non-empty str")
    _validate_exact_date(obs_date, "obs_date")
    if (
        not isinstance(expected_dataset_version, str)
        or not expected_dataset_version.strip()
    ):
        raise ValueError("Parameter 'expected_dataset_version' must be a non-empty str")
    if not isinstance(feature_set, str) or feature_set not in OFFICIAL_FEATURE_SETS:
        raise ValueError(
            f"Unsupported feature_set {feature_set!r}; expected one of "
            f"{sorted(OFFICIAL_FEATURE_SETS)}"
        )
    if not isinstance(require_full_24h, bool):
        raise ValueError(
            "Parameter 'require_full_24h' must be bool, "
            f"got {type(require_full_24h).__name__}"
        )

    profile_cols = list(FEATURE_SET_COLUMNS[feature_set])
    if feature_names is not None:
        if not isinstance(feature_names, (list, tuple)) or list(feature_names) != profile_cols:
            raise ValueError(
                f"Provided feature_names does not match exact names and order of "
                f"feature_set={feature_set!r} ({len(profile_cols)} columns)"
            )

    if len(df_history.columns) != len(set(df_history.columns)):
        raise ValueError("df_history contains duplicate column names")
    work = normalize_obs_date_column(df_history)
    if len(work) == 0:
        raise ValueError("df_history is empty; expected 8 consecutive calendar days")

    for req in ("dataset_version", "city_id"):
        if req not in work.columns:
            raise ValueError(f"df_history is missing required column '{req}'")

    _validate_single_dataset_version(work["dataset_version"], expected_dataset_version)
    _validate_city_id_series(work["city_id"])

    found_cities = set(work["city_id"].tolist())
    if found_cities != {city_id}:
        raise ValueError(
            f"df_history must contain only city_id={city_id!r}, found {sorted(found_cities)!r}"
        )

    if bool(work["obs_date"].duplicated().any()):
        raise ValueError("df_history contains duplicate obs_date values")

    actual_dates = set(work["obs_date"].tolist())
    future_dates = sorted(d for d in actual_dates if d > obs_date)
    if future_dates:
        raise ValueError(
            f"Future row(s) with row_obs_date > {obs_date.isoformat()} are forbidden: "
            f"{[d.isoformat() for d in future_dates]}"
        )

    expected_dates = {
        obs_date - timedelta(days=offset) for offset in range(HISTORY_WINDOW_DAYS + 1)
    }
    if actual_dates != expected_dates:
        missing_d = sorted(d.isoformat() for d in expected_dates - actual_dates)
        extra_d = sorted(d.isoformat() for d in actual_dates - expected_dates)
        raise ValueError(
            f"df_history must cover exact 8-day window "
            f"[{(obs_date - timedelta(days=HISTORY_WINDOW_DAYS)).isoformat()}.."
            f"{obs_date.isoformat()}]; missing={missing_d}, extra={extra_d}"
        )

    if require_full_24h and "hours_in_day" not in work.columns:
        raise ValueError(
            "df_history is missing required column 'hours_in_day' when require_full_24h=True"
        )

    feat_df = build_prediction_features(
        work, feature_set=feature_set, include_label_cols=False
    )
    target_row_df = feat_df.loc[feat_df["obs_date"] == obs_date].reset_index(drop=True)
    if len(target_row_df) != 1:
        raise ValueError(
            f"Expected exactly 1 row for obs_date={obs_date.isoformat()}, "
            f"got {len(target_row_df)}"
        )

    if not bool(target_row_df.loc[0, "history_complete"]):
        raise ValueError(
            f"Incomplete 7-day calendar history (~history_complete) for "
            f"({city_id!r}, {obs_date.isoformat()})"
        )
    if require_full_24h and not bool(target_row_df.loc[0, "window_all_24h"]):
        raise ValueError(
            f"Incomplete 24-hour window (~window_all_24h) for "
            f"({city_id!r}, {obs_date.isoformat()}): all 8 days must have hours_in_day == 24"
        )
    if not bool(target_row_df.loc[0, "features_all_finite"]):
        bad_cols = [
            col
            for col in profile_cols
            if not bool(np.isfinite(target_row_df.loc[0, col]))
        ]
        raise ValueError(
            f"Non-finite feature value(s) (~features_all_finite) for "
            f"({city_id!r}, {obs_date.isoformat()}): {bad_cols}"
        )

    result = pd.DataFrame(
        {
            "dataset_version": [expected_dataset_version],
            "city_id": [city_id],
            "obs_date": [obs_date],
            "target_date": [obs_date + timedelta(days=1)],
            **{
                col: np.array([float(target_row_df.loc[0, col])], dtype=np.float64)
                for col in profile_cols
            },
        }
    )
    return result
