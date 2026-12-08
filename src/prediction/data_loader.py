"""Data loading, date normalization, and calendar continuity validation for TV4."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.prediction.config import (
    CORE_LOADER_REQUIRED_COLUMNS,
    DEV_MAX_OBS_DATE,
    FULL_DAY_HOURS,
    OFFICIAL_TEST_START_DATE,
)


def _validate_exact_date(value: Any, param_name: str) -> date:
    """Ensure a parameter is an exact datetime.date (rejecting datetime subclass)."""
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError(
            f"Parameter '{param_name}' must be datetime.date (not datetime), "
            f"got {type(value).__name__}"
        )
    return value


def _parse_single_date(value: Any, col_name: str) -> date:
    """Parse a single scalar date strictly into datetime.date."""
    if value is None or pd.isna(value):
        raise ValueError(f"Column '{col_name}' contains null date values")
    if isinstance(value, (bool, np.bool_, int, np.integer, float, np.floating)):
        raise ValueError(
            f"Column '{col_name}' contains non-date scalar of type {type(value).__name__}"
        )
    if isinstance(value, pd.Timestamp):
        if (
            value.hour != 0
            or value.minute != 0
            or value.second != 0
            or value.microsecond != 0
            or value.nanosecond != 0
        ):
            raise ValueError(
                f"Column '{col_name}' contains non-midnight timestamp: {value!r}"
            )
        return value.date()
    if isinstance(value, datetime):
        if (
            value.hour != 0
            or value.minute != 0
            or value.second != 0
            or value.microsecond != 0
        ):
            raise ValueError(
                f"Column '{col_name}' contains non-midnight datetime: {value!r}"
            )
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"Column '{col_name}' contains blank date string")
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
        try:
            parsed_dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(
                f"Column '{col_name}' contains unparseable date string: {value!r}"
            ) from exc
        if (
            parsed_dt.hour != 0
            or parsed_dt.minute != 0
            or parsed_dt.second != 0
            or parsed_dt.microsecond != 0
        ):
            raise ValueError(
                f"Column '{col_name}' contains non-midnight datetime string: {value!r}"
            )
        return parsed_dt.date()
    raise ValueError(
        f"Column '{col_name}' contains unsupported date value of type "
        f"{type(value).__name__}"
    )


def _parse_date_series(series: pd.Series, col_name: str) -> pd.Series:
    """Convert a Series strictly into object dtype of Python datetime.date."""
    if len(series) == 0:
        return pd.Series([], index=series.index, dtype="object")

    if isinstance(series.dtype, pd.ArrowDtype):
        arrow_type = series.dtype.pyarrow_dtype
        if pa.types.is_date(arrow_type):
            if series.isna().any():
                raise ValueError(f"Column '{col_name}' contains null date values")
            parsed = [v.as_py() for v in series.array._pa_array]
            return pd.Series(parsed, index=series.index, dtype="object")

    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_numeric_dtype(
        series.dtype
    ):
        raise ValueError(
            f"Column '{col_name}' has invalid date dtype: {series.dtype}"
        )

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if series.isna().any():
            raise ValueError(f"Column '{col_name}' contains null date values")
        if not bool((series == series.dt.normalize()).all()):
            raise ValueError(
                f"Column '{col_name}' contains non-midnight timestamp values"
            )
        return pd.Series(series.dt.date.tolist(), index=series.index, dtype="object")

    values = series.tolist()
    parsed = [
        v if type(v) is date else _parse_single_date(v, col_name) for v in values
    ]
    return pd.Series(parsed, index=series.index, dtype="object")


def _validate_city_id_series(series: pd.Series) -> None:
    """Verify city_id contains only non-null, non-empty strings."""
    if series.isna().any():
        raise ValueError("Column 'city_id' contains null values")
    for val in series.tolist():
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"Column 'city_id' must contain non-empty strings, got {val!r}"
            )


def _build_arrow_date_predicate_value(arrow_type: pa.DataType, bound: date) -> Any:
    """Match a datetime.date filter bound to the raw Parquet 'date' column type."""
    if pa.types.is_date(arrow_type):
        return bound
    if pa.types.is_timestamp(arrow_type):
        return pd.Timestamp(bound, tz=arrow_type.tz)
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return bound.isoformat()
    raise ValueError(
        f"Unsupported Parquet Arrow type for column 'date': {arrow_type}"
    )


def normalize_obs_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize 'date' and/or 'obs_date' into a single datetime.date 'obs_date' column.

    Returns a copy of df with 'obs_date' holding Python datetime.date objects and any
    raw 'date' column removed. Raises ValueError if neither column is present, if
    either column is duplicated/null/unparseable, or if both exist with mismatched rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(
            f"Expected pandas.DataFrame, got {type(df).__name__}"
        )

    col_counts = pd.Index(df.columns).value_counts()
    for candidate in ("obs_date", "date"):
        if int(col_counts.get(candidate, 0)) > 1:
            raise ValueError(f"Duplicate column '{candidate}' found in DataFrame")

    has_obs = "obs_date" in df.columns
    has_raw = "date" in df.columns
    if not has_obs and not has_raw:
        raise ValueError("DataFrame must contain either 'obs_date' or 'date' column")

    parsed_obs = _parse_date_series(df["obs_date"], "obs_date") if has_obs else None
    parsed_raw = _parse_date_series(df["date"], "date") if has_raw else None

    if parsed_obs is not None and parsed_raw is not None:
        mismatches = parsed_obs != parsed_raw
        if bool(mismatches.any()):
            bad_count = int(mismatches.sum())
            raise ValueError(
                f"Columns 'obs_date' and 'date' disagree on {bad_count} row(s)"
            )
        final_dates = parsed_obs
    else:
        final_dates = parsed_obs if parsed_obs is not None else parsed_raw

    out = df.copy()
    if has_obs:
        out["obs_date"] = final_dates
        if has_raw:
            out = out.drop(columns=["date"])
    else:
        date_pos = list(out.columns).index("date")
        out = out.drop(columns=["date"])
        out.insert(date_pos, "obs_date", final_dates)
    return out


def load_daily_prediction_dataset(
    path: Path,
    expected_dataset_version: str,
    max_obs_date: date | None = DEV_MAX_OBS_DATE,
    min_obs_date: date | None = None,
    allow_holdout_2024: bool = False,
) -> pd.DataFrame:
    """Load daily prediction Parquet with pre-I/O pyarrow date pushdown filter.

    In development mode (allow_holdout_2024=False), rows on or after 2024-01-01 are
    rejected by parameter checks and excluded at pyarrow read time using raw 'date'.
    """
    if not isinstance(allow_holdout_2024, bool):
        raise ValueError(
            "Parameter 'allow_holdout_2024' must be bool, "
            f"got {type(allow_holdout_2024).__name__}"
        )
    if (
        not isinstance(expected_dataset_version, str)
        or not expected_dataset_version.strip()
    ):
        raise ValueError("Parameter 'expected_dataset_version' must be a non-empty str")

    if max_obs_date is not None:
        _validate_exact_date(max_obs_date, "max_obs_date")
    if min_obs_date is not None:
        _validate_exact_date(min_obs_date, "min_obs_date")

    if not allow_holdout_2024:
        if max_obs_date is None or max_obs_date >= OFFICIAL_TEST_START_DATE:
            raise ValueError(
                "Holdout 2024 access is blocked when allow_holdout_2024=False; "
                f"max_obs_date must be < {OFFICIAL_TEST_START_DATE.isoformat()}, "
                f"got {max_obs_date!r}"
            )

    if (
        min_obs_date is not None
        and max_obs_date is not None
        and min_obs_date > max_obs_date
    ):
        raise ValueError(
            f"min_obs_date ({min_obs_date.isoformat()}) cannot exceed "
            f"max_obs_date ({max_obs_date.isoformat()})"
        )

    parquet_path = Path(path)
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet dataset not found: {parquet_path}")

    # Inspect schema metadata only (zero rows read into RAM)
    schema = pq.read_schema(parquet_path)
    schema_names = set(schema.names)
    missing_cols = [c for c in CORE_LOADER_REQUIRED_COLUMNS if c not in schema_names]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in Parquet schema: {missing_cols}"
        )

    date_arrow_type = schema.field("date").type
    filters: list[tuple[str, str, Any]] = []
    if min_obs_date is not None:
        filters.append(
            ("date", ">=", _build_arrow_date_predicate_value(date_arrow_type, min_obs_date))
        )
    if max_obs_date is not None:
        filters.append(
            ("date", "<=", _build_arrow_date_predicate_value(date_arrow_type, max_obs_date))
        )

    read_kwargs: dict[str, Any] = {}
    if filters:
        read_kwargs["filters"] = filters
    table = pq.read_table(parquet_path, **read_kwargs)
    df = table.to_pandas()

    if len(df.columns) != len(set(df.columns)):
        raise ValueError("Loaded Parquet table contains duplicate column names")
    missing_loaded = [c for c in CORE_LOADER_REQUIRED_COLUMNS if c not in df.columns]
    if missing_loaded:
        raise ValueError(
            f"Missing required column(s) in loaded DataFrame: {missing_loaded}"
        )

    df = normalize_obs_date_column(df)
    if len(df) == 0:
        return df.reset_index(drop=True)

    # Defensive verification of dataset_version provenance and date bounds
    ver_series = df["dataset_version"]
    if ver_series.isna().any():
        raise ValueError("Column 'dataset_version' contains null values")
    unique_versions = set(ver_series.tolist())
    if any(not isinstance(v, str) or not v.strip() for v in unique_versions):
        raise ValueError("Column 'dataset_version' contains non-string or blank values")
    if unique_versions != {expected_dataset_version}:
        raise ValueError(
            f"dataset_version mismatch: expected {expected_dataset_version!r}, "
            f"found {sorted(unique_versions)!r}"
        )

    _validate_city_id_series(df["city_id"])

    obs_min = min(df["obs_date"])
    obs_max = max(df["obs_date"])
    if not allow_holdout_2024 and obs_max >= OFFICIAL_TEST_START_DATE:
        raise ValueError(
            f"Holdout leakage guard triggered: loaded obs_date {obs_max.isoformat()} "
            f">= {OFFICIAL_TEST_START_DATE.isoformat()} with allow_holdout_2024=False"
        )
    if min_obs_date is not None and obs_min < min_obs_date:
        raise ValueError(
            f"Loaded obs_date {obs_min.isoformat()} < min_obs_date "
            f"{min_obs_date.isoformat()}"
        )
    if max_obs_date is not None and obs_max > max_obs_date:
        raise ValueError(
            f"Loaded obs_date {obs_max.isoformat()} > max_obs_date "
            f"{max_obs_date.isoformat()}"
        )

    return df.sort_values(["city_id", "obs_date"], kind="mergesort").reset_index(
        drop=True
    )


def validate_input_continuity(
    df: pd.DataFrame,
    expected_cities: set[str] | None = None,
    expected_start_date: date | None = None,
    expected_end_date: date | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate province coverage, duplicate keys, non-negative rain, and daily continuity.

    Always raises ValueError on duplicate (city_id, obs_date) keys or negative
    precipitation_sum regardless of strict. When strict=True, also raises ValueError
    if cities are missing/unexpected or any calendar day is missing in the expected range.
    """
    if not isinstance(strict, bool):
        raise ValueError(
            f"Parameter 'strict' must be bool, got {type(strict).__name__}"
        )
    if expected_cities is not None:
        if not isinstance(expected_cities, (set, frozenset)):
            raise ValueError(
                "Parameter 'expected_cities' must be a set of str or None, "
                f"got {type(expected_cities).__name__}"
            )
        if any(not isinstance(c, str) or not c.strip() for c in expected_cities):
            raise ValueError(
                "Parameter 'expected_cities' must contain only non-empty strings"
            )
    if expected_start_date is not None:
        _validate_exact_date(expected_start_date, "expected_start_date")
    if expected_end_date is not None:
        _validate_exact_date(expected_end_date, "expected_end_date")
    if (
        expected_start_date is not None
        and expected_end_date is not None
        and expected_start_date > expected_end_date
    ):
        raise ValueError(
            f"expected_start_date ({expected_start_date.isoformat()}) cannot exceed "
            f"expected_end_date ({expected_end_date.isoformat()})"
        )

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df).__name__}")
    col_counts = pd.Index(df.columns).value_counts()
    if int(col_counts.get("city_id", 0)) == 0:
        raise ValueError("Missing required column 'city_id'")
    for check_col in ("city_id", "precipitation_sum", "hours_in_day"):
        if int(col_counts.get(check_col, 0)) > 1:
            raise ValueError(f"Duplicate column '{check_col}' found in DataFrame")

    work = normalize_obs_date_column(df)

    if "precipitation_sum" in work.columns:
        precip_col = work["precipitation_sum"]
        if pd.api.types.is_bool_dtype(precip_col.dtype) or (
            precip_col.dtype == "object"
            and any(isinstance(v, (bool, np.bool_)) for v in precip_col.tolist())
        ):
            raise ValueError("Column 'precipitation_sum' must be numeric, not bool")
        try:
            precip_vals = precip_col.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Column 'precipitation_sum' must contain numeric values"
            ) from exc
        if bool(np.isinf(precip_vals).any()):
            raise ValueError("Column 'precipitation_sum' contains infinite values")
        finite_mask = np.isfinite(precip_vals)
        if bool((precip_vals[finite_mask] < 0.0).any()):
            neg_count = int((precip_vals[finite_mask] < 0.0).sum())
            raise ValueError(
                f"Column 'precipitation_sum' contains {neg_count} negative value(s)"
            )

    if len(work) == 0:
        missing_cities = sorted(expected_cities) if expected_cities is not None else []
        report: dict[str, Any] = {
            "status": "FAILED",
            "cities": [],
            "missing_cities": missing_cities,
            "unexpected_cities": [],
            "missing_days_by_city": {},
            "partial_hour_rows": 0,
        }
        if strict:
            raise ValueError("Input DataFrame is empty")
        return report

    _validate_city_id_series(work["city_id"])

    dup_mask = work.duplicated(subset=["city_id", "obs_date"], keep=False)
    if bool(dup_mask.any()):
        dup_count = int(work.duplicated(subset=["city_id", "obs_date"]).sum())
        raise ValueError(
            f"Found {dup_count} duplicate (city_id, obs_date) key row(s)"
        )

    cities_present = set(work["city_id"].tolist())
    missing_cities = (
        sorted(expected_cities - cities_present) if expected_cities is not None else []
    )
    unexpected_cities = (
        sorted(cities_present - expected_cities) if expected_cities is not None else []
    )

    missing_days_by_city: dict[str, list[str]] = {}
    dates_by_city: dict[str, list[date]] = {}
    for cid, obs_d in zip(work["city_id"].tolist(), work["obs_date"].tolist()):
        dates_by_city.setdefault(cid, []).append(obs_d)

    for cid in sorted(dates_by_city):
        city_dates = dates_by_city[cid]
        actual_ords = {d.toordinal() for d in city_dates}
        start_d = expected_start_date if expected_start_date is not None else min(city_dates)
        end_d = expected_end_date if expected_end_date is not None else max(city_dates)
        start_ord = start_d.toordinal()
        end_ord = end_d.toordinal()
        expected_len = end_ord - start_ord + 1

        in_range_count = sum(1 for o in actual_ords if start_ord <= o <= end_ord)
        if in_range_count < expected_len:
            missing_ords = [
                o for o in range(start_ord, end_ord + 1) if o not in actual_ords
            ]
            missing_days_by_city[cid] = [
                (date.fromordinal(o)).isoformat() for o in missing_ords
            ]

    partial_hour_rows = 0
    if "hours_in_day" in work.columns:
        hours_col = work["hours_in_day"]
        if pd.api.types.is_bool_dtype(hours_col.dtype) or (
            hours_col.dtype == "object"
            and any(isinstance(v, (bool, np.bool_)) for v in hours_col.tolist())
        ):
            raise ValueError("Column 'hours_in_day' must be numeric, not bool")
        try:
            hours_vals = hours_col.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Column 'hours_in_day' must be numeric") from exc
        partial_hour_rows = int(
            np.sum(~np.isfinite(hours_vals) | (hours_vals != float(FULL_DAY_HOURS)))
        )

    has_issue = bool(missing_cities or unexpected_cities or missing_days_by_city)
    report = {
        "status": "PASSED" if not has_issue else "FAILED",
        "cities": sorted(cities_present),
        "missing_cities": missing_cities,
        "unexpected_cities": unexpected_cities,
        "missing_days_by_city": missing_days_by_city,
        "partial_hour_rows": partial_hour_rows,
    }

    if strict and has_issue:
        details: list[str] = []
        if missing_cities:
            details.append(f"missing_cities={missing_cities[:5]} (total {len(missing_cities)})")
        if unexpected_cities:
            details.append(
                f"unexpected_cities={unexpected_cities[:5]} (total {len(unexpected_cities)})"
            )
        if missing_days_by_city:
            total_missing_days = sum(len(v) for v in missing_days_by_city.values())
            sample_city = next(iter(missing_days_by_city))
            sample_days = missing_days_by_city[sample_city][:5]
            details.append(
                f"missing_days={total_missing_days} across {len(missing_days_by_city)} "
                f"city/cities (e.g. {sample_city}: {sample_days})"
            )
        raise ValueError("Input continuity check failed: " + "; ".join(details))

    return report
