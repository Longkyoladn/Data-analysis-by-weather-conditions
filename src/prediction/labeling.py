"""Strict calendar-matched next-day rain labeling for TV4."""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd

from src.prediction.config import RAIN_THRESHOLD_MM
from src.prediction.data_loader import (
    _validate_city_id_series,
    normalize_obs_date_column,
)


def build_strict_next_day_label(
    df: pd.DataFrame,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Create strict next-day rain labels by exact (city_id, obs_date + 1 day) lookup.

    Unlike positional shift(-1), missing calendar days or series end dates never skip
    across gaps: when (city_id, obs_date + 1 day) is absent or its precipitation_sum
    is NaN, rain_tomorrow is pd.NA (nullable Int8) and rain_tomorrow_precip_mm is NaN.
    Raises ValueError on duplicate keys, negative precipitation_sum, non-positive or
    non-finite rain_threshold_mm, or missing required columns.
    """
    if isinstance(rain_threshold_mm, (bool, np.bool_)) or not isinstance(
        rain_threshold_mm, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            "Parameter 'rain_threshold_mm' must be a positive finite real number, "
            f"got {type(rain_threshold_mm).__name__}"
        )
    threshold = float(rain_threshold_mm)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError(
            f"Parameter 'rain_threshold_mm' must be finite and > 0, got {rain_threshold_mm!r}"
        )

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df).__name__}")

    col_counts = pd.Index(df.columns).value_counts()
    for req in ("city_id", "precipitation_sum"):
        if int(col_counts.get(req, 0)) == 0:
            raise ValueError(f"Missing required column '{req}'")
        if int(col_counts.get(req, 0)) > 1:
            raise ValueError(f"Duplicate column '{req}' found in DataFrame")

    out = normalize_obs_date_column(df)

    if len(out) == 0:
        out["target_date"] = pd.Series([], index=out.index, dtype="object")
        out["rain_tomorrow_precip_mm"] = pd.Series([], index=out.index, dtype="float64")
        out["rain_tomorrow"] = pd.Series([], index=out.index, dtype="Int8")
        return out

    _validate_city_id_series(out["city_id"])

    precip_col = out["precipitation_sum"]
    if pd.api.types.is_bool_dtype(precip_col.dtype):
        raise ValueError("Column 'precipitation_sum' must be numeric, not bool")
    if precip_col.dtype == "object":
        for val in precip_col.tolist():
            if isinstance(val, (bool, np.bool_)):
                raise ValueError("Column 'precipitation_sum' cannot contain bool values")
    try:
        precip_vals = precip_col.to_numpy(dtype=np.float64, copy=True)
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

    city_list = out["city_id"].tolist()
    obs_list = out["obs_date"].tolist()

    # Exact (city_id, obs_date) -> float64 precipitation_sum lookup + duplicate check
    precip_lookup: dict[tuple[str, object], float] = {}
    for cid, obs_d, p_val in zip(city_list, obs_list, precip_vals.tolist()):
        key = (cid, obs_d)
        if key in precip_lookup:
            raise ValueError(
                f"Duplicate (city_id, obs_date) key detected: ({cid!r}, {obs_d.isoformat()})"
            )
        precip_lookup[key] = p_val

    one_day = timedelta(days=1)
    target_dates = [obs_d + one_day for obs_d in obs_list]
    next_precip = np.full(len(out), np.nan, dtype=np.float64)
    labels: list[object] = [pd.NA] * len(out)

    for idx, (cid, tgt_d) in enumerate(zip(city_list, target_dates)):
        val = precip_lookup.get((cid, tgt_d))
        if val is not None and math.isfinite(val):
            next_precip[idx] = val
            labels[idx] = 1 if val >= threshold else 0

    out["target_date"] = pd.Series(target_dates, index=out.index, dtype="object")
    out["rain_tomorrow_precip_mm"] = pd.Series(
        next_precip, index=out.index, dtype="float64"
    )
    out["rain_tomorrow"] = pd.Series(labels, index=out.index, dtype="Int8")
    return out
