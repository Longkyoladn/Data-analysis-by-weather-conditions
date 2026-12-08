"""Strict two-phase temporal splitting and shared cohort verification for TV4."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.prediction.config import (
    DROP_INITIAL_DAYS,
    FORBIDDEN_FEATURE_COLUMNS,
    OFFICIAL_TEST_END_DATE,
    OFFICIAL_TEST_START_DATE,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
)
from src.prediction.data_loader import (
    _parse_date_series,
    _validate_city_id_series,
    _validate_exact_date,
    normalize_obs_date_column,
)
from src.prediction.features import (
    _to_float64_no_bool,
    _validate_single_dataset_version,
)

_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)


def _validate_hex64(value: Any, param_name: str) -> str:
    """Validate that a value is strictly a 64-character lowercase hex SHA-256 string."""
    if (
        not isinstance(value, str)
        or len(value) != 64
        or _HEX64_RE.fullmatch(value) is None
    ):
        raise ValueError(
            f"Parameter '{param_name}' must be a 64-char lowercase hex SHA-256 string, "
            f"got {value!r}"
        )
    return value


def _validate_bool_flag_series(series: pd.Series, col_name: str) -> np.ndarray:
    """Validate that a diagnostic flag column contains strictly non-null booleans."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool, copy=False)
    vals = series.tolist()
    if any(not isinstance(v, (bool, np.bool_)) for v in vals):
        raise ValueError(f"Column '{col_name}' must contain boolean values only")
    return np.asarray(vals, dtype=bool)


def compute_cohort_key_sha256(df: pd.DataFrame) -> str:
    """Compute canonical SHA-256 hex digest of sorted 'city_id,obs_date' cohort keys."""
    if len(df) == 0:
        return hashlib.sha256(b"").hexdigest()
    ordered = df[["city_id", "obs_date"]].sort_values(
        ["city_id", "obs_date"], kind="mergesort"
    )
    payload = "\n".join(
        f"{cid},{obs_d.isoformat()}"
        for cid, obs_d in zip(ordered["city_id"].tolist(), ordered["obs_date"].tolist())
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_and_pack_split(
    df_sub: pd.DataFrame,
    split_name: str,
    feature_names: list[str],
    *,
    require_label: bool,
) -> dict[str, Any]:
    """Fail-fast check on finalized cohort finiteness & labels; separate clean X and y."""
    if len(df_sub) == 0:
        raise ValueError(
            f"Split '{split_name}' is empty after calendar/24h cohort filtering"
        )

    sub = df_sub.sort_values(["city_id", "obs_date"], kind="mergesort").reset_index(
        drop=True
    )

    bad_cols: list[str] = []
    bad_row_mask = np.zeros(len(sub), dtype=bool)
    feat_arrays: dict[str, np.ndarray] = {}
    for col in feature_names:
        arr = _to_float64_no_bool(sub[col], col)
        non_finite = ~np.isfinite(arr)
        if bool(non_finite.any()):
            bad_cols.append(col)
            bad_row_mask |= non_finite
        feat_arrays[col] = arr

    if bad_cols:
        n_bad = int(bad_row_mask.sum())
        sample_idx = int(np.flatnonzero(bad_row_mask)[0])
        sample_key = (
            sub.loc[sample_idx, "city_id"],
            sub.loc[sample_idx, "obs_date"].isoformat(),
        )
        raise ValueError(
            f"Non-finite feature value(s) in split '{split_name}' on finalized cohort: "
            f"columns={bad_cols}, affected_rows={n_bad}, first_key={sample_key}"
        )

    y_series: pd.Series | None
    if require_label:
        lbl = sub["rain_tomorrow"]
        if lbl.isna().any():
            na_count = int(lbl.isna().sum())
            raise ValueError(
                f"Split '{split_name}' contains {na_count} missing value(s) in 'rain_tomorrow'"
            )
        if pd.api.types.is_bool_dtype(lbl.dtype):
            raise ValueError("Column 'rain_tomorrow' must be integer {0, 1}, not bool")
        if pd.api.types.is_integer_dtype(lbl.dtype):
            raw_ints = lbl.to_numpy(copy=False)
            if not bool(((raw_ints == 0) | (raw_ints == 1)).all()):
                raise ValueError(
                    f"Split '{split_name}' has invalid 'rain_tomorrow' values outside {{0, 1}}"
                )
            y_arr = raw_ints.astype(np.int8)
        elif pd.api.types.is_float_dtype(lbl.dtype):
            raw_floats = lbl.to_numpy(dtype=np.float64, copy=False)
            if not bool(np.isfinite(raw_floats).all()) or not bool(
                ((raw_floats == 0.0) | (raw_floats == 1.0)).all()
            ):
                raise ValueError(
                    f"Split '{split_name}' has non-binary or fractional 'rain_tomorrow' values; "
                    "expected strictly {0, 1}"
                )
            y_arr = raw_floats.astype(np.int8)
        elif lbl.dtype == "object":
            parsed_labels: list[int] = []
            for val in lbl.tolist():
                if isinstance(val, (bool, np.bool_)):
                    raise ValueError(
                        f"Split '{split_name}' contains boolean value {val!r} in 'rain_tomorrow'; "
                        "expected strictly {0, 1}"
                    )
                if isinstance(val, (int, np.integer)):
                    iv = int(val)
                    if iv not in (0, 1):
                        raise ValueError(
                            f"Split '{split_name}' has invalid 'rain_tomorrow' value {val!r} "
                            "outside {0, 1}"
                        )
                    parsed_labels.append(iv)
                elif isinstance(val, (float, np.floating)):
                    fv = float(val)
                    if not math.isfinite(fv) or fv not in (0.0, 1.0):
                        raise ValueError(
                            f"Split '{split_name}' has non-binary or fractional 'rain_tomorrow' "
                            f"value {val!r}; expected strictly {{0, 1}}"
                        )
                    parsed_labels.append(int(fv))
                else:
                    raise ValueError(
                        f"Split '{split_name}' has unsupported 'rain_tomorrow' value {val!r} "
                        f"of type {type(val).__name__}; expected strictly {{0, 1}}"
                    )
            y_arr = np.asarray(parsed_labels, dtype=np.int8)
        else:
            raise ValueError(
                f"Split '{split_name}' has invalid 'rain_tomorrow' dtype {lbl.dtype}; "
                "expected binary integer {0, 1}"
            )
        y_series = pd.Series(
            y_arr, index=pd.RangeIndex(len(sub)), name="rain_tomorrow"
        )
    else:
        y_series = None

    x_dict: dict[str, object] = {
        "dataset_version": sub["dataset_version"].tolist(),
        "city_id": sub["city_id"].tolist(),
        "obs_date": sub["obs_date"].tolist(),
        "target_date": sub["target_date"].tolist(),
        **feat_arrays,
    }
    x_df = pd.DataFrame(x_dict, index=pd.RangeIndex(len(sub)))

    meta_cols = ["city_id", "obs_date", "target_date"]
    if "region" in sub.columns:
        meta_cols.append("region")
    meta_df = sub[meta_cols].copy().reset_index(drop=True)

    return {"X": x_df, "y": y_series, "meta": meta_df}


def assign_strict_splits(
    df_feat: pd.DataFrame,
    feature_names: list[str],
    stage: Literal["dev", "test"] = "dev",
    drop_initial_days: int = DROP_INITIAL_DAYS,
    require_full_24h: bool = True,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    test_end_date: date = OFFICIAL_TEST_END_DATE,
    locked_train_key_sha256: str | None = None,
    expected_train_key_sha256: str | None = None,
    expected_val_key_sha256: str | None = None,
) -> dict[str, Any]:
    """Split labeled features into isolated dev or test cohorts with clean X/y separation.

    Cohort filtering uses ONLY profile-independent calendar and 24-hour rules
    (D-008 boundary exclusion, D-011 initial-day drop in dev, history_complete, and
    window_all_24h). Any non-finite value inside feature_names on the finalized cohort
    raises ValueError (fail-fast) so CORE and EXTENDED can never silently diverge.
    """
    if not isinstance(df_feat, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df_feat).__name__}")
    if not isinstance(feature_names, (list, tuple)) or len(feature_names) == 0:
        raise ValueError("Parameter 'feature_names' must be a non-empty list of str")
    feat_cols = list(feature_names)
    if any(not isinstance(c, str) or not c.strip() for c in feat_cols):
        raise ValueError("Parameter 'feature_names' must contain non-empty strings")
    if len(feat_cols) != len(set(feat_cols)):
        raise ValueError("Parameter 'feature_names' contains duplicate column names")
    forbidden_hit = sorted(set(feat_cols) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden_hit:
        raise ValueError(
            f"Forbidden label column(s) cannot appear in feature_names: {forbidden_hit}"
        )

    if not isinstance(stage, str) or stage not in ("dev", "test"):
        raise ValueError(f"Parameter 'stage' must be 'dev' or 'test', got {stage!r}")
    if isinstance(drop_initial_days, (bool, np.bool_)) or not isinstance(
        drop_initial_days, (int, np.integer)
    ):
        raise ValueError(
            "Parameter 'drop_initial_days' must be a non-negative int (not bool)"
        )
    drop_days = int(drop_initial_days)
    if drop_days < 0:
        raise ValueError(
            f"Parameter 'drop_initial_days' must be >= 0, got {drop_days}"
        )
    if not isinstance(require_full_24h, bool):
        raise ValueError(
            "Parameter 'require_full_24h' must be bool, "
            f"got {type(require_full_24h).__name__}"
        )

    _validate_exact_date(train_end_date, "train_end_date")
    _validate_exact_date(val_start_date, "val_start_date")
    _validate_exact_date(val_end_date, "val_end_date")
    _validate_exact_date(test_start_date, "test_start_date")
    _validate_exact_date(test_end_date, "test_end_date")

    if stage == "dev":
        if not (train_end_date < val_start_date <= val_end_date < test_start_date):
            raise ValueError(
                "Invalid dev split boundaries: require "
                "train_end_date < val_start_date <= val_end_date < test_start_date"
            )
        if expected_train_key_sha256 is not None:
            _validate_hex64(expected_train_key_sha256, "expected_train_key_sha256")
        if expected_val_key_sha256 is not None:
            _validate_hex64(expected_val_key_sha256, "expected_val_key_sha256")
    else:
        if not (test_start_date < test_end_date):
            raise ValueError(
                "Invalid test split boundaries: require test_start_date < test_end_date"
            )
        _validate_hex64(locked_train_key_sha256, "locked_train_key_sha256")

    if len(df_feat.columns) != len(set(df_feat.columns)):
        raise ValueError("df_feat contains duplicate column names")

    work = normalize_obs_date_column(df_feat)
    required_cols = [
        "dataset_version",
        "city_id",
        "obs_date",
        "target_date",
        "rain_tomorrow",
        "history_complete",
        *feat_cols,
    ]
    if require_full_24h:
        required_cols.append("window_all_24h")
    missing = [c for c in required_cols if c not in work.columns]
    if missing:
        raise ValueError(f"df_feat is missing required column(s): {missing}")

    if len(work) == 0:
        raise ValueError("df_feat is empty")

    _validate_city_id_series(work["city_id"])
    _validate_single_dataset_version(work["dataset_version"])
    work["target_date"] = _parse_date_series(work["target_date"], "target_date")

    one_day = timedelta(days=1)
    bad_target = [
        i
        for i, (obs_d, tgt_d) in enumerate(
            zip(work["obs_date"].tolist(), work["target_date"].tolist())
        )
        if tgt_d != obs_d + one_day
    ]
    if bad_target:
        raise ValueError(
            f"Column 'target_date' must equal obs_date + 1 day; "
            f"found {len(bad_target)} mismatched row(s)"
        )

    if bool(work.duplicated(subset=["city_id", "obs_date"]).any()):
        dup_count = int(work.duplicated(subset=["city_id", "obs_date"]).sum())
        raise ValueError(
            f"Found {dup_count} duplicate (city_id, obs_date) key row(s)"
        )

    work = work.sort_values(["city_id", "obs_date"], kind="mergesort").reset_index(
        drop=True
    )
    hist_flags = _validate_bool_flag_series(work["history_complete"], "history_complete")
    work["_hist_ok"] = hist_flags
    if require_full_24h:
        work["_h24_ok"] = _validate_bool_flag_series(
            work["window_all_24h"], "window_all_24h"
        )
    else:
        work["_h24_ok"] = True

    if stage == "dev":
        if any(d >= test_start_date for d in work["obs_date"].tolist()):
            raise ValueError(
                f"Holdout rows with obs_date >= {test_start_date.isoformat()} "
                "are forbidden when stage='dev'"
            )

        # Partition train & apply D-008 cross-boundary exclusion
        train_raw = work.loc[work["obs_date"] <= train_end_date]
        if len(train_raw) == 0:
            raise ValueError("Split 'train' has no rows <= train_end_date")
        train_cross_mask = train_raw["target_date"] > train_end_date
        dropped_cross_train = int(train_cross_mask.sum())
        train_cur = train_raw.loc[~train_cross_mask]

        # D-011 initial-day drop (per city, anchored to min obs_date in train_raw)
        if drop_days > 0 and len(train_cur) > 0:
            city_min_dates = train_raw.groupby("city_id")["obs_date"].min().to_dict()
            init_drop_mask = np.fromiter(
                (
                    obs_d < city_min_dates[cid] + timedelta(days=drop_days)
                    for cid, obs_d in zip(
                        train_cur["city_id"].tolist(), train_cur["obs_date"].tolist()
                    )
                ),
                dtype=bool,
                count=len(train_cur),
            )
            dropped_init_train = int(init_drop_mask.sum())
            train_cur = train_cur.loc[~init_drop_mask]
        else:
            dropped_init_train = 0

        # Sequential profile-independent history & 24h filters (NEVER features_all_finite!)
        hist_drop_train = ~train_cur["_hist_ok"].to_numpy(dtype=bool)
        dropped_hist_train = int(hist_drop_train.sum())
        train_cur = train_cur.loc[~hist_drop_train]

        if require_full_24h:
            h24_drop_train = ~train_cur["_h24_ok"].to_numpy(dtype=bool)
            dropped_h24_train = int(h24_drop_train.sum())
            train_cur = train_cur.loc[~h24_drop_train]
        else:
            dropped_h24_train = 0

        # Partition val & apply D-008 cross-boundary exclusion
        val_raw = work.loc[
            (work["obs_date"] >= val_start_date) & (work["obs_date"] <= val_end_date)
        ]
        if len(val_raw) == 0:
            raise ValueError(
                "Split 'val' has no rows in [val_start_date, val_end_date]"
            )
        val_cross_mask = val_raw["target_date"] > val_end_date
        dropped_cross_val = int(val_cross_mask.sum())
        val_cur = val_raw.loc[~val_cross_mask]

        hist_drop_val = ~val_cur["_hist_ok"].to_numpy(dtype=bool)
        dropped_hist_val = int(hist_drop_val.sum())
        val_cur = val_cur.loc[~hist_drop_val]

        if require_full_24h:
            h24_drop_val = ~val_cur["_h24_ok"].to_numpy(dtype=bool)
            dropped_h24_val = int(h24_drop_val.sum())
            val_cur = val_cur.loc[~h24_drop_val]
        else:
            dropped_h24_val = 0

        # Fail-fast finiteness & label checks on finalized cohorts
        train_pack = _validate_and_pack_split(
            train_cur, "train", feat_cols, require_label=True
        )
        val_pack = _validate_and_pack_split(
            val_cur, "val", feat_cols, require_label=True
        )

        # Boundary assertions (uses configured test_start_date — zero 2024 rows needed!)
        max_train_target = max(train_pack["X"]["target_date"])
        min_val_obs = min(val_pack["X"]["obs_date"])
        max_val_target = max(val_pack["X"]["target_date"])
        if not (max_train_target <= train_end_date < val_start_date <= min_val_obs):
            raise ValueError("Train/val strict boundary invariant violated")
        if not (max_val_target <= val_end_date < test_start_date):
            raise ValueError("Val/test strict boundary invariant violated")

        train_hash = compute_cohort_key_sha256(train_pack["X"])
        val_hash = compute_cohort_key_sha256(val_pack["X"])
        if (
            expected_train_key_sha256 is not None
            and train_hash != expected_train_key_sha256
        ):
            raise ValueError(
                f"Cohort key SHA-256 mismatch for 'train': expected "
                f"{expected_train_key_sha256}, got {train_hash}"
            )
        if expected_val_key_sha256 is not None and val_hash != expected_val_key_sha256:
            raise ValueError(
                f"Cohort key SHA-256 mismatch for 'val': expected "
                f"{expected_val_key_sha256}, got {val_hash}"
            )

        return {
            "train": train_pack,
            "val": val_pack,
            "test": None,
            "inference_last_day": None,
            "train_key_sha256": train_hash,
            "val_key_sha256": val_hash,
            "test_key_sha256": None,
            "counts": {
                "dropped_cross_boundary_train": dropped_cross_train,
                "dropped_cross_boundary_val": dropped_cross_val,
                "dropped_initial_days_train": dropped_init_train,
                "dropped_incomplete_history_train": dropped_hist_train,
                "dropped_incomplete_history_val": dropped_hist_val,
                "dropped_partial_24h_train": dropped_h24_train,
                "dropped_partial_24h_val": dropped_h24_val,
                "model_ready_train": len(train_pack["X"]),
                "model_ready_val": len(val_pack["X"]),
            },
        }

    # stage == "test" (drop_initial_days is NOT applied; history_only provides 7+ day tail)
    if any(d > test_end_date for d in work["obs_date"].tolist()):
        raise ValueError(
            f"Rows with obs_date > test_end_date ({test_end_date.isoformat()}) "
            "are forbidden when stage='test'"
        )

    history_only = work.loc[work["obs_date"] < test_start_date]
    history_only_rows = int(len(history_only))

    test_raw = work.loc[
        (work["obs_date"] >= test_start_date) & (work["obs_date"] < test_end_date)
    ]
    inf_raw = work.loc[work["obs_date"] == test_end_date]

    hist_drop_test = ~test_raw["_hist_ok"].to_numpy(dtype=bool)
    dropped_hist_test = int(hist_drop_test.sum())
    test_cur = test_raw.loc[~hist_drop_test]

    if require_full_24h:
        h24_drop_test = ~test_cur["_h24_ok"].to_numpy(dtype=bool)
        dropped_h24_test = int(h24_drop_test.sum())
        test_cur = test_cur.loc[~h24_drop_test]
    else:
        dropped_h24_test = 0

    inf_cur = inf_raw.loc[inf_raw["_hist_ok"].to_numpy(dtype=bool)]
    if require_full_24h:
        inf_cur = inf_cur.loc[inf_cur["_h24_ok"].to_numpy(dtype=bool)]

    test_pack = _validate_and_pack_split(
        test_cur, "test", feat_cols, require_label=True
    )
    inf_pack = _validate_and_pack_split(
        inf_cur, "inference_last_day", feat_cols, require_label=False
    )

    if min(test_pack["X"]["obs_date"]) < test_start_date:
        raise ValueError("Test lower boundary invariant violated")
    if max(test_pack["X"]["target_date"]) > test_end_date:
        raise ValueError("Test upper boundary invariant violated")

    test_hash = compute_cohort_key_sha256(test_pack["X"])
    return {
        "train": None,
        "val": None,
        "test": test_pack,
        "inference_last_day": inf_pack,
        "train_key_sha256": locked_train_key_sha256,
        "val_key_sha256": None,
        "test_key_sha256": test_hash,
        "counts": {
            "history_only_rows": history_only_rows,
            "dropped_incomplete_history_test": dropped_hist_test,
            "dropped_partial_24h_test": dropped_h24_test,
            "model_ready_test": len(test_pack["X"]),
            "inference_last_day": len(inf_pack["X"]),
        },
    }
