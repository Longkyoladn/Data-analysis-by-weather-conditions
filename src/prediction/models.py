"""Baseline models (BL-1..BL-3) and classifier fitting strictly on model_ready_train."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import stat
import tempfile
import time
import warnings
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.prediction.config import (
    ALLOWED_PASSTHROUGH_COLS,
    CORE_FEATURE_NAMES,
    DT_PARAM_GRID,
    EXTENDED_FEATURE_NAMES,
    F1_TOL,
    FORBIDDEN_FEATURE_COLUMNS,
    LR_PARAM_GRID,
    MODEL_FAMILIES,
    OFFICIAL_FEATURE_SETS,
    OFFICIAL_TEST_START_DATE,
    RANDOM_SEED,
    RF_PARAM_GRID,
    THRESHOLD_GRID,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    compute_feature_names_sha256,
)
from src.prediction.data_loader import (
    _parse_date_series,
    _validate_city_id_series,
    _validate_exact_date,
    normalize_obs_date_column,
)
from src.prediction.evaluate import (
    _check_series_index_alignment,
    build_threshold_sweep,
    compute_60_grid_sample_weights,
    compute_binary_classification_metrics,
    select_best_threshold,
    validate_real_scalar,
    validate_strict_binary_labels,
)
from src.prediction.features import _to_float64_no_bool, _validate_single_dataset_version
from src.prediction.splits import _validate_hex64, compute_cohort_key_sha256

_APPROVED_FEATURE_ALLOWLIST: frozenset[str] = frozenset(CORE_FEATURE_NAMES) | frozenset(
    EXTENDED_FEATURE_NAMES
)
_SUPPORTED_LR_SOLVERS: frozenset[str] = frozenset(
    {"lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"}
)
_PARAM_GRIDS_BY_FAMILY: dict[str, tuple[dict[str, Any], ...]] = {
    "logistic_regression": LR_PARAM_GRID,
    "decision_tree": DT_PARAM_GRID,
    "random_forest": RF_PARAM_GRID,
}
_FEATURE_NAMES_BY_SET: dict[str, tuple[str, ...]] = {
    "core": CORE_FEATURE_NAMES,
    "extended": EXTENDED_FEATURE_NAMES,
}


def _atomic_write_bytes(path: Path, payload: bytes) -> Path:
    """Atomically write raw bytes to path (fsync and close fd before os.replace)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Atomically write UTF-8 JSON to path (fsync and close fd before os.replace)."""
    serialized = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    return _atomic_write_bytes(path, serialized)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> Path:
    """Atomically write UTF-8 LF-normalized CSV to path."""
    serialized = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return _atomic_write_bytes(path, serialized)


def _validate_dev_window_bounds(
    train_end_date: date,
    val_start_date: date,
    val_end_date: date,
    test_start_date: date,
    enforce_strict_label_boundary: bool,
) -> tuple[date, date, date, date, bool]:
    """Validate dev split boundaries (strictly prior to official 2024 holdout start)."""
    if not isinstance(enforce_strict_label_boundary, bool):
        raise ValueError(
            "Parameter 'enforce_strict_label_boundary' must be a bool, "
            f"got {type(enforce_strict_label_boundary).__name__}"
        )
    tr_end = _validate_exact_date(train_end_date, "train_end_date")
    va_start = _validate_exact_date(val_start_date, "val_start_date")
    va_end = _validate_exact_date(val_end_date, "val_end_date")
    te_start = _validate_exact_date(test_start_date, "test_start_date")
    if not (tr_end < va_start <= va_end < te_start):
        raise ValueError(
            "Invalid dev window ordering; expected "
            "train_end_date < val_start_date <= val_end_date < test_start_date, "
            f"got ({tr_end}, {va_start}, {va_end}, {te_start})"
        )
    if te_start > OFFICIAL_TEST_START_DATE:
        raise ValueError(
            f"test_start_date ({te_start.isoformat()}) cannot exceed official holdout "
            f"start {OFFICIAL_TEST_START_DATE.isoformat()} during dev fitting/tuning"
        )
    return tr_end, va_start, va_end, te_start, enforce_strict_label_boundary


def _extract_and_validate_target_dates(x_df: pd.DataFrame, name: str) -> list[date]:
    """Compute obs_date + 1 day and verify against target_date column when present."""
    one_day = timedelta(days=1)
    obs_dates: list[date] = x_df["obs_date"].tolist()
    expected_targets = [d + one_day for d in obs_dates]
    if "target_date" in x_df.columns:
        parsed_targets = _parse_date_series(
            x_df["target_date"], f'{name}["X"]["target_date"]'
        ).tolist()
        bad_count = sum(
            1 for tgt_d, exp_d in zip(parsed_targets, expected_targets) if tgt_d != exp_d
        )
        if bad_count > 0:
            raise ValueError(
                f"'{name}[\"X\"][\"target_date\"]' must equal obs_date + 1 day; "
                f"found {bad_count} mismatched row(s)"
            )
    return expected_targets


def _validate_split_pack(
    pack: dict[str, Any],
    name: str = "train",
    *,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    enforce_strict_label_boundary: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, str, str, list[date]]:
    """Validate a {'X', 'y'} dev split dict for role, temporal bounds, and index alignment."""
    if name not in ("train", "val"):
        raise ValueError(f"Unsupported dev split role {name!r}; expected 'train' or 'val'")
    tr_end, va_start, va_end, te_start, strict_boundary = _validate_dev_window_bounds(
        train_end_date,
        val_start_date,
        val_end_date,
        test_start_date,
        enforce_strict_label_boundary,
    )
    if not isinstance(pack, dict) or "X" not in pack or "y" not in pack:
        raise ValueError(f"'{name}' must be a dict containing 'X' and 'y'")
    x_raw = pack["X"]
    if not isinstance(x_raw, pd.DataFrame) or len(x_raw) == 0:
        raise ValueError(f"'{name}[\"X\"]' must be a non-empty pandas.DataFrame")
    if len(x_raw.columns) != len(set(x_raw.columns)):
        raise ValueError(f"'{name}[\"X\"]' contains duplicate column names")
    forbidden = sorted(set(x_raw.columns) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(
            f"'{name}[\"X\"]' contains forbidden label column(s): {forbidden}"
        )
    for req in ("dataset_version", "city_id"):
        if req not in x_raw.columns:
            raise ValueError(f"'{name}[\"X\"]' is missing required column '{req}'")

    y_raw = pack["y"]
    if isinstance(y_raw, pd.Series):
        _check_series_index_alignment(x_raw.index, f'{name}["X"]', y_raw, f'{name}["y"]')

    x_df = normalize_obs_date_column(x_raw)
    dataset_version = _validate_single_dataset_version(x_df["dataset_version"])
    _validate_city_id_series(x_df["city_id"])
    if bool(x_df.duplicated(subset=["city_id", "obs_date"]).any()):
        raise ValueError(f"'{name}[\"X\"]' contains duplicate (city_id, obs_date) keys")

    if "split" in x_df.columns:
        split_s = x_df["split"]
        if split_s.isna().any():
            raise ValueError(f"'{name}[\"X\"][\"split\"]' contains missing values")
        bad_roles = sorted(
            {repr(v) for v in split_s.tolist() if not isinstance(v, str) or v != name}
        )
        if bad_roles:
            raise ValueError(
                f"'{name}[\"X\"][\"split\"]' contains unexpected split label(s) {bad_roles}; "
                f"expected strictly {name!r}"
            )

    obs_dates: list[date] = x_df["obs_date"].tolist()
    target_dates = _extract_and_validate_target_dates(x_df, name)
    min_obs, max_obs = min(obs_dates), max(obs_dates)
    max_tgt = max(target_dates)

    if max_obs >= te_start:
        raise ValueError(
            f"'{name}[\"X\"]' contains obs_date {max_obs.isoformat()} at or beyond "
            f"test_start_date {te_start.isoformat()}"
        )
    if max_tgt >= te_start:
        raise ValueError(
            f"'{name}[\"X\"]' contains target_date {max_tgt.isoformat()} at or beyond "
            f"test_start_date {te_start.isoformat()} (holdout label leakage blocked "
            "regardless of enforce_strict_label_boundary)"
        )
    if name == "train":
        if max_obs > tr_end:
            raise ValueError(
                f"'train' contains obs_date {max_obs.isoformat()} beyond "
                f"train_end_date {tr_end.isoformat()}"
            )
        if strict_boundary and max_tgt > tr_end:
            raise ValueError(
                f"'train' contains cross-boundary target_date {max_tgt.isoformat()} "
                f"beyond train_end_date {tr_end.isoformat()} (D-008 violation)"
            )
    else:
        if min_obs < va_start or max_obs > va_end:
            raise ValueError(
                f"'val' obs_date range [{min_obs.isoformat()}, {max_obs.isoformat()}] "
                f"falls outside [{va_start.isoformat()}, {va_end.isoformat()}]"
            )
        if strict_boundary and max_tgt > va_end:
            raise ValueError(
                f"'val' contains cross-boundary target_date {max_tgt.isoformat()} "
                f"beyond val_end_date {va_end.isoformat()} (D-008 violation)"
            )

    y_arr = validate_strict_binary_labels(y_raw, f'{name}["y"]')
    if len(y_arr) != len(x_df):
        raise ValueError(
            f"Length mismatch in '{name}': X ({len(x_df)}) vs y ({len(y_arr)})"
        )
    key_hash = _validate_hex64(compute_cohort_key_sha256(x_df), f"{name}_key_sha256")
    return x_df.reset_index(drop=True), y_arr, dataset_version, key_hash, target_dates


def _extract_months(x_df: pd.DataFrame) -> list[int]:
    """Extract calendar month integers 1..12 strictly from obs_date (checked vs month col)."""
    obs_months = [int(d.month) for d in x_df["obs_date"].tolist()]
    if "month" in x_df.columns:
        m_arr = _to_float64_no_bool(x_df["month"], "month")
        if not bool(np.isfinite(m_arr).all()):
            raise ValueError("Column 'month' contains NaN or infinite values")
        if not bool(np.array_equal(m_arr, np.asarray(obs_months, dtype=np.float64))):
            raise ValueError("Column 'month' disagrees with obs_date.month")
    return obs_months


def _extract_rain_today_binary(x_df: pd.DataFrame) -> np.ndarray:
    """Validate and extract finite binary {0, 1} rain_today array."""
    if "rain_today" not in x_df.columns:
        raise ValueError("Missing required column 'rain_today' for Persistence baseline")
    rt_arr = _to_float64_no_bool(x_df["rain_today"], "rain_today")
    if not bool(np.isfinite(rt_arr).all()) or not bool(
        ((rt_arr == 0.0) | (rt_arr == 1.0)).all()
    ):
        raise ValueError("Column 'rain_today' must contain strictly finite {0, 1}")
    return rt_arr.astype(np.int8)


def predict_baselines(
    baselines: dict[str, Any], x_df: pd.DataFrame
) -> dict[str, dict[str, np.ndarray]]:
    """Generate frozen baseline probabilities and hard predictions without refitting."""
    if not isinstance(x_df, pd.DataFrame) or len(x_df) == 0:
        raise ValueError("x_df must be a non-empty pandas.DataFrame")
    work = normalize_obs_date_column(x_df)
    _validate_city_id_series(work["city_id"])
    expected_ver = baselines["dataset_version"]
    if "dataset_version" not in work.columns:
        raise ValueError("x_df is missing required column 'dataset_version'")
    _validate_single_dataset_version(work["dataset_version"], expected_ver)

    n = len(work)
    maj_cls = int(baselines["majority_class"]["predicted_class"])
    maj_prob = np.full(n, 1.0 if maj_cls == 1 else 0.0, dtype=np.float64)
    maj_pred = np.full(n, maj_cls, dtype=np.int8)

    prior_cfg = baselines["historical_prior"]
    global_rate = float(prior_cfg["global_rate"])
    by_city: dict[str, float] = prior_cfg["by_city"]
    by_city_month: dict[str, dict[str, float]] = prior_cfg["by_city_month"]
    months = _extract_months(work)
    cities = work["city_id"].tolist()
    prior_prob = np.fromiter(
        (
            float(
                by_city_month.get(cid, {}).get(
                    str(m), by_city.get(cid, global_rate)
                )
            )
            for cid, m in zip(cities, months)
        ),
        dtype=np.float64,
        count=n,
    )
    prior_thr_default = float(prior_cfg["default_threshold"])
    prior_thr_opt = float(prior_cfg["val_f1_optimal_threshold"])

    pers_cfg = baselines["persistence"]
    p1 = float(pers_cfg["p_rain_given_rain_today_1"])
    p0 = float(pers_cfg["p_rain_given_rain_today_0"])
    rt = _extract_rain_today_binary(work)
    pers_prob = np.where(rt == 1, p1, p0).astype(np.float64)

    return {
        "majority_class": {
            "y_prob": maj_prob,
            "y_pred": maj_pred,
        },
        "historical_prior_default": {
            "y_prob": prior_prob,
            "y_pred": (prior_prob >= prior_thr_default).astype(np.int8),
        },
        "historical_prior_val_opt": {
            "y_prob": prior_prob,
            "y_pred": (prior_prob >= prior_thr_opt).astype(np.int8),
        },
        "persistence": {
            "y_prob": pers_prob,
            "y_pred": rt.astype(np.int8),
        },
    }


def score_baselines(
    baselines: dict[str, Any],
    x_df: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    *,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate all frozen baselines on (x_df, y_true) without refitting."""
    if isinstance(x_df, pd.DataFrame):
        _check_series_index_alignment(x_df.index, "x_df", y_true, "y_true")
        if sample_weight is not None:
            _check_series_index_alignment(x_df.index, "x_df", sample_weight, "sample_weight")
    preds = predict_baselines(baselines, x_df)
    prior_cfg = baselines["historical_prior"]
    return {
        "majority_class": compute_binary_classification_metrics(
            y_true,
            preds["majority_class"]["y_prob"],
            threshold=0.50,
            y_pred_override=preds["majority_class"]["y_pred"],
            sample_weight=sample_weight,
        ),
        "historical_prior_default_0_50": compute_binary_classification_metrics(
            y_true,
            preds["historical_prior_default"]["y_prob"],
            threshold=float(prior_cfg["default_threshold"]),
            sample_weight=sample_weight,
        ),
        "historical_prior_val_f1_opt": compute_binary_classification_metrics(
            y_true,
            preds["historical_prior_val_opt"]["y_prob"],
            threshold=float(prior_cfg["val_f1_optimal_threshold"]),
            sample_weight=sample_weight,
        ),
        "persistence": compute_binary_classification_metrics(
            y_true,
            preds["persistence"]["y_prob"],
            threshold=0.50,
            y_pred_override=preds["persistence"]["y_pred"],
            sample_weight=sample_weight,
        ),
    }


def fit_baselines(
    train: dict[str, Any],
    output_path: Path | None = None,
    *,
    val: dict[str, Any] | None = None,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    enforce_strict_label_boundary: bool = True,
) -> dict[str, Any]:
    """Fit BL-1 (Majority), BL-2 (Historical Prior city x month), and BL-3 (Persistence).

    All baseline probability parameters are estimated strictly on train (model_ready_train)
    within the configured dev window. If val is provided, both splits are validated for
    role, temporal ordering, and non-overlap before fitting, tuning, or writing output;
    only historical_prior.val_f1_optimal_threshold is tuned on val over THRESHOLD_GRID.
    """
    if val is not None and val is train:
        raise ValueError("'val' must be a distinct validation split, not 'train'")

    x_train, y_train, dataset_version, train_key_sha256, train_targets = (
        _validate_split_pack(
            train,
            "train",
            train_end_date=train_end_date,
            val_start_date=val_start_date,
            val_end_date=val_end_date,
            test_start_date=test_start_date,
            enforce_strict_label_boundary=enforce_strict_label_boundary,
        )
    )

    validated_val: tuple[pd.DataFrame, np.ndarray] | None = None
    if val is not None:
        x_val, y_val, val_version, val_key_sha256, _ = _validate_split_pack(
            val,
            "val",
            train_end_date=train_end_date,
            val_start_date=val_start_date,
            val_end_date=val_end_date,
            test_start_date=test_start_date,
            enforce_strict_label_boundary=enforce_strict_label_boundary,
        )
        if val_version != dataset_version:
            raise ValueError(
                f"val dataset_version ({val_version!r}) != train ({dataset_version!r})"
            )
        if val_key_sha256 == train_key_sha256:
            raise ValueError("'val' cohort keys are identical to 'train'")
        max_train_obs = max(x_train["obs_date"].tolist())
        min_val_obs = min(x_val["obs_date"].tolist())
        if max_train_obs >= min_val_obs:
            raise ValueError(
                f"'train' max obs_date ({max_train_obs.isoformat()}) must precede "
                f"'val' min obs_date ({min_val_obs.isoformat()})"
            )
        if enforce_strict_label_boundary:
            max_train_tgt = max(train_targets)
            if max_train_tgt >= min_val_obs:
                raise ValueError(
                    f"'train' max target_date ({max_train_tgt.isoformat()}) must precede "
                    f"'val' min obs_date ({min_val_obs.isoformat()}) under D-008"
                )
        validated_val = (x_val, y_val)

    train_row_count = int(len(x_train))

    # BL-1: Majority class
    global_rate = float(y_train.mean())
    predicted_class = 1 if global_rate >= 0.5 else 0

    # BL-2: Historical prior by city and (city, month) with string month keys "1".."12"
    months = _extract_months(x_train)
    prior_frame = pd.DataFrame(
        {"city_id": x_train["city_id"].tolist(), "month": months, "y": y_train}
    )
    by_city: dict[str, float] = {
        str(cid): float(rate)
        for cid, rate in prior_frame.groupby("city_id", sort=True)["y"].mean().items()
    }
    by_city_month: dict[str, dict[str, float]] = {}
    for (cid, m_val), rate in (
        prior_frame.groupby(["city_id", "month"], sort=True)["y"].mean().items()
    ):
        by_city_month.setdefault(str(cid), {})[str(int(m_val))] = float(rate)

    # BL-3: Persistence P(rain_tomorrow=1 | rain_today) strictly on model_ready_train
    rt_train = _extract_rain_today_binary(x_train)
    mask_1 = rt_train == 1
    mask_0 = rt_train == 0
    if not bool(mask_1.any()) or not bool(mask_0.any()):
        raise ValueError(
            "Persistence baseline requires both rain_today==0 and rain_today==1 in train"
        )
    p_rain_1 = float(y_train[mask_1].mean())
    p_rain_0 = float(y_train[mask_0].mean())

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_version": dataset_version,
        "train_row_count": train_row_count,
        "train_key_sha256": train_key_sha256,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "majority_class": {
            "predicted_class": predicted_class,
            "train_positive_rate": global_rate,
        },
        "historical_prior": {
            "global_rate": global_rate,
            "by_city": by_city,
            "by_city_month": by_city_month,
            "default_threshold": 0.50,
            "val_f1_optimal_threshold": 0.50,
        },
        "persistence": {
            "p_rain_given_rain_today_1": p_rain_1,
            "p_rain_given_rain_today_0": p_rain_0,
            "binary_rule": "rain_today",
        },
    }

    if validated_val is not None:
        x_val, y_val = validated_val
        val_prob = predict_baselines(payload, x_val)["historical_prior_default"]["y_prob"]
        sweep = build_threshold_sweep(y_val, val_prob, thresholds=THRESHOLD_GRID)
        best_thr = select_best_threshold(sweep, f1_tol=F1_TOL)
        payload["historical_prior"]["val_f1_optimal_threshold"] = float(
            best_thr["threshold"]
        )

    if output_path is not None:
        _atomic_write_json(Path(output_path), payload)
    return payload


_SUPPORTED_BASELINES_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})


def _reject_json_constant(token: str) -> Any:
    """Reject non-standard JSON numeric constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Invalid non-standard JSON constant: {token!r}")


def _load_baselines_bundle_with_digest_and_size(
    path: Path, expected_dataset_version: str | None = None
) -> tuple[dict[str, Any], str, int]:
    """Read baselines_bundle.json once and return (payload, sha256, size_bytes)."""
    bundle_path = Path(path)
    try:
        with bundle_path.open("rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise FileNotFoundError(f"Baselines bundle is not a regular file: {bundle_path}")
            raw_bytes = handle.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Baselines bundle not found: {bundle_path}") from None
    except (IsADirectoryError, PermissionError) as exc:
        if bundle_path.is_dir():
            raise FileNotFoundError(f"Baselines bundle not found (is directory): {bundle_path}") from exc
        raise ValueError(f"Unreadable baselines bundle JSON at {bundle_path}") from exc
    except OSError as exc:
        raise ValueError(f"Unreadable baselines bundle JSON at {bundle_path}") from exc

    size_bytes = len(raw_bytes)
    file_sha = _validate_hex64(hashlib.sha256(raw_bytes).hexdigest(), "baselines_sha256")
    try:
        data = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Corrupted baselines bundle JSON at {bundle_path}") from exc
    if not isinstance(data, dict):
        raise ValueError("Baselines bundle JSON root must be an object")

    required_top = (
        "schema_version",
        "dataset_version",
        "train_row_count",
        "train_key_sha256",
        "created_at",
        "majority_class",
        "historical_prior",
        "persistence",
    )
    missing = [k for k in required_top if k not in data]
    if missing:
        raise ValueError(f"Baselines bundle missing required key(s): {missing}")

    schema_ver = data["schema_version"]
    if not isinstance(schema_ver, str) or schema_ver not in _SUPPORTED_BASELINES_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported baselines bundle schema_version {schema_ver!r}; "
            f"expected one of {sorted(_SUPPORTED_BASELINES_SCHEMA_VERSIONS)}"
        )

    created_at = data["created_at"]
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError("Baselines bundle 'created_at' must be a non-empty str")

    ver = data["dataset_version"]
    if not isinstance(ver, str) or not ver.strip():
        raise ValueError("Baselines bundle 'dataset_version' must be a non-empty str")
    if expected_dataset_version is not None and ver != expected_dataset_version:
        raise ValueError(
            f"Baselines dataset_version mismatch: expected {expected_dataset_version!r}, "
            f"got {ver!r}"
        )

    rc = data["train_row_count"]
    if isinstance(rc, bool) or not isinstance(rc, int) or rc <= 0:
        raise ValueError("Baselines bundle 'train_row_count' must be a positive int")
    _validate_hex64(data["train_key_sha256"], "baselines.train_key_sha256")

    maj = data["majority_class"]
    if not isinstance(maj, dict) or maj.get("predicted_class") not in (0, 1) or isinstance(
        maj.get("predicted_class"), bool
    ):
        raise ValueError("Invalid 'majority_class' section in baselines bundle")
    validate_real_scalar(
        maj.get("train_positive_rate"), "majority_class.train_positive_rate", min_val=0.0, max_val=1.0
    )

    prior = data["historical_prior"]
    if not isinstance(prior, dict):
        raise ValueError("Invalid 'historical_prior' section in baselines bundle")
    validate_real_scalar(prior.get("global_rate"), "historical_prior.global_rate", min_val=0.0, max_val=1.0)
    validate_real_scalar(
        prior.get("default_threshold"),
        "historical_prior.default_threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    validate_real_scalar(
        prior.get("val_f1_optimal_threshold"),
        "historical_prior.val_f1_optimal_threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    if not isinstance(prior.get("by_city"), dict) or not isinstance(
        prior.get("by_city_month"), dict
    ):
        raise ValueError("Invalid 'by_city' or 'by_city_month' in baselines bundle")
    valid_months = {str(m) for m in range(1, 13)}
    for cid, rate in prior["by_city"].items():
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Invalid city key in baselines 'by_city'")
        validate_real_scalar(rate, f"by_city[{cid!r}]", min_val=0.0, max_val=1.0)
    for cid, m_map in prior["by_city_month"].items():
        if not isinstance(cid, str) or not cid.strip() or not isinstance(m_map, dict):
            raise ValueError("Invalid entry in baselines 'by_city_month'")
        for m_key, rate in m_map.items():
            if m_key not in valid_months:
                raise ValueError(
                    f"Invalid month key {m_key!r} in baselines 'by_city_month[{cid!r}]'"
                )
            validate_real_scalar(
                rate, f"by_city_month[{cid!r}][{m_key!r}]", min_val=0.0, max_val=1.0
            )

    pers = data["persistence"]
    if not isinstance(pers, dict):
        raise ValueError("Invalid 'persistence' section in baselines bundle")
    validate_real_scalar(
        pers.get("p_rain_given_rain_today_1"),
        "persistence.p_rain_given_rain_today_1",
        min_val=0.0,
        max_val=1.0,
    )
    validate_real_scalar(
        pers.get("p_rain_given_rain_today_0"),
        "persistence.p_rain_given_rain_today_0",
        min_val=0.0,
        max_val=1.0,
    )
    if pers.get("binary_rule") != "rain_today":
        raise ValueError("Invalid 'persistence.binary_rule' in baselines bundle")
    return data, file_sha, size_bytes


def _load_baselines_bundle_with_sha256(
    path: Path, expected_dataset_version: str | None = None
) -> tuple[dict[str, Any], str]:
    """Read baselines_bundle.json once and return (validated_payload, raw_bytes_sha256)."""
    data, file_sha, _ = _load_baselines_bundle_with_digest_and_size(
        path, expected_dataset_version=expected_dataset_version
    )
    return data, file_sha


def load_baselines_bundle(
    path: Path, expected_dataset_version: str | None = None
) -> dict[str, Any]:
    """Load and validate a frozen baselines_bundle.json artifact."""
    data, _ = _load_baselines_bundle_with_sha256(
        path, expected_dataset_version=expected_dataset_version
    )
    return data


def _normalize_class_weight(value: Any) -> str | None:
    """Validate class_weight parameter (None or 'balanced')."""
    if value is None:
        return None
    if isinstance(value, str) and value == "balanced":
        return "balanced"
    raise ValueError(
        f"Invalid class_weight {value!r}; expected None or 'balanced'"
    )


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate a strict positive integer hyperparameter (rejecting bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Hyperparameter '{name}' must be a positive int, got {value!r}")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"Hyperparameter '{name}' must be >= 1, got {iv}")
    return iv


def _validate_feature_columns(
    feature_names: Sequence[str] | None, x_columns: pd.Index
) -> list[str]:
    """Resolve and strictly validate approved model feature columns (blocking metadata/labels)."""
    if feature_names is None:
        feat_cols = [str(c) for c in x_columns if c not in ALLOWED_PASSTHROUGH_COLS]
    else:
        if isinstance(feature_names, (str, bytes)) or not isinstance(feature_names, Sequence):
            raise ValueError(
                "Parameter 'feature_names' must be a sequence of column name strings"
            )
        feat_cols = []
        for col in feature_names:
            if not isinstance(col, str) or not col.strip():
                raise ValueError(
                    f"Invalid feature name {col!r}; expected non-empty string"
                )
            feat_cols.append(col)
    if not feat_cols:
        raise ValueError("No feature columns resolved for candidate model")
    if len(feat_cols) != len(set(feat_cols)):
        raise ValueError("Duplicate column names in feature_names")
    forbidden = sorted(set(feat_cols) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(f"Forbidden label column(s) in feature_names: {forbidden}")
    passthrough = sorted(set(feat_cols) & ALLOWED_PASSTHROUGH_COLS)
    if passthrough:
        raise ValueError(
            f"Forbidden metadata/passthrough column(s) in feature_names: {passthrough}"
        )
    unapproved = sorted(set(feat_cols) - _APPROVED_FEATURE_ALLOWLIST)
    if unapproved:
        raise ValueError(
            f"Unapproved feature column(s) outside CORE/EXTENDED allow-list: {unapproved}"
        )
    missing = [c for c in feat_cols if c not in x_columns]
    if missing:
        raise ValueError(f"Input feature frame missing required column(s): {missing}")
    return feat_cols


def _extract_finite_feature_frame(x_df: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    """Extract ordered finite float64 feature DataFrame rejecting bool and complex dtypes."""
    feat_dict: dict[str, np.ndarray] = {}
    for col in feat_cols:
        series = x_df[col]
        if pd.api.types.is_complex_dtype(series.dtype):
            raise ValueError(
                f"Feature column '{col}' must contain real numbers, "
                f"got complex dtype {series.dtype}"
            )
        arr = _to_float64_no_bool(series, col)
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"Feature column '{col}' contains NaN or infinite values")
        feat_dict[col] = arr
    return pd.DataFrame(feat_dict, index=pd.RangeIndex(len(x_df)))


def _validate_random_state_match(hp: dict[str, Any], seed: int) -> None:
    """Reject hyperparams['random_state'] when invalid or inconsistent with random_seed."""
    if "random_state" not in hp:
        return
    raw_rs = hp["random_state"]
    if isinstance(raw_rs, (bool, np.bool_)) or not isinstance(raw_rs, (int, np.integer)):
        raise ValueError(
            f"Hyperparameter 'random_state' must be an int (not bool/None), got {raw_rs!r}"
        )
    if int(raw_rs) != seed:
        raise ValueError(
            f"Hyperparameter random_state ({int(raw_rs)}) disagrees with random_seed ({seed})"
        )


def _validate_max_features(value: Any) -> str | int | float | None:
    """Validate RandomForest max_features (None, 'sqrt', 'log2', int >= 1, or float in (0, 1])."""
    if value is None:
        return None
    if isinstance(value, str):
        if value in ("sqrt", "log2"):
            return value
        raise ValueError(f"Invalid max_features {value!r}; expected 'sqrt', 'log2', None, int, or float")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Hyperparameter 'max_features' cannot be bool")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv < 1:
            raise ValueError(f"Integer max_features must be >= 1, got {iv}")
        return iv
    return validate_real_scalar(
        value, "max_features", min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True
    )


def _validate_dev_pair(
    train: dict[str, Any],
    val: dict[str, Any],
    *,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    enforce_strict_label_boundary: bool = True,
) -> tuple[
    tuple[pd.DataFrame, np.ndarray, str, str],
    tuple[pd.DataFrame, np.ndarray, str],
]:
    """Validate paired dev (train, val) splits for role, non-overlap, and temporal order."""
    if val is train:
        raise ValueError("'val' must be a distinct validation split, not 'train'")
    x_train, y_train, dataset_version, train_key_sha256, train_targets = (
        _validate_split_pack(
            train,
            "train",
            train_end_date=train_end_date,
            val_start_date=val_start_date,
            val_end_date=val_end_date,
            test_start_date=test_start_date,
            enforce_strict_label_boundary=enforce_strict_label_boundary,
        )
    )
    x_val, y_val, val_version, val_key_sha256, _ = _validate_split_pack(
        val,
        "val",
        train_end_date=train_end_date,
        val_start_date=val_start_date,
        val_end_date=val_end_date,
        test_start_date=test_start_date,
        enforce_strict_label_boundary=enforce_strict_label_boundary,
    )
    if val_version != dataset_version:
        raise ValueError(
            f"val dataset_version ({val_version!r}) != train ({dataset_version!r})"
        )
    if val_key_sha256 == train_key_sha256:
        raise ValueError("'val' cohort keys are identical to 'train'")
    max_train_obs = max(x_train["obs_date"].tolist())
    min_val_obs = min(x_val["obs_date"].tolist())
    if max_train_obs >= min_val_obs:
        raise ValueError(
            f"'train' max obs_date ({max_train_obs.isoformat()}) must precede "
            f"'val' min obs_date ({min_val_obs.isoformat()})"
        )
    if enforce_strict_label_boundary:
        max_train_tgt = max(train_targets)
        if max_train_tgt >= min_val_obs:
            raise ValueError(
                f"'train' max target_date ({max_train_tgt.isoformat()}) must precede "
                f"'val' min obs_date ({min_val_obs.isoformat()}) under D-008"
            )
    return (
        (x_train, y_train, dataset_version, train_key_sha256),
        (x_val, y_val, val_key_sha256),
    )


def fit_candidate(
    train: dict[str, Any],
    model_family: str,
    hyperparams: dict[str, Any] | None = None,
    *,
    feature_names: Sequence[str] | None = None,
    random_seed: int = RANDOM_SEED,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    enforce_strict_label_boundary: bool = True,
) -> dict[str, Any]:
    """Fit a preprocessor and raw classifier strictly on train (never returning a Pipeline).

    Compatible with TC-TRAIN-01: returns a dict containing fitted 'preprocessor' and raw
    'model' along with feature_names and train cohort provenance. Enforces approved
    CORE/EXTENDED feature allow-list (blocking metadata/passthrough columns) and rejects
    hyperparams['random_state'] mismatches against random_seed.
    """
    if not isinstance(model_family, str) or model_family not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported model_family {model_family!r}; expected one of {MODEL_FAMILIES}"
        )
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(
        random_seed, (int, np.integer)
    ):
        raise ValueError("Parameter 'random_seed' must be an int (not bool)")
    seed = int(random_seed)
    if hyperparams is not None and not isinstance(hyperparams, dict):
        raise ValueError(
            f"Parameter 'hyperparams' must be a dict or None, got {type(hyperparams).__name__}"
        )
    hp = dict(hyperparams) if hyperparams is not None else {}
    _validate_random_state_match(hp, seed)

    x_train, y_train, dataset_version, train_key_sha256, _ = _validate_split_pack(
        train,
        "train",
        train_end_date=train_end_date,
        val_start_date=val_start_date,
        val_end_date=val_end_date,
        test_start_date=test_start_date,
        enforce_strict_label_boundary=enforce_strict_label_boundary,
    )
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training labels must contain both classes 0 and 1")

    feat_cols = _validate_feature_columns(feature_names, x_train.columns)
    x_feat = _extract_finite_feature_frame(x_train, feat_cols)

    if model_family == "logistic_regression":
        unknown = sorted(set(hp) - {"C", "class_weight", "solver", "max_iter", "random_state"})
        if unknown:
            raise ValueError(f"Unknown logistic_regression hyperparameter(s): {unknown}")
        c_val = validate_real_scalar(
            hp.get("C", 1.0), "C", min_val=0.0, min_inclusive=False
        )
        cw = _normalize_class_weight(hp.get("class_weight", None))
        solver = hp.get("solver", "lbfgs")
        if not isinstance(solver, str) or solver not in _SUPPORTED_LR_SOLVERS:
            raise ValueError(
                f"Invalid logistic_regression solver {solver!r}; "
                f"expected one of {sorted(_SUPPORTED_LR_SOLVERS)}"
            )
        max_iter = _validate_positive_int(hp.get("max_iter", 1000), "max_iter")
        params: dict[str, Any] = {
            "C": c_val,
            "class_weight": cw,
            "solver": solver,
            "max_iter": max_iter,
            "random_state": seed,
        }
        preprocessor: Any = StandardScaler().fit(x_feat)
        x_trans = preprocessor.transform(x_feat)
        model: Any = LogisticRegression(**params).fit(x_trans, y_train)
    elif model_family == "decision_tree":
        unknown = sorted(set(hp) - {"max_depth", "min_samples_leaf", "class_weight", "random_state"})
        if unknown:
            raise ValueError(f"Unknown decision_tree hyperparameter(s): {unknown}")
        md = _validate_positive_int(hp["max_depth"], "max_depth") if hp.get("max_depth") is not None else None
        msl = _validate_positive_int(hp.get("min_samples_leaf", 20), "min_samples_leaf")
        cw = _normalize_class_weight(hp.get("class_weight", None))
        params = {
            "max_depth": md,
            "min_samples_leaf": msl,
            "class_weight": cw,
            "random_state": seed,
        }
        preprocessor = FunctionTransformer(validate=False).fit(x_feat)
        x_trans = preprocessor.transform(x_feat)
        model = DecisionTreeClassifier(**params).fit(x_trans, y_train)
    else:  # random_forest
        unknown = sorted(
            set(hp)
            - {
                "n_estimators",
                "max_depth",
                "min_samples_leaf",
                "max_features",
                "class_weight",
                "n_jobs",
                "random_state",
            }
        )
        if unknown:
            raise ValueError(f"Unknown random_forest hyperparameter(s): {unknown}")
        ne = _validate_positive_int(hp.get("n_estimators", 120), "n_estimators")
        md = _validate_positive_int(hp["max_depth"], "max_depth") if hp.get("max_depth") is not None else None
        msl = _validate_positive_int(hp.get("min_samples_leaf", 20), "min_samples_leaf")
        mf = _validate_max_features(hp.get("max_features", "sqrt"))
        cw = _normalize_class_weight(hp.get("class_weight", None))
        raw_jobs = hp.get("n_jobs", 4)
        if (
            isinstance(raw_jobs, (bool, np.bool_))
            or not isinstance(raw_jobs, (int, np.integer))
            or int(raw_jobs) == 0
            or int(raw_jobs) < -1
        ):
            raise ValueError(f"Invalid n_jobs {raw_jobs!r}; expected -1 or int >= 1")
        n_jobs = int(raw_jobs)
        params = {
            "n_estimators": ne,
            "max_depth": md,
            "min_samples_leaf": msl,
            "max_features": mf,
            "class_weight": cw,
            "n_jobs": n_jobs,
            "random_state": seed,
        }
        preprocessor = FunctionTransformer(validate=False).fit(x_feat)
        x_trans = preprocessor.transform(x_feat)
        model = RandomForestClassifier(**params).fit(x_trans, y_train)

    if (
        isinstance(model, Pipeline)
        or not hasattr(model, "predict_proba")
        or not hasattr(model, "classes_")
        or not any(
            not isinstance(c, (bool, np.bool_)) and c == 1 for c in model.classes_
        )
    ):
        raise ValueError("Fitted estimator violated raw binary classifier contract")

    return {
        "preprocessor": preprocessor,
        "model": model,
        "feature_names": feat_cols,
        "feature_names_sha256": compute_feature_names_sha256(feat_cols),
        "model_family": model_family,
        "hyperparams": params,
        "dataset_version": dataset_version,
        "train_row_count": int(len(x_train)),
        "train_key_sha256": train_key_sha256,
        "random_seed": seed,
    }


def _resolve_positive_class_index(classes: Any) -> int:
    """Validate unique 1D estimator.classes_ and return index of positive class 1."""
    if isinstance(classes, (str, bytes)):
        raise ValueError("Estimator classes_ cannot be a str or bytes")
    if isinstance(classes, np.ndarray):
        if classes.ndim != 1:
            raise ValueError(f"Estimator classes_ must be 1D, got shape {classes.shape}")
        class_list = classes.tolist()
    elif isinstance(classes, Sequence):
        class_list = list(classes)
    else:
        try:
            arr = np.asarray(classes, dtype=object)
        except Exception as exc:
            raise ValueError("Estimator classes_ is not iterable") from exc
        if arr.ndim != 1:
            raise ValueError(f"Estimator classes_ must be 1D, got shape {arr.shape}")
        class_list = arr.tolist()
    if not class_list:
        raise ValueError("Estimator classes_ cannot be empty")

    seen: set[tuple[str, Any]] = set()
    matches: list[int] = []
    for idx, val in enumerate(class_list):
        if isinstance(val, (complex, np.complexfloating)):
            raise ValueError(f"Estimator classes_ contains complex label {val!r}")
        if isinstance(val, (bool, np.bool_)):
            key: tuple[str, Any] = ("bool", bool(val))
        elif isinstance(val, (int, np.integer)):
            key = ("num", int(val))
        elif isinstance(val, (float, np.floating)):
            fv = float(val)
            if not np.isfinite(fv):
                raise ValueError(f"Estimator classes_ contains non-finite label {val!r}")
            key = ("num", int(fv) if fv.is_integer() else fv)
        else:
            try:
                hash(val)
            except TypeError as exc:
                raise ValueError(f"Estimator classes_ contains unhashable label {val!r}") from exc
            key = ("other", val)
        if key in seen:
            raise ValueError(f"Estimator classes_ contains duplicate labels: {class_list!r}")
        seen.add(key)
        if not isinstance(val, (bool, np.bool_)) and val == 1:
            matches.append(idx)
    if len(matches) != 1:
        raise ValueError(
            f"Estimator classes_ must contain positive class 1 exactly once, got {class_list!r}"
        )
    return matches[0]


def _coerce_predict_proba_matrix(raw_obj: Any, expected_shape: tuple[int, int]) -> np.ndarray:
    """Validate raw predict_proba output strictly before converting to float64 in [0, 1]."""
    if isinstance(raw_obj, pd.DataFrame):
        if raw_obj.shape != expected_shape:
            raise ValueError(
                f"Unexpected predict_proba shape {raw_obj.shape}; expected {expected_shape}"
            )
        cols_out: list[np.ndarray] = []
        for col_idx in range(raw_obj.shape[1]):
            col_s = raw_obj.iloc[:, col_idx]
            if pd.api.types.is_bool_dtype(col_s.dtype):
                raise ValueError("predict_proba returned boolean values; expected real floats")
            if pd.api.types.is_complex_dtype(col_s.dtype):
                raise ValueError(
                    f"predict_proba returned complex dtype {col_s.dtype}; expected real floats"
                )
            if col_s.dtype == "object":
                cols_out.append(
                    np.asarray(
                        [
                            validate_real_scalar(
                                v,
                                "predict_proba",
                                min_val=0.0,
                                max_val=1.0,
                                min_inclusive=True,
                                max_inclusive=True,
                            )
                            for v in col_s.tolist()
                        ],
                        dtype=np.float64,
                    )
                )
            elif pd.api.types.is_integer_dtype(col_s.dtype) or pd.api.types.is_float_dtype(
                col_s.dtype
            ):
                if col_s.isna().any():
                    raise ValueError("predict_proba produced missing/NaN probabilities")
                cols_out.append(col_s.to_numpy(dtype=np.float64, copy=True))
            else:
                raise ValueError(
                    f"predict_proba returned unsupported dtype {col_s.dtype}; expected real floats"
                )
        raw_proba = np.column_stack(cols_out)
    elif isinstance(raw_obj, np.ndarray):
        raw_arr = np.asarray(raw_obj)
        if raw_arr.ndim != 2 or raw_arr.shape != expected_shape:
            raise ValueError(
                f"Unexpected predict_proba shape {raw_arr.shape}; expected {expected_shape}"
            )
        if raw_arr.dtype.kind == "c":
            raise ValueError(
                f"predict_proba returned complex dtype {raw_arr.dtype}; expected real floats"
            )
        if raw_arr.dtype.kind == "b":
            raise ValueError("predict_proba returned boolean values; expected real floats")
        if raw_arr.dtype == object:
            flat_vals = [
                validate_real_scalar(
                    v,
                    "predict_proba",
                    min_val=0.0,
                    max_val=1.0,
                    min_inclusive=True,
                    max_inclusive=True,
                )
                for v in raw_arr.ravel().tolist()
            ]
            raw_proba = np.asarray(flat_vals, dtype=np.float64).reshape(expected_shape)
        elif raw_arr.dtype.kind in ("i", "u", "f"):
            raw_proba = np.asarray(raw_arr, dtype=np.float64)
        else:
            raise ValueError(
                f"predict_proba returned unsupported dtype {raw_arr.dtype}; expected real floats"
            )
    else:
        raw_arr = np.asarray(raw_obj, dtype=object)
        if raw_arr.ndim != 2 or raw_arr.shape != expected_shape:
            raise ValueError(
                f"Unexpected predict_proba shape {raw_arr.shape}; expected {expected_shape}"
            )
        flat_vals = [
            validate_real_scalar(
                v,
                "predict_proba",
                min_val=0.0,
                max_val=1.0,
                min_inclusive=True,
                max_inclusive=True,
            )
            for v in raw_arr.ravel().tolist()
        ]
        raw_proba = np.asarray(flat_vals, dtype=np.float64).reshape(expected_shape)

    if not bool(np.isfinite(raw_proba).all()) or bool(
        ((raw_proba < 0.0) | (raw_proba > 1.0)).any()
    ):
        raise ValueError("predict_proba produced non-finite or out-of-range probabilities")
    return raw_proba


def predict_candidate_proba(fitted: dict[str, Any], x_df: pd.DataFrame) -> np.ndarray:
    """Score positive-class probability with single-pass preprocessor.transform."""
    if not isinstance(fitted, dict):
        raise ValueError("Parameter 'fitted' must be a dict returned by fit_candidate")
    for req in ("preprocessor", "model", "feature_names", "dataset_version"):
        if req not in fitted:
            raise ValueError(f"Fitted candidate dict missing required key '{req}'")
    preprocessor = fitted["preprocessor"]
    model = fitted["model"]
    if isinstance(model, Pipeline):
        raise ValueError("Fitted candidate 'model' must be a raw estimator, not a Pipeline")
    if not hasattr(preprocessor, "transform") or not callable(preprocessor.transform):
        raise ValueError("Fitted candidate 'preprocessor' must implement transform()")
    if (
        not hasattr(model, "predict_proba")
        or not callable(model.predict_proba)
        or not hasattr(model, "classes_")
    ):
        raise ValueError("Fitted candidate 'model' must expose predict_proba() and classes_")
    pos_idx = _resolve_positive_class_index(model.classes_)

    if not isinstance(x_df, pd.DataFrame) or len(x_df) == 0:
        raise ValueError("Input 'x_df' must be a non-empty pandas.DataFrame")
    if len(x_df.columns) != len(set(x_df.columns)):
        raise ValueError("Input 'x_df' contains duplicate column names")
    forbidden = sorted(set(x_df.columns) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(f"Input 'x_df' contains forbidden label column(s): {forbidden}")
    if "dataset_version" not in x_df.columns:
        raise ValueError("Input 'x_df' missing required column 'dataset_version'")
    in_version = _validate_single_dataset_version(x_df["dataset_version"])
    if in_version != fitted["dataset_version"]:
        raise ValueError(
            f"Input dataset_version ({in_version!r}) != fitted ({fitted['dataset_version']!r})"
        )

    feat_cols = _validate_feature_columns(fitted["feature_names"], x_df.columns)
    x_feat = _extract_finite_feature_frame(x_df, feat_cols)
    x_trans = preprocessor.transform(x_feat)
    expected_shape = (len(x_df), len(model.classes_))
    raw_proba = _coerce_predict_proba_matrix(model.predict_proba(x_trans), expected_shape)
    probs = np.ascontiguousarray(raw_proba[:, pos_idx], dtype=np.float64)
    return probs


def build_candidate_id(
    feature_set_name: str, model_family: str, hyperparams: dict[str, Any]
) -> str:
    """Build deterministic unique ASCII candidate_id for the fixed TV4 HPO grid."""
    if not isinstance(feature_set_name, str) or feature_set_name not in OFFICIAL_FEATURE_SETS:
        raise ValueError(
            f"Unsupported official feature_set_name {feature_set_name!r}; "
            f"expected one of {sorted(OFFICIAL_FEATURE_SETS)}"
        )
    if not isinstance(model_family, str) or model_family not in MODEL_FAMILIES:
        raise ValueError(f"Unsupported model_family {model_family!r}")
    cw_raw = _normalize_class_weight(hyperparams.get("class_weight", None))
    cw_tag = "none" if cw_raw is None else cw_raw
    if model_family == "logistic_regression":
        c_val = validate_real_scalar(hyperparams["C"], "C", min_val=0.0, min_inclusive=False)
        return f"{feature_set_name}__lr__c_{c_val:g}__cw_{cw_tag}"
    if model_family == "decision_tree":
        md = _validate_positive_int(hyperparams["max_depth"], "max_depth")
        msl = _validate_positive_int(hyperparams["min_samples_leaf"], "min_samples_leaf")
        return f"{feature_set_name}__dt__d_{md}__leaf_{msl}__cw_{cw_tag}"
    ne = _validate_positive_int(hyperparams["n_estimators"], "n_estimators")
    md = _validate_positive_int(hyperparams["max_depth"], "max_depth")
    msl = _validate_positive_int(hyperparams["min_samples_leaf"], "min_samples_leaf")
    return f"{feature_set_name}__rf__n_{ne}__d_{md}__leaf_{msl}__cw_{cw_tag}"


def evaluate_model_grid(
    train: dict[str, Any],
    val: dict[str, Any],
    *,
    feature_set_name: str,
    model_families: Sequence[str] = ("logistic_regression", "decision_tree"),
    expected_baselines: dict[str, Any] | Path | None = None,
    baselines_sha256: str | None = None,
    output_csv_path: Path | None = None,
    random_seed: int = RANDOM_SEED,
    train_end_date: date = TRAIN_END_DATE,
    val_start_date: date = VAL_START_DATE,
    val_end_date: date = VAL_END_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    enforce_strict_label_boundary: bool = True,
    progress_callback: Callable[[int, int, str, dict[str, Any]], None] | None = None,
) -> pd.DataFrame:
    """Fit and score the pre-specified fixed hyperparameter grid strictly on dev splits.

    Rejects unofficial feature sets (including 'experimental_unverified_ssrd'), checks
    3-way provenance against baselines_bundle when provided, captures sklearn
    ConvergenceWarning per LR fit, and records cohort key SHA-256 hashes on every row.
    """
    if not isinstance(feature_set_name, str) or feature_set_name not in OFFICIAL_FEATURE_SETS:
        raise ValueError(
            f"Unsupported official feature_set_name {feature_set_name!r}; "
            f"expected one of {sorted(OFFICIAL_FEATURE_SETS)}"
        )
    if isinstance(model_families, (str, bytes)) or not isinstance(model_families, Sequence):
        raise ValueError("Parameter 'model_families' must be a non-empty sequence of strings")
    families = list(model_families)
    if not families:
        raise ValueError("Parameter 'model_families' cannot be empty")
    if len(families) != len(set(families)):
        raise ValueError("Duplicate entries in 'model_families'")
    for fam in families:
        if not isinstance(fam, str) or fam not in MODEL_FAMILIES:
            raise ValueError(
                f"Unsupported model_family {fam!r}; expected one of {MODEL_FAMILIES}"
            )
    if isinstance(random_seed, (bool, np.bool_)) or not isinstance(
        random_seed, (int, np.integer)
    ):
        raise ValueError("Parameter 'random_seed' must be an int (not bool)")
    seed = int(random_seed)

    (
        (x_train, y_train, dataset_version, train_key_sha256),
        (x_val, y_val, val_key_sha256),
    ) = _validate_dev_pair(
        train,
        val,
        train_end_date=train_end_date,
        val_start_date=val_start_date,
        val_end_date=val_end_date,
        test_start_date=test_start_date,
        enforce_strict_label_boundary=enforce_strict_label_boundary,
    )
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training labels must contain both classes 0 and 1")
    if len(np.unique(y_val)) < 2:
        raise ValueError("Validation labels must contain both classes 0 and 1")

    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("Parameter 'progress_callback' must be callable or None")
    if output_csv_path is not None and not isinstance(output_csv_path, (str, Path)):
        raise ValueError("Parameter 'output_csv_path' must be a str, Path, or None")

    expected_cols = list(_FEATURE_NAMES_BY_SET[feature_set_name])
    feat_cols = _validate_feature_columns(expected_cols, x_train.columns)
    _validate_feature_columns(expected_cols, x_val.columns)
    feature_names_sha = compute_feature_names_sha256(feat_cols)

    expected_sha: str | None = None
    if baselines_sha256 is not None:
        if not isinstance(expected_baselines, (str, Path)):
            raise ValueError(
                "Parameter 'baselines_sha256' requires 'expected_baselines' to be a "
                "verified baseline file path (str or Path)"
            )
        expected_sha = _validate_hex64(baselines_sha256, "baselines_sha256")

    resolved_baselines_sha: str | None = None
    if expected_baselines is not None:
        verified_file_sha: str | None = None
        if isinstance(expected_baselines, (str, Path)):
            if isinstance(expected_baselines, str) and not expected_baselines.strip():
                raise ValueError("Parameter 'expected_baselines' path cannot be blank")
            b_path = Path(expected_baselines)
            b_payload, file_sha = _load_baselines_bundle_with_sha256(
                b_path, expected_dataset_version=dataset_version
            )
            if expected_sha is not None and expected_sha != file_sha:
                raise ValueError(
                    f"Provided baselines_sha256 ({expected_sha}) != "
                    f"file SHA-256 ({file_sha})"
                )
            verified_file_sha = file_sha
        elif isinstance(expected_baselines, dict):
            b_payload = expected_baselines
        else:
            raise ValueError(
                "expected_baselines must be a dict, Path, or None"
            )
        b_ver = b_payload.get("dataset_version")
        b_cnt = b_payload.get("train_row_count")
        b_hash = _validate_hex64(
            b_payload.get("train_key_sha256"), "baselines.train_key_sha256"
        )
        if b_ver != dataset_version:
            raise ValueError(
                f"Baselines dataset_version ({b_ver!r}) != train ({dataset_version!r})"
            )
        if isinstance(b_cnt, (bool, np.bool_)) or not isinstance(b_cnt, (int, np.integer)) or int(b_cnt) != len(x_train):
            raise ValueError(
                f"Baselines train_row_count ({b_cnt!r}) != train ({len(x_train)})"
            )
        if b_hash != train_key_sha256:
            raise ValueError(
                f"Baselines train_key_sha256 ({b_hash}) != train ({train_key_sha256})"
            )
        resolved_baselines_sha = verified_file_sha

    sw_60 = compute_60_grid_sample_weights(x_val["city_id"].tolist())
    # Pass validated normalized packs to fit_candidate while preserving exact window checks
    clean_train = {"X": x_train, "y": pd.Series(y_train, index=x_train.index, dtype="int8")}

    jobs: list[tuple[str, dict[str, Any]]] = [
        (fam, {**cfg, "random_state": seed})
        for fam in families
        for cfg in _PARAM_GRIDS_BY_FAMILY[fam]
    ]
    total_jobs = len(jobs)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, (fam, hp_cfg) in enumerate(jobs, start=1):
        cand_id = build_candidate_id(feature_set_name, fam, hp_cfg)
        if cand_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id generated: {cand_id!r}")
        seen_ids.add(cand_id)

        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fitted = fit_candidate(
                clean_train,
                fam,
                hp_cfg,
                feature_names=feat_cols,
                random_seed=seed,
                train_end_date=train_end_date,
                val_start_date=val_start_date,
                val_end_date=val_end_date,
                test_start_date=test_start_date,
                enforce_strict_label_boundary=enforce_strict_label_boundary,
            )
        saw_conv_warn = any(
            issubclass(w.category, ConvergenceWarning) for w in caught
        )
        val_prob = predict_candidate_proba(fitted, x_val)
        elapsed = round(time.perf_counter() - t0, 4)

        m_default = compute_binary_classification_metrics(
            y_val, val_prob, threshold=0.50
        )
        m_60g = compute_binary_classification_metrics(
            y_val, val_prob, threshold=0.50, sample_weight=sw_60
        )
        sweep = build_threshold_sweep(y_val, val_prob, thresholds=THRESHOLD_GRID)
        best_thr = select_best_threshold(sweep, f1_tol=F1_TOL)
        m_opt = compute_binary_classification_metrics(
            y_val, val_prob, threshold=float(best_thr["threshold"])
        )

        est = fitted["model"]
        n_iter_val: int | None = None
        tree_nodes: int | None = None
        tree_depth_actual: int | None = None
        converged = True
        if fam == "logistic_regression":
            n_iter_arr = getattr(est, "n_iter_", None)
            if n_iter_arr is not None:
                n_iter_val = int(np.max(n_iter_arr))
            converged = (not saw_conv_warn) and (
                n_iter_val is None or n_iter_val < int(fitted["hyperparams"]["max_iter"])
            )
        elif fam == "decision_tree":
            tree_nodes = int(est.tree_.node_count)
            tree_depth_actual = int(est.get_depth())

        cw_val = fitted["hyperparams"]["class_weight"]
        row: dict[str, Any] = {
            "candidate_id": cand_id,
            "feature_set_name": feature_set_name,
            "feature_count": int(len(feat_cols)),
            "feature_names_sha256": feature_names_sha,
            "model_family": fam,
            "class_weight": "none" if cw_val is None else str(cw_val),
            "C": float(fitted["hyperparams"]["C"]) if fam == "logistic_regression" else np.nan,
            "max_depth": int(fitted["hyperparams"]["max_depth"]) if fam in ("decision_tree", "random_forest") else pd.NA,
            "min_samples_leaf": int(fitted["hyperparams"]["min_samples_leaf"]) if fam in ("decision_tree", "random_forest") else pd.NA,
            "n_estimators": int(fitted["hyperparams"]["n_estimators"]) if fam == "random_forest" else pd.NA,
            "max_features": str(fitted["hyperparams"]["max_features"]) if fam == "random_forest" else "",
            "solver": str(fitted["hyperparams"]["solver"]) if fam == "logistic_regression" else "",
            "max_iter": int(fitted["hyperparams"]["max_iter"]) if fam == "logistic_regression" else pd.NA,
            "random_state": seed,
            "hyperparams_json": json.dumps(fitted["hyperparams"], sort_keys=True),
            "converged": bool(converged),
            "n_iter": n_iter_val if n_iter_val is not None else pd.NA,
            "tree_node_count": tree_nodes if tree_nodes is not None else pd.NA,
            "tree_depth_actual": tree_depth_actual if tree_depth_actual is not None else pd.NA,
            "fit_seconds": elapsed,
            "val_pr_auc": float(m_default["pr_auc"]),
            "val_roc_auc": float(m_default["roc_auc"]),
            "val_brier_score": float(m_default["brier_score"]),
            "val_accuracy_0_50": float(m_default["accuracy"]),
            "val_precision_0_50": float(m_default["precision"]),
            "val_recall_0_50": float(m_default["recall"]),
            "val_f1_0_50": float(m_default["f1"]),
            "val_opt_threshold": float(best_thr["threshold"]),
            "val_opt_f1": float(m_opt["f1"]),
            "val_opt_precision": float(m_opt["precision"]),
            "val_opt_recall": float(m_opt["recall"]),
            "val_opt_accuracy": float(m_opt["accuracy"]),
            "val_60g_pr_auc": float(m_60g["pr_auc"]),
            "val_60g_roc_auc": float(m_60g["roc_auc"]),
            "val_60g_brier_score": float(m_60g["brier_score"]),
            "val_60g_f1_0_50": float(m_60g["f1"]),
            "dataset_version": dataset_version,
            "train_row_count": int(len(x_train)),
            "train_key_sha256": train_key_sha256,
            "val_row_count": int(len(x_val)),
            "val_key_sha256": val_key_sha256,
            "baselines_sha256": resolved_baselines_sha or "",
            "bundle_size_bytes": pd.NA,
        }
        rows.append(row)
        if progress_callback is not None:
            progress_callback(idx, total_jobs, cand_id, copy.deepcopy(row))

    df_out = pd.DataFrame(rows)
    if output_csv_path is not None:
        _atomic_write_csv(Path(output_csv_path), df_out)
    return df_out
