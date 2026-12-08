"""Offline model bundle I/O, inference, and atomic one-shot holdout authorization."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import stat
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.prediction.config import (
    ALLOWED_PASSTHROUGH_COLS,
    DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR,
    FORBIDDEN_FEATURE_COLUMNS,
    HISTORY_WINDOW_DAYS,
    MODEL_FAMILIES,
    OFFICIAL_FEATURE_SETS,
    OFFICIAL_HISTORY_START_DATE,
    OFFICIAL_TEST_END_DATE,
    OFFICIAL_TEST_START_DATE,
    PROB_ATOL,
    WORKSPACE_WORK_DIR,
    compute_feature_names_sha256,
)
from src.prediction.evaluate import validate_real_scalar
from src.prediction.features import _validate_single_dataset_version
from src.prediction.models import (
    _atomic_write_bytes,
    _coerce_predict_proba_matrix,
    _extract_finite_feature_frame,
    _load_baselines_bundle_with_digest_and_size,
    _reject_json_constant,
    _resolve_positive_class_index,
)
from src.prediction.splits import _validate_hex64

_SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})
_VALID_MODES: frozenset[str] = frozenset({"evaluate", "recover_completed"})
_VALID_RECEIPT_STATUSES: frozenset[str] = frozenset({"IN_PROGRESS", "COMPLETED", "FAILED"})
_LOCK_ID_GUARD_TIMEOUT_SECONDS: float = 5.0
_LOCK_ID_GUARD_PERM_TIMEOUT_SECONDS: float = 1.0
_LOCK_ID_GUARD_POLL_SECONDS: float = 0.005
_CANONICAL_OUTPUT_LEASE_DIR: Path = (
    WORKSPACE_WORK_DIR / ".tv4_output_dir_leases"
).resolve()
DEFAULT_OUTPUT_LEASE_DIR: Path = _CANONICAL_OUTPUT_LEASE_DIR
_STAGE_LEASE_SCHEMA_VERSION: str = "1.0"
_STAGE_LEASE_PREFIX: str = ".tv4_stage_lease__"
_STAGE_LEASE_SUFFIX: str = ".lock"
_STAGE_LEASE_MUTEX_FILENAME: str = ".tv4_stage_lease_mutex.lock"
_STAGE_LEASE_MUTEX_TIMEOUT_SECONDS: float = 5.0
_STAGE_LEASE_MUTEX_PERM_TIMEOUT_SECONDS: float = 1.0
_STAGE_LEASE_POLL_SECONDS: float = 0.005
_IDENTITY_INPUT_FILENAMES: frozenset[str] = frozenset(
    {
        "locked_selection.json",
        "rain_model_bundle.joblib",
        "baselines_bundle.json",
    }
)
_FOREIGN_DEV_ONLY_FILENAMES: frozenset[str] = frozenset(
    {
        "dev_prediction_features.parquet",
        "validation_comparison.csv",
        "threshold_sweep_val.csv",
    }
)
_HOLDOUT_OUTPUT_FILENAMES: frozenset[str] = frozenset(
    {
        "metrics.json",
        "metrics_by_city.csv",
        "metrics_by_season.csv",
        "metrics_by_region.csv",
        "metrics_60_grids.csv",
        "test_predictions.parquet",
    }
)
_LEASE_HANDOFF_STATE = threading.local()
_LEASE_HANDOFF_REJECTED: object = object()
_PRELOADED_LOCK_STATE = threading.local()
_LOCK_SNAPSHOT_CONSUMED: object = object()
_REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "model",
    "preprocessor",
    "feature_names",
    "threshold",
    "dataset_version",
    "model_version",
    "created_at",
)
_REQUIRED_LOCK_KEYS: tuple[str, ...] = (
    "schema_version",
    "lock_id",
    "supersedes_lock_id",
    "dataset_version",
    "model_version",
    "candidate_id",
    "feature_set_name",
    "feature_names_sha256",
    "model_family",
    "hyperparams",
    "threshold",
    "train_row_count",
    "train_key_sha256",
    "val_row_count",
    "val_key_sha256",
    "val_metrics",
    "bundle_path_rel",
    "bundle_sha256",
    "bundle_size_bytes",
    "baselines_path_rel",
    "baselines_sha256",
    "baselines_size_bytes",
    "random_seed",
    "locked_at_utc",
    "approved_by_user",
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _validate_path_arg(value: Any, name: str) -> Path:
    """Validate that value is a non-blank str or Path."""
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError(f"Parameter '{name}' cannot be an empty path")
        return value
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"Parameter '{name}' cannot be a blank path")
        return Path(value)
    raise ValueError(
        f"Parameter '{name}' must be a str or Path, got {type(value).__name__}"
    )


def _validate_nonempty_str(value: Any, name: str) -> str:
    """Validate that value is a non-blank string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Field '{name}' must be a non-empty str, got {value!r}")
    return value


def _validate_strict_int(
    value: Any, name: str, *, min_val: int | None = None
) -> int:
    """Validate strict Python/NumPy integer (rejecting bool and float)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"Field '{name}' must be an int (not bool), got {type(value).__name__}: {value!r}"
        )
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"Field '{name}' must be >= {min_val}, got {iv}")
    return iv


def _read_regular_file_bytes_with_sha256_and_identity(
    path: Path,
    label: str,
    *,
    seen_file_ids: dict[tuple[int, int], str] | None = None,
    entry_rel: str | None = None,
) -> tuple[bytes, str, int, tuple[int, int] | None]:
    """Open a regular file once, optionally reject duplicate file IDs, and hash bytes."""
    target = Path(path)
    try:
        with target.open("rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise FileNotFoundError(f"{label} is not a regular file: {target}")
            file_id: tuple[int, int] | None = (
                (int(st.st_dev), int(st.st_ino)) if st.st_ino != 0 else None
            )
            if (
                seen_file_ids is not None
                and file_id is not None
                and file_id in seen_file_ids
            ):
                raise ValueError(
                    f"Duplicate physical artifact target: {entry_rel!r} refers to the "
                    f"same file as {seen_file_ids[file_id]!r}"
                )
            raw_bytes = handle.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} not found: {target}") from None
    except ValueError:
        raise
    except (IsADirectoryError, PermissionError) as exc:
        if target.is_dir():
            raise FileNotFoundError(f"{label} not found (is directory): {target}") from exc
        raise ValueError(f"Unreadable {label} at {target}") from exc
    except OSError as exc:
        raise ValueError(f"Unreadable {label} at {target}") from exc

    digest = _validate_hex64(hashlib.sha256(raw_bytes).hexdigest(), f"{label}_sha256")
    if seen_file_ids is not None and file_id is not None and entry_rel is not None:
        seen_file_ids[file_id] = entry_rel
    return raw_bytes, digest, len(raw_bytes), file_id


def _read_regular_file_bytes_with_sha256(
    path: Path, label: str
) -> tuple[bytes, str, int]:
    """Open a regular file exactly once and return (raw_bytes, sha256_hex, size_bytes)."""
    raw_bytes, digest, size_bytes, _ = _read_regular_file_bytes_with_sha256_and_identity(
        path, label
    )
    return raw_bytes, digest, size_bytes


def _parse_json_object_bytes(raw_bytes: bytes, label: str) -> dict[str, Any]:
    """Decode strict UTF-8 JSON object from raw bytes (rejecting NaN/Infinity)."""
    try:
        parsed = json.loads(
            raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Corrupted {label} JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} JSON root must be an object")
    return parsed


def _serialize_strict_json(payload: dict[str, Any]) -> bytes:
    """Serialize dict to strict UTF-8 JSON bytes (forbidding NaN/Infinity)."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")


def _validate_bundle_feature_names(raw_names: Any) -> list[str]:
    """Validate ordered unique non-empty bundle feature names without label/metadata cols."""
    if isinstance(raw_names, (str, bytes)) or not isinstance(raw_names, Sequence):
        raise ValueError("Bundle 'feature_names' must be a non-empty sequence of strings")
    names: list[str] = []
    for item in raw_names:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid feature name in bundle: {item!r}")
        names.append(item)
    if not names:
        raise ValueError("Bundle 'feature_names' cannot be empty")
    if len(names) != len(set(names)):
        raise ValueError("Bundle 'feature_names' contains duplicate column names")
    forbidden = sorted(set(names) & FORBIDDEN_FEATURE_COLUMNS)
    if forbidden:
        raise ValueError(f"Bundle 'feature_names' contains forbidden label column(s): {forbidden}")
    passthrough = sorted(set(names) & ALLOWED_PASSTHROUGH_COLS)
    if passthrough:
        raise ValueError(
            f"Bundle 'feature_names' contains metadata/passthrough column(s): {passthrough}"
        )
    return names


def _validate_bundle_dict(
    bundle: Any, *, expected_dataset_version: str | None = None
) -> tuple[list[str], float, int]:
    """Validate serialized/in-memory model bundle contract.

    Returns (validated_feature_names, validated_threshold, positive_class_index).
    """
    if not isinstance(bundle, dict):
        raise ValueError(f"Bundle must be a dict, got {type(bundle).__name__}")
    missing = [k for k in _REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Bundle missing required key(s): {missing}")

    if "schema_version" in bundle:
        sv = bundle["schema_version"]
        if not isinstance(sv, str) or sv not in _SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported bundle schema_version {sv!r}; "
                f"expected one of {sorted(_SUPPORTED_SCHEMA_VERSIONS)}"
            )

    if "feature_set_name" in bundle:
        fs = bundle["feature_set_name"]
        if not isinstance(fs, str) or fs not in OFFICIAL_FEATURE_SETS:
            raise ValueError(
                f"Unsupported bundle feature_set_name {fs!r}; "
                f"expected one of {sorted(OFFICIAL_FEATURE_SETS)}"
            )

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    if isinstance(model, Pipeline):
        raise ValueError("Bundle 'model' must be a raw classifier, not a sklearn Pipeline")
    if (
        not hasattr(model, "predict_proba")
        or not callable(model.predict_proba)
        or not hasattr(model, "classes_")
    ):
        raise ValueError("Bundle 'model' must expose callable predict_proba() and classes_")
    pos_idx = _resolve_positive_class_index(model.classes_)

    if not hasattr(preprocessor, "transform") or not callable(preprocessor.transform):
        raise ValueError("Bundle 'preprocessor' must expose callable transform()")

    feat_names = _validate_bundle_feature_names(bundle["feature_names"])
    threshold = validate_real_scalar(
        bundle["threshold"],
        "threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    ds_ver = _validate_nonempty_str(bundle["dataset_version"], "bundle.dataset_version")
    _validate_nonempty_str(bundle["model_version"], "bundle.model_version")
    _validate_nonempty_str(bundle["created_at"], "bundle.created_at")

    if expected_dataset_version is not None:
        exp_ver = _validate_nonempty_str(expected_dataset_version, "expected_dataset_version")
        if ds_ver != exp_ver:
            raise ValueError(
                f"Bundle dataset_version mismatch: expected {exp_ver!r}, got {ds_ver!r}"
            )
    return feat_names, threshold, pos_idx


def _verify_bundle_buffer_integrity(
    actual_sha: str,
    actual_size: int,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> None:
    """Verify bundle SHA-256 and byte length prior to any joblib deserialization."""
    if expected_sha256 is not None:
        exp_sha = _validate_hex64(expected_sha256, "expected_sha256")
        if actual_sha != exp_sha:
            raise ValueError(
                f"Bundle SHA-256 mismatch: lock={exp_sha} vs disk={actual_sha}"
            )
    if expected_size_bytes is not None:
        exp_size = _validate_strict_int(
            expected_size_bytes, "expected_size_bytes", min_val=1
        )
        if actual_size != exp_size:
            raise ValueError(
                f"Bundle size mismatch: lock={exp_size} vs disk={actual_size}"
            )


def _deserialize_and_validate_bundle(
    raw_bytes: bytes,
    bundle_path: Path,
    expected_dataset_version: str | None = None,
) -> dict[str, Any]:
    """Deserialize joblib bundle from an in-memory buffer and validate its schema."""
    try:
        loaded = joblib.load(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to deserialize model bundle at {bundle_path}") from exc
    _validate_bundle_dict(loaded, expected_dataset_version=expected_dataset_version)
    return loaded


def _load_model_bundle_with_digest_and_size(
    path: Path,
    expected_dataset_version: str | None = None,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
) -> tuple[dict[str, Any], str, int]:
    """Read joblib bundle once, verify optional digest/size first, then deserialize."""
    bundle_path = _validate_path_arg(path, "path")
    exp_sha = (
        _validate_hex64(expected_sha256, "expected_sha256")
        if expected_sha256 is not None
        else None
    )
    exp_size = (
        _validate_strict_int(expected_size_bytes, "expected_size_bytes", min_val=1)
        if expected_size_bytes is not None
        else None
    )
    raw_bytes, file_sha, size_bytes = _read_regular_file_bytes_with_sha256(
        bundle_path, "Model bundle"
    )
    _verify_bundle_buffer_integrity(
        file_sha,
        size_bytes,
        expected_sha256=exp_sha,
        expected_size_bytes=exp_size,
    )
    loaded = _deserialize_and_validate_bundle(
        raw_bytes, bundle_path, expected_dataset_version=expected_dataset_version
    )
    return loaded, file_sha, size_bytes


def save_model_bundle(
    bundle: dict[str, Any], path: Path, compress: int = 3
) -> dict[str, Any]:
    """Validate and atomically serialize a model bundle with joblib compression."""
    _validate_bundle_dict(bundle)
    target = _validate_path_arg(path, "path")
    if target.exists() and target.is_dir():
        raise ValueError(f"Target bundle path is a directory: {target}")
    comp = _validate_strict_int(compress, "compress", min_val=0)
    if comp > 9:
        raise ValueError(f"Parameter 'compress' must be in [0, 9], got {comp}")

    buf = io.BytesIO()
    joblib.dump(bundle, buf, compress=comp)
    raw_bytes = buf.getvalue()
    file_sha = _validate_hex64(hashlib.sha256(raw_bytes).hexdigest(), "bundle_sha256")
    _atomic_write_bytes(target, raw_bytes)
    return {
        "path": str(target),
        "size_bytes": len(raw_bytes),
        "sha256": file_sha,
    }


def load_model_bundle(path: Path, expected_dataset_version: str) -> dict[str, Any]:
    """Load and validate a serialized model bundle from disk in a single read."""
    exp_ver = _validate_nonempty_str(expected_dataset_version, "expected_dataset_version")
    bundle, _, _ = _load_model_bundle_with_digest_and_size(
        path, expected_dataset_version=exp_ver
    )
    return bundle


def verify_bundle_matches_metrics(
    bundle: dict[str, Any], metrics: dict[str, Any], tol: float = PROB_ATOL
) -> None:
    """Verify dataset_version, model_version, threshold, and optional IDs/SHA match."""
    if not isinstance(bundle, dict):
        raise ValueError(f"Parameter 'bundle' must be a dict, got {type(bundle).__name__}")
    if not isinstance(metrics, dict):
        raise ValueError(f"Parameter 'metrics' must be a dict, got {type(metrics).__name__}")
    tol_val = validate_real_scalar(tol, "tol", min_val=0.0, min_inclusive=True)

    for key in ("dataset_version", "model_version", "threshold"):
        if key not in bundle:
            raise ValueError(f"Bundle missing required key '{key}'")
        if key not in metrics:
            raise ValueError(f"Metrics missing required key '{key}'")

    b_ds = _validate_nonempty_str(bundle["dataset_version"], "bundle.dataset_version")
    m_ds = _validate_nonempty_str(metrics["dataset_version"], "metrics.dataset_version")
    if b_ds != m_ds:
        raise ValueError(f"dataset_version mismatch: bundle={b_ds!r} vs metrics={m_ds!r}")

    b_mv = _validate_nonempty_str(bundle["model_version"], "bundle.model_version")
    m_mv = _validate_nonempty_str(metrics["model_version"], "metrics.model_version")
    if b_mv != m_mv:
        raise ValueError(f"model_version mismatch: bundle={b_mv!r} vs metrics={m_mv!r}")

    b_thr = validate_real_scalar(
        bundle["threshold"],
        "bundle.threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    m_thr = validate_real_scalar(
        metrics["threshold"],
        "metrics.threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    if abs(b_thr - m_thr) > tol_val:
        raise ValueError(
            f"Threshold mismatch: bundle={b_thr!r} vs metrics={m_thr!r} (tol={tol_val!r})"
        )

    if "candidate_id" in bundle and "candidate_id" in metrics:
        b_cid = _validate_nonempty_str(bundle["candidate_id"], "bundle.candidate_id")
        m_cid = _validate_nonempty_str(metrics["candidate_id"], "metrics.candidate_id")
        if b_cid != m_cid:
            raise ValueError(f"candidate_id mismatch: bundle={b_cid!r} vs metrics={m_cid!r}")

    if "bundle_sha256" in bundle and "bundle_sha256" in metrics:
        b_sha = _validate_hex64(bundle["bundle_sha256"], "bundle.bundle_sha256")
        m_sha = _validate_hex64(metrics["bundle_sha256"], "metrics.bundle_sha256")
        if b_sha != m_sha:
            raise ValueError(f"bundle_sha256 mismatch: bundle={b_sha} vs metrics={m_sha}")


def predict_rain(
    bundle: dict[str, Any],
    df_features: pd.DataFrame,
    expected_dataset_version: str,
    reject_forbidden_cols: bool = True,
    allow_extra_cols: bool = False,
) -> pd.DataFrame:
    """Predict positive-class rain probability and binary label with single transform pass."""
    if not isinstance(reject_forbidden_cols, bool):
        raise ValueError("Parameter 'reject_forbidden_cols' must be a strict bool")
    if not isinstance(allow_extra_cols, bool):
        raise ValueError("Parameter 'allow_extra_cols' must be a strict bool")

    exp_ver = _validate_nonempty_str(expected_dataset_version, "expected_dataset_version")
    feat_names, threshold, pos_idx = _validate_bundle_dict(
        bundle, expected_dataset_version=exp_ver
    )

    if not isinstance(df_features, pd.DataFrame) or len(df_features) == 0:
        raise ValueError("Input 'df_features' must be a non-empty pandas.DataFrame")
    if len(df_features.columns) != len(set(df_features.columns)):
        raise ValueError("Input 'df_features' contains duplicate column names")

    col_set = set(df_features.columns)
    if reject_forbidden_cols:
        forbidden = sorted(col_set & FORBIDDEN_FEATURE_COLUMNS)
        if forbidden:
            raise ValueError(
                f"Input 'df_features' contains forbidden label column(s): {forbidden}"
            )

    if "dataset_version" not in col_set:
        raise ValueError("Input 'df_features' missing required column 'dataset_version'")
    in_ver = _validate_single_dataset_version(df_features["dataset_version"])
    if in_ver != exp_ver:
        raise ValueError(
            f"Input dataset_version mismatch: expected {exp_ver!r}, got {in_ver!r}"
        )

    missing_feats = [c for c in feat_names if c not in col_set]
    if missing_feats:
        raise ValueError(
            f"Input 'df_features' missing required feature column(s): {missing_feats}"
        )

    if not allow_extra_cols:
        allowed = set(feat_names) | ALLOWED_PASSTHROUGH_COLS
        if not reject_forbidden_cols:
            allowed |= FORBIDDEN_FEATURE_COLUMNS
        extra = sorted(col_set - allowed)
        if extra:
            raise ValueError(f"Input 'df_features' contains unexpected column(s): {extra}")

    x_feat = _extract_finite_feature_frame(df_features, feat_names)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    x_trans = preprocessor.transform(x_feat)
    expected_shape = (len(df_features), len(model.classes_))
    raw_proba = _coerce_predict_proba_matrix(model.predict_proba(x_trans), expected_shape)

    prob_rain = np.ascontiguousarray(raw_proba[:, pos_idx], dtype=np.float64)
    pred_rain = (prob_rain >= threshold).astype(np.int8)

    out_data: dict[str, Any] = {}
    for key_col in ("city_id", "obs_date", "target_date"):
        if key_col in col_set:
            out_data[key_col] = df_features[key_col].copy()
    out_df = pd.DataFrame(out_data, index=df_features.index.copy())
    out_df["prob_rain"] = pd.Series(prob_rain, index=df_features.index, dtype="float64")
    out_df["pred_rain"] = pd.Series(pred_rain, index=df_features.index, dtype="int8")
    out_df["threshold"] = float(threshold)
    out_df["dataset_version"] = exp_ver
    out_df["model_version"] = str(bundle["model_version"])
    return out_df


def resolve_canonical_receipt_path(receipt_dir: Path, lock_sha256: str) -> Path:
    """Return canonical holdout evaluation receipt path for a given 64-hex lock digest."""
    base = _validate_path_arg(receipt_dir, "receipt_dir").resolve()
    sha = _validate_hex64(lock_sha256, "lock_sha256")
    return base / f"test_eval_receipt__{sha[:32]}.json"


def _resolve_effective_receipt_dir(
    receipt_dir: Path | None, allow_custom_receipt_dir: bool
) -> Path:
    """Resolve receipt registry anchored to module DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR."""
    if not isinstance(allow_custom_receipt_dir, bool):
        raise ValueError("Parameter 'allow_custom_receipt_dir' must be a strict bool")
    default_dir = Path(DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR).resolve()
    if receipt_dir is None:
        return default_dir
    cand_dir = _validate_path_arg(receipt_dir, "receipt_dir").resolve()
    if cand_dir != default_dir and not allow_custom_receipt_dir:
        raise ValueError(
            "Custom receipt_dir override is forbidden on official holdout evaluation path"
        )
    return cand_dir


def _validate_eval_window(
    history_start_date: date, test_start_date: date, test_end_date: date
) -> dict[str, date]:
    """Validate exact datetime.date holdout window bounds (rejecting datetime)."""
    for label, val in (
        ("history_start_date", history_start_date),
        ("test_start_date", test_start_date),
        ("test_end_date", test_end_date),
    ):
        if type(val) is not date:
            raise ValueError(
                f"Parameter '{label}' must be an exact datetime.date (not datetime), "
                f"got {type(val).__name__}: {val!r}"
            )
    if history_start_date > test_start_date - timedelta(days=HISTORY_WINDOW_DAYS):
        raise ValueError(
            f"history_start_date ({history_start_date.isoformat()}) must be <= "
            f"test_start_date - {HISTORY_WINDOW_DAYS}d "
            f"({(test_start_date - timedelta(days=HISTORY_WINDOW_DAYS)).isoformat()})"
        )
    if test_start_date >= test_end_date:
        raise ValueError(
            f"test_start_date ({test_start_date.isoformat()}) must be strictly before "
            f"test_end_date ({test_end_date.isoformat()})"
        )
    return {
        "history_start_date": history_start_date,
        "test_start_date": test_start_date,
        "test_end_date": test_end_date,
    }


def _resolve_safe_relative_artifact(base_dir: Path, raw_rel: Any) -> tuple[str, Path]:
    """Validate a canonical POSIX relative path strictly inside base_dir (no traversal)."""
    if not isinstance(raw_rel, str) or not raw_rel or not raw_rel.strip():
        raise ValueError(f"Invalid relative artifact path: {raw_rel!r}")
    if "\x00" in raw_rel or "\\" in raw_rel:
        raise ValueError(f"Artifact path must use clean POSIX separators: {raw_rel!r}")
    posix = PurePosixPath(raw_rel)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Unsafe relative artifact path: {raw_rel!r}")
    if Path(raw_rel).is_absolute() or Path(raw_rel).drive:
        raise ValueError(f"Artifact path cannot be absolute or contain drive letter: {raw_rel!r}")
    norm_rel = posix.as_posix()
    if norm_rel != raw_rel:
        raise ValueError(f"Artifact path must be canonical POSIX form: {raw_rel!r}")
    base_resolved = base_dir.resolve()
    full_path = (base_resolved / Path(*posix.parts)).resolve()
    if full_path == base_resolved or not full_path.is_relative_to(base_resolved):
        raise ValueError(f"Artifact path escapes output directory: {raw_rel!r}")
    return norm_rel, full_path


def _prepare_unique_artifact_targets(
    base_dir: Path, raw_rels: Iterable[Any], *, label: str
) -> list[tuple[str, Path]]:
    """Validate relative artifact paths and reject literal or filesystem-normalized aliases."""
    prepared: list[tuple[str, Path]] = []
    seen_rel: set[str] = set()
    seen_targets: dict[str, str] = {}
    for raw_rel in raw_rels:
        norm_rel, art_full = _resolve_safe_relative_artifact(base_dir, raw_rel)
        if norm_rel in seen_rel:
            raise ValueError(f"Duplicate artifact path in {label}: {norm_rel!r}")
        target_key = os.path.normcase(os.path.abspath(str(art_full)))
        if target_key in seen_targets:
            raise ValueError(
                f"Duplicate normalized artifact target in {label}: "
                f"{norm_rel!r} aliases {seen_targets[target_key]!r}"
            )
        seen_rel.add(norm_rel)
        seen_targets[target_key] = norm_rel
        prepared.append((norm_rel, art_full))
    return prepared


def _validate_lock_payload(
    lock: dict[str, Any], *, require_approved: bool = True
) -> None:
    """Validate locked_selection.json schema and optionally require approved_by_user=True."""
    if not isinstance(lock, dict):
        raise ValueError("Lock payload must be a dict")
    missing = [k for k in _REQUIRED_LOCK_KEYS if k not in lock]
    if missing:
        raise ValueError(f"Lock file missing required key(s): {missing}")

    sv = lock["schema_version"]
    if not isinstance(sv, str) or sv not in _SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported lock schema_version {sv!r}; "
            f"expected one of {sorted(_SUPPORTED_SCHEMA_VERSIONS)}"
        )
    _validate_nonempty_str(lock["lock_id"], "lock.lock_id")
    sup = lock["supersedes_lock_id"]
    if sup is not None:
        _validate_nonempty_str(sup, "lock.supersedes_lock_id")
    _validate_nonempty_str(lock["dataset_version"], "lock.dataset_version")
    _validate_nonempty_str(lock["model_version"], "lock.model_version")
    _validate_nonempty_str(lock["candidate_id"], "lock.candidate_id")

    fs = lock["feature_set_name"]
    if not isinstance(fs, str) or fs not in OFFICIAL_FEATURE_SETS:
        raise ValueError(
            f"Unsupported lock feature_set_name {fs!r}; "
            f"expected one of {sorted(OFFICIAL_FEATURE_SETS)}"
        )
    _validate_hex64(lock["feature_names_sha256"], "lock.feature_names_sha256")

    fam = lock["model_family"]
    if not isinstance(fam, str) or fam not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported lock model_family {fam!r}; expected one of {MODEL_FAMILIES}"
        )
    if not isinstance(lock["hyperparams"], dict):
        raise ValueError("lock.hyperparams must be a dict")
    validate_real_scalar(
        lock["threshold"],
        "lock.threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    _validate_strict_int(lock["train_row_count"], "lock.train_row_count", min_val=1)
    _validate_hex64(lock["train_key_sha256"], "lock.train_key_sha256")
    _validate_strict_int(lock["val_row_count"], "lock.val_row_count", min_val=1)
    _validate_hex64(lock["val_key_sha256"], "lock.val_key_sha256")
    if not isinstance(lock["val_metrics"], dict):
        raise ValueError("lock.val_metrics must be a dict")
    _validate_nonempty_str(lock["bundle_path_rel"], "lock.bundle_path_rel")
    _validate_hex64(lock["bundle_sha256"], "lock.bundle_sha256")
    _validate_strict_int(lock["bundle_size_bytes"], "lock.bundle_size_bytes", min_val=1)
    _validate_nonempty_str(lock["baselines_path_rel"], "lock.baselines_path_rel")
    _validate_hex64(lock["baselines_sha256"], "lock.baselines_sha256")
    _validate_strict_int(lock["baselines_size_bytes"], "lock.baselines_size_bytes", min_val=1)
    _validate_strict_int(lock["random_seed"], "lock.random_seed")
    _validate_nonempty_str(lock["locked_at_utc"], "lock.locked_at_utc")

    approved = lock["approved_by_user"]
    if require_approved:
        if approved is not True:
            raise RuntimeError(
                "Holdout evaluation blocked: 'approved_by_user' must be strict boolean True"
            )
    elif not isinstance(approved, bool):
        raise ValueError(
            "Field 'approved_by_user' must be a strict bool (True or False)"
        )


def save_locked_selection(lock_payload: dict[str, Any], path: Path) -> dict[str, Any]:
    """Validate and atomically write an immutable locked_selection.json file."""
    _validate_lock_payload(lock_payload, require_approved=False)
    target = _validate_path_arg(path, "path")
    if target.exists() and target.is_dir():
        raise ValueError(f"Target lock path is a directory: {target}")
    raw_bytes = _serialize_strict_json(lock_payload)
    file_sha = _validate_hex64(hashlib.sha256(raw_bytes).hexdigest(), "lock_sha256")
    _atomic_write_bytes(target, raw_bytes)
    return {
        "path": str(target),
        "size_bytes": len(raw_bytes),
        "sha256": file_sha,
    }


def _scan_registry_for_lock_id_reuse_impl(
    registry_dir: Path, canonical_path: Path, lock_id: str, lock_sha256: str
) -> None:
    """Internal read-only scan for another receipt reusing lock_id with another digest."""
    if not registry_dir.exists():
        return
    if not registry_dir.is_dir():
        raise ValueError(f"Receipt registry path is not a directory: {registry_dir}")
    canonical_norm = os.path.normcase(os.path.abspath(str(canonical_path.resolve())))
    for other_path in sorted(registry_dir.glob("test_eval_receipt__*.json")):
        if os.path.normcase(os.path.abspath(str(other_path.resolve()))) == canonical_norm:
            continue
        try:
            raw_bytes, _, _ = _read_regular_file_bytes_with_sha256(
                other_path, "Existing receipt"
            )
        except FileNotFoundError:
            continue
        if len(raw_bytes) == 0:
            # Skip transient 0-byte receipt created concurrently for a distinct lock_id
            continue
        other_data = _parse_json_object_bytes(raw_bytes, f"Existing receipt ({other_path.name})")
        if (
            other_data.get("lock_id") == lock_id
            and other_data.get("lock_sha256") != lock_sha256
        ):
            raise ValueError(
                f"lock_id {lock_id!r} was already used with a different lock_sha256 "
                f"in registry {registry_dir}"
            )


def _scan_registry_for_lock_id_reuse(
    registry_dir: Path, canonical_path: Path, lock_id: str, lock_sha256: str
) -> None:
    """Read-only scan for another receipt reusing lock_id with a different lock_sha256."""
    _scan_registry_for_lock_id_reuse_impl(registry_dir, canonical_path, lock_id, lock_sha256)


@contextmanager
def _acquire_lock_id_guard(
    registry_dir: Path,
    lock_id: str,
    *,
    timeout_seconds: float = _LOCK_ID_GUARD_TIMEOUT_SECONDS,
) -> Iterator[None]:
    """Acquire and release a transient exclusive per-lock_id guard file inside registry_dir."""
    guard_digest = hashlib.sha256(lock_id.encode("utf-8")).hexdigest()[:32]
    guard_path = registry_dir / f".lock_id_guard__{guard_digest}.lock"
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY
    deadline = time.monotonic() + timeout_seconds
    perm_deadline: float | None = None
    acquired = False
    while True:
        try:
            guard_fd = os.open(str(guard_path), open_flags, 0o600)
            os.close(guard_fd)
            acquired = True
            break
        except FileExistsError:
            perm_deadline = None
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for concurrent holdout authorization guard "
                    f"for lock_id={lock_id!r}"
                ) from None
            time.sleep(_LOCK_ID_GUARD_POLL_SECONDS)
        except PermissionError as exc:
            # Windows NTFS can transiently report STATUS_DELETE_PENDING (WinError 5)
            # immediately after a sibling unlinks the guard file.
            now = time.monotonic()
            if perm_deadline is None:
                perm_deadline = min(deadline, now + _LOCK_ID_GUARD_PERM_TIMEOUT_SECONDS)
            if now >= perm_deadline:
                raise RuntimeError(
                    f"Unable to acquire holdout authorization guard for lock_id={lock_id!r}"
                ) from exc
            time.sleep(_LOCK_ID_GUARD_POLL_SECONDS)
    try:
        yield
    finally:
        if acquired:
            try:
                guard_path.unlink(missing_ok=True)
            except OSError:
                pass


def _normalize_resolved_path(path: Path) -> Path:
    """Resolve symlinks/8.3 short aliases and apply OS-aware case normalization."""
    resolved = Path(path).resolve()
    return Path(os.path.normcase(os.path.abspath(str(resolved))))


def _is_same_or_descendant(candidate: Path, base: Path) -> bool:
    """Return True if candidate equals base or lies strictly beneath base."""
    cand_n = _normalize_resolved_path(candidate)
    base_n = _normalize_resolved_path(base)
    if cand_n == base_n or cand_n.is_relative_to(base_n):
        return True
    base_resolved = Path(base).resolve()
    if base_resolved.exists():
        cand_resolved = Path(candidate).resolve()
        for anc in (cand_resolved, *cand_resolved.parents):
            if anc.exists():
                try:
                    if os.path.samefile(anc, base_resolved):
                        return True
                except OSError:
                    pass
    return False


def _paths_overlap(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths are equal or either is a descendant of the other."""
    return _is_same_or_descendant(path_a, path_b) or _is_same_or_descendant(path_b, path_a)


def _is_same_file_path(path_a: Path, path_b: Path) -> bool:
    """Return True if two file paths resolve to the same target or physical file."""
    if _normalize_resolved_path(path_a) == _normalize_resolved_path(path_b):
        return True
    if path_a.exists() and path_b.exists():
        try:
            return os.path.samefile(path_a, path_b)
        except OSError:
            return False
    return False


def _mkdir_tracking_created(target_dir: Path) -> list[Path]:
    """Create target_dir (and missing parents), returning only newly created directories."""
    resolved = Path(target_dir).resolve()
    missing: list[Path] = []
    cur = resolved
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    created: list[Path] = []
    for dir_path in reversed(missing):
        try:
            dir_path.mkdir()
            created.append(dir_path)
        except FileExistsError:
            if not dir_path.is_dir():
                raise ValueError(
                    f"Expected directory path but found non-directory: {dir_path}"
                ) from None
    return created


def _cleanup_empty_created_dirs(created_dirs: list[Path]) -> None:
    """Best-effort removal of empty directories created by the current call."""
    for dir_path in reversed(created_dirs):
        try:
            dir_path.rmdir()
        except OSError:
            pass


def _read_lock_snapshot_once(lock_path: Path) -> tuple[bytes, str, int, str | None]:
    """Single-read lock_path into immutable (raw_bytes, sha256, size_bytes, lock_id_or_none)."""
    lp = _validate_path_arg(lock_path, "lock_path")
    raw_bytes, lock_sha, lock_size = _read_regular_file_bytes_with_sha256(lp, "Lock file")
    lid: str | None = None
    try:
        parsed = _parse_json_object_bytes(raw_bytes, "Lock file")
        raw_id = parsed.get("lock_id")
        if isinstance(raw_id, str) and raw_id.strip():
            lid = raw_id.strip()
    except ValueError:
        lid = None
    return raw_bytes, lock_sha, lock_size, lid


@contextmanager
def _handoff_lock_snapshot(
    lock_path: Path,
    lock_snapshot: tuple[bytes, str, int],
    *,
    pinned_lock_norm: Path | None = None,
) -> Iterator[None]:
    """One-shot thread-local handoff so authorize_holdout_test_evaluation reuses the exact bytes."""
    prev = getattr(_PRELOADED_LOCK_STATE, "token", None)
    lp_norm = (
        pinned_lock_norm
        if pinned_lock_norm is not None
        else _normalize_resolved_path(_validate_path_arg(lock_path, "lock_path").resolve())
    )
    _PRELOADED_LOCK_STATE.token = (lp_norm, lock_snapshot)
    try:
        yield
    finally:
        _PRELOADED_LOCK_STATE.token = prev


def _consume_matching_lock_snapshot(lock_path: Path) -> tuple[bytes, str, int] | None:
    """Consume pending one-shot lock snapshot, failing closed on path identity change."""
    tok = getattr(_PRELOADED_LOCK_STATE, "token", None)
    if tok is None:
        return None
    if tok is _LOCK_SNAPSHOT_CONSUMED:
        raise ValueError(
            "Lock snapshot handoff was already consumed in this evaluation invocation"
        )
    _PRELOADED_LOCK_STATE.token = _LOCK_SNAPSHOT_CONSUMED
    lp_norm, snapshot = tok
    try:
        cur_norm = _normalize_resolved_path(lock_path.resolve())
    except OSError as exc:
        raise ValueError(
            f"Unable to resolve lock_path during snapshot handoff: {lock_path}"
        ) from exc
    if lp_norm != cur_norm:
        raise ValueError(
            f"Lock path identity changed during snapshot handoff: "
            f"expected {lp_norm}, got {cur_norm}"
        )
    return snapshot


def _parse_active_stage_lease(lease_path: Path) -> dict[str, Any] | None:
    """Read and validate an active stage lease JSON file, failing closed on corruption."""
    raw_bytes: bytes | None = None
    for attempt in range(8):
        try:
            raw_bytes, _, _ = _read_regular_file_bytes_with_sha256(
                lease_path, f"Active stage lease ({lease_path.name})"
            )
            break
        except FileNotFoundError:
            return None
        except PermissionError as exc:
            # Windows NTFS can transiently report STATUS_DELETE_PENDING right after unlink.
            if attempt == 7:
                raise ValueError(
                    f"Unable to read active stage lease {lease_path.name!r} "
                    f"in {lease_path.parent}"
                ) from exc
            time.sleep(_STAGE_LEASE_POLL_SECONDS)
    if raw_bytes is None:
        return None
    if len(raw_bytes) == 0:
        raise ValueError(
            f"Encountered empty/corrupt stage lease file {lease_path.name!r} "
            f"in {lease_path.parent}; refusing concurrent write"
        )
    data = _parse_json_object_bytes(raw_bytes, f"Active stage lease ({lease_path.name})")
    if data.get("schema_version") != _STAGE_LEASE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version in stage lease {lease_path.name!r}; "
            f"refusing concurrent write"
        )
    stage_val = data.get("stage")
    out_val = data.get("output_dir")
    feat_val = data.get("dev_features_path")
    extra_val = data.get("extra_dirs", [])
    lid_val = data.get("lock_id")
    lsha_val = data.get("lock_sha256")
    if not isinstance(stage_val, str) or not stage_val.strip():
        raise ValueError(f"Malformed stage field in stage lease {lease_path.name!r}")
    if not isinstance(out_val, str) or not out_val.strip():
        raise ValueError(f"Malformed output_dir field in stage lease {lease_path.name!r}")
    if feat_val is not None and (not isinstance(feat_val, str) or not feat_val.strip()):
        raise ValueError(
            f"Malformed dev_features_path field in stage lease {lease_path.name!r}"
        )
    if not isinstance(extra_val, list) or any(
        not isinstance(item, str) or not item.strip() for item in extra_val
    ):
        raise ValueError(f"Malformed extra_dirs field in stage lease {lease_path.name!r}")
    if lid_val is not None and (not isinstance(lid_val, str) or not lid_val.strip()):
        raise ValueError(f"Malformed lock_id field in stage lease {lease_path.name!r}")
    if lsha_val is not None and (not isinstance(lsha_val, str) or not lsha_val.strip()):
        raise ValueError(f"Malformed lock_sha256 field in stage lease {lease_path.name!r}")
    return {
        "lease_id": data.get("lease_id"),
        "stage": stage_val,
        "output_dir": Path(out_val).resolve(),
        "dev_features_path": Path(feat_val).resolve() if feat_val is not None else None,
        "extra_dirs": [Path(item).resolve() for item in extra_val],
        "lock_id": lid_val,
        "lock_sha256": lsha_val,
        "pid": data.get("pid"),
    }


def _check_stage_lease_conflict(
    *,
    stage: str,
    output_dir: Path,
    dev_features_path: Path | None,
    extra_dirs: tuple[Path, ...],
    lock_id: str | None,
    lock_sha256: str | None,
    active: dict[str, Any],
) -> None:
    """Raise RuntimeError (same holdout lock_sha256) or ValueError on overlapping lease."""
    other_stage: str = active["stage"]
    other_out: Path = active["output_dir"]
    other_feat: Path | None = active["dev_features_path"]
    other_extras: list[Path] = active["extra_dirs"]
    other_lid: str | None = active["lock_id"]
    other_lsha: str | None = active["lock_sha256"]

    if _paths_overlap(output_dir, other_out):
        if (
            stage == "evaluate-test"
            and other_stage == "evaluate-test"
            and lock_sha256 is not None
            and other_lsha is not None
        ):
            if lock_sha256 == other_lsha:
                raise RuntimeError(
                    f"Holdout evaluation is already in progress for lock_sha256="
                    f"{lock_sha256[:16]}... on overlapping output directory ({other_out})"
                )
            if lock_id is not None and other_lid is not None and lock_id == other_lid:
                raise ValueError(
                    f"lock_id {lock_id!r} is already active with a different lock_sha256 "
                    f"on overlapping output directory ({other_out})"
                )
        raise ValueError(
            f"Refusing to run stage {stage!r}: output directory ({output_dir}) "
            f"overlaps active stage {other_stage!r} write lease ({other_out}); "
            f"supply a separate output directory"
        )
    if dev_features_path is not None:
        if _is_same_or_descendant(dev_features_path, other_out):
            raise ValueError(
                f"Refusing to run stage {stage!r}: --dev-features-path "
                f"({dev_features_path}) overlaps active stage {other_stage!r} "
                f"write lease ({other_out})"
            )
        if other_feat is not None and _is_same_file_path(dev_features_path, other_feat):
            raise ValueError(
                f"Refusing to run stage {stage!r}: --dev-features-path "
                f"({dev_features_path}) collides with active stage {other_stage!r} "
                f"features file lease ({other_feat})"
            )
        for o_ext in other_extras:
            if _is_same_or_descendant(dev_features_path, o_ext):
                raise ValueError(
                    f"Refusing to run stage {stage!r}: --dev-features-path "
                    f"({dev_features_path}) overlaps active stage {other_stage!r} "
                    f"diagnostic output lease ({o_ext})"
                )
    if other_feat is not None:
        if _is_same_or_descendant(other_feat, output_dir):
            raise ValueError(
                f"Refusing to run stage {stage!r}: output directory ({output_dir}) "
                f"overlaps active stage {other_stage!r} features file lease ({other_feat})"
            )
        for c_ext in extra_dirs:
            if _is_same_or_descendant(other_feat, c_ext):
                raise ValueError(
                    f"Refusing to run stage {stage!r}: diagnostic directory ({c_ext}) "
                    f"overlaps active stage {other_stage!r} features file lease ({other_feat})"
                )
    for c_ext in extra_dirs:
        if _paths_overlap(c_ext, other_out):
            raise ValueError(
                f"Refusing to run stage {stage!r}: diagnostic directory ({c_ext}) "
                f"overlaps active stage {other_stage!r} write lease ({other_out})"
            )
        for o_ext in other_extras:
            if _paths_overlap(c_ext, o_ext):
                raise ValueError(
                    f"Refusing to run stage {stage!r}: diagnostic directory ({c_ext}) "
                    f"overlaps active stage {other_stage!r} diagnostic output lease ({o_ext})"
                )
    for o_ext in other_extras:
        if _paths_overlap(output_dir, o_ext):
            raise ValueError(
                f"Refusing to run stage {stage!r}: output directory ({output_dir}) "
                f"overlaps active stage {other_stage!r} diagnostic output lease ({o_ext})"
            )


@contextmanager
def _acquire_stage_lease_mutex(
    lease_dir: Path,
    *,
    timeout_seconds: float | None = None,
) -> Iterator[None]:
    """Acquire a short-lived exclusive mutex file inside the shared lease directory."""
    limit = (
        _STAGE_LEASE_MUTEX_TIMEOUT_SECONDS
        if timeout_seconds is None
        else float(timeout_seconds)
    )
    mutex_path = lease_dir / _STAGE_LEASE_MUTEX_FILENAME
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY
    deadline = time.monotonic() + limit
    perm_deadline: float | None = None
    acquired = False
    while True:
        try:
            fd = os.open(str(mutex_path), open_flags, 0o600)
            os.close(fd)
            acquired = True
            break
        except FileNotFoundError:
            # Handle concurrent empty lease_dir removal by a finishing sibling.
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Unable to create stage lease mutex directory: {lease_dir}"
                ) from None
            lease_dir.mkdir(parents=True, exist_ok=True)
            time.sleep(_STAGE_LEASE_POLL_SECONDS)
        except FileExistsError:
            perm_deadline = None
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Timed out waiting for stage output lease mutex in {lease_dir}"
                ) from None
            time.sleep(_STAGE_LEASE_POLL_SECONDS)
        except PermissionError as exc:
            now = time.monotonic()
            if perm_deadline is None:
                perm_deadline = min(
                    deadline, now + _STAGE_LEASE_MUTEX_PERM_TIMEOUT_SECONDS
                )
            if now >= perm_deadline:
                raise RuntimeError(
                    f"Unable to acquire stage output lease mutex in {lease_dir}"
                ) from exc
            time.sleep(_STAGE_LEASE_POLL_SECONDS)
    try:
        yield
    finally:
        if acquired:
            try:
                mutex_path.unlink(missing_ok=True)
            except OSError:
                pass


@contextmanager
def _acquire_stage_output_lease(
    *,
    stage: str,
    output_dir: Path,
    dev_features_path: Path | None = None,
    extra_dirs: tuple[Path, ...] = (),
    lock_id: str | None = None,
    lock_sha256: str | None = None,
    on_locked_validate: Callable[[], None] | None = None,
    timeout_seconds: float | None = None,
) -> Iterator[Path]:
    """Hold a non-blocking exclusive write lease independent of receipt_dir.

    Anchored to DEFAULT_OUTPUT_LEASE_DIR so CLI stages and direct API calls
    coordinate even when callers supply distinct temporary receipt registries.
    """
    lease_dir = Path(DEFAULT_OUTPUT_LEASE_DIR).resolve()
    if lease_dir.exists() and not lease_dir.is_dir():
        raise ValueError(f"Output lease coordinator path is not a directory: {lease_dir}")

    out_resolved = Path(output_dir).resolve()
    feat_resolved = (
        Path(dev_features_path).resolve() if dev_features_path is not None else None
    )
    extra_resolved = tuple(Path(p).resolve() for p in extra_dirs)

    if _paths_overlap(out_resolved, lease_dir):
        raise ValueError(
            f"output_dir ({out_resolved}) overlaps output lease directory ({lease_dir})"
        )
    if feat_resolved is not None and _is_same_or_descendant(feat_resolved, lease_dir):
        raise ValueError(
            f"--dev-features-path ({feat_resolved}) overlaps output lease directory ({lease_dir})"
        )
    for ext_dir in extra_resolved:
        if _paths_overlap(ext_dir, lease_dir):
            raise ValueError(
                f"diagnostic directory ({ext_dir}) overlaps output lease directory ({lease_dir})"
            )

    created_lease_dirs = _mkdir_tracking_created(lease_dir)
    lease_id = uuid4().hex
    lease_path = lease_dir / f"{_STAGE_LEASE_PREFIX}{lease_id}{_STAGE_LEASE_SUFFIX}"
    lease_created = False
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY

    try:
        with _acquire_stage_lease_mutex(lease_dir, timeout_seconds=timeout_seconds):
            pattern = f"{_STAGE_LEASE_PREFIX}*{_STAGE_LEASE_SUFFIX}"
            for existing_path in sorted(lease_dir.glob(pattern)):
                active = _parse_active_stage_lease(existing_path)
                if active is None:
                    continue
                _check_stage_lease_conflict(
                    stage=stage,
                    output_dir=out_resolved,
                    dev_features_path=feat_resolved,
                    extra_dirs=extra_resolved,
                    lock_id=lock_id,
                    lock_sha256=lock_sha256,
                    active=active,
                )
            if on_locked_validate is not None:
                on_locked_validate()
            payload = {
                "schema_version": _STAGE_LEASE_SCHEMA_VERSION,
                "lease_id": lease_id,
                "stage": stage,
                "pid": os.getpid(),
                "created_at_utc": _utc_now_iso(),
                "output_dir": str(out_resolved),
                "dev_features_path": (
                    str(feat_resolved) if feat_resolved is not None else None
                ),
                "extra_dirs": [str(p) for p in extra_resolved],
                "lock_id": lock_id,
                "lock_sha256": lock_sha256,
            }
            raw_payload = json.dumps(
                payload, indent=2, sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
            fd = os.open(str(lease_path), open_flags, 0o600)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw_payload)
                    handle.flush()
                lease_created = True
            except BaseException:
                try:
                    lease_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
        yield lease_path
    finally:
        if lease_created:
            try:
                lease_path.unlink(missing_ok=True)
            except OSError:
                pass
        _cleanup_empty_created_dirs(created_lease_dirs)
        if _normalize_resolved_path(lease_dir) == _normalize_resolved_path(
            _CANONICAL_OUTPUT_LEASE_DIR
        ):
            try:
                lease_dir.rmdir()
            except OSError:
                pass


@contextmanager
def _handoff_output_lease(
    lease_path: Path,
    output_dir: Path,
    lock_path: Path,
    lock_snapshot: tuple[bytes, str, int] | None = None,
) -> Iterator[None]:
    """One-shot thread-local handoff so CLI evaluate delegates its lease & lock snapshot once."""
    prev = getattr(_LEASE_HANDOFF_STATE, "token", None)
    _LEASE_HANDOFF_STATE.token = (
        Path(lease_path).resolve(),
        _normalize_resolved_path(output_dir),
        _normalize_resolved_path(lock_path),
        lock_snapshot,
    )
    try:
        yield
    finally:
        _LEASE_HANDOFF_STATE.token = prev


def _consume_matching_lease_handoff(
    output_dir: Path, lock_path: Path
) -> tuple[bool, tuple[bytes, str, int] | None]:
    """Consume pending one-shot handoff token on API entry, failing closed on mismatch."""
    tok = getattr(_LEASE_HANDOFF_STATE, "token", None)
    if tok is None:
        return False, None
    if tok is _LEASE_HANDOFF_REJECTED:
        raise ValueError(
            "Output-dir lease handoff was already rejected in this invocation"
        )
    _LEASE_HANDOFF_STATE.token = _LEASE_HANDOFF_REJECTED
    lease_p, out_norm, lock_norm, lock_snapshot = tok
    try:
        lp_res = _validate_path_arg(lock_path, "lock_path").resolve()
        out_cur = _normalize_resolved_path(output_dir)
        lock_cur = _normalize_resolved_path(lp_res)
        lease_alive = isinstance(lease_p, Path) and lease_p.is_file()
    except OSError as exc:
        raise ValueError(
            "Unable to verify output-dir lease handoff identity"
        ) from exc
    if not (lease_alive and out_norm == out_cur and lock_norm == lock_cur):
        raise ValueError(
            "Output-dir lease handoff identity mismatch; refusing to reopen lock "
            "or acquire a separate lease"
        )
    # Clear token after verified one-shot consumption so nested same-thread API
    # calls inside loader_fn proceed through normal lease conflict checks.
    _LEASE_HANDOFF_STATE.token = None
    return True, lock_snapshot


def _validate_holdout_output_dir_unmixed(
    *,
    out_path: Path,
    effective_registry_dir: Path,
    lock_path: Path,
    bundle_path: Path,
    baselines_path: Path,
    lock_sha256: str | None,
) -> None:
    """Reject publishing holdout outputs into a directory owned by unrelated Dev/Holdout files."""
    if _paths_overlap(out_path, effective_registry_dir):
        raise ValueError(
            f"output_dir ({out_path}) overlaps receipt registry ({effective_registry_dir})"
        )
    if out_path.exists() and not out_path.is_dir():
        raise ValueError(f"output_dir points to an existing non-directory path: {out_path}")
    if not out_path.is_dir():
        return

    # If the canonical receipt for this exact lock already exists, defer to authorize()
    # so repeat runs continue returning RuntimeError.
    same_lock_receipt_exists = False
    if lock_sha256 is not None:
        canonical_rec = effective_registry_dir / f"test_eval_receipt__{lock_sha256[:32]}.json"
        same_lock_receipt_exists = canonical_rec.exists()

    own_inputs: list[Path] = []
    for raw_inp in (lock_path, bundle_path, baselines_path):
        try:
            own_inputs.append(_validate_path_arg(raw_inp, "input_path").resolve())
        except Exception:
            pass
    lock_inside_out = False
    try:
        lock_inside_out = _is_same_or_descendant(
            _validate_path_arg(lock_path, "lock_path").resolve(), out_path
        )
    except Exception:
        pass

    for entry in sorted(out_path.iterdir(), key=lambda p: p.name.lower()):
        low = entry.name.lower()
        if low in _IDENTITY_INPUT_FILENAMES:
            if not any(_is_same_file_path(entry, inp) for inp in own_inputs):
                raise ValueError(
                    f"Refusing to publish holdout outputs into {out_path}: "
                    f"directory contains unrelated artifact {entry.name!r}"
                )
        elif low in _FOREIGN_DEV_ONLY_FILENAMES and not lock_inside_out:
            raise ValueError(
                f"Refusing to publish holdout outputs into {out_path}: "
                f"directory contains unrelated dev artifact {entry.name!r}"
            )
        elif not same_lock_receipt_exists and (
            low in _HOLDOUT_OUTPUT_FILENAMES
            or (low.startswith("inference_") and low.endswith("_features.parquet"))
        ):
            raise ValueError(
                f"Refusing to publish holdout outputs into {out_path}: "
                f"directory already contains holdout artifact {entry.name!r}"
            )


def _update_receipt_for_lease(
    receipt_path: Path,
    run_id: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Atomically update an IN_PROGRESS receipt only if its lease run_id matches."""
    raw_bytes, _, _ = _read_regular_file_bytes_with_sha256(receipt_path, "Holdout receipt")
    current = _parse_json_object_bytes(raw_bytes, "Holdout receipt")
    if current.get("run_id") != run_id:
        raise RuntimeError("Holdout receipt lease run_id mismatch; refusing to update")
    if current.get("status") != "IN_PROGRESS":
        raise RuntimeError(
            f"Cannot update holdout receipt from terminal status {current.get('status')!r}"
        )
    updated = dict(current)
    updated.update(updates)
    _atomic_write_bytes(receipt_path, _serialize_strict_json(updated))
    return updated


def _verify_optional_metrics_provenance(
    metrics: dict[str, Any],
    *,
    expected_bundle_sha: str,
    expected_baselines_sha: str,
    expected_lock_id: str,
) -> None:
    """Verify optional cryptographic provenance fields in metrics.json when present."""
    if "bundle_sha256" in metrics:
        m_bsha = _validate_hex64(metrics["bundle_sha256"], "metrics.bundle_sha256")
        if m_bsha != expected_bundle_sha:
            raise ValueError(
                f"metrics.bundle_sha256 ({m_bsha}) != authorized ({expected_bundle_sha})"
            )
    if "baselines_sha256" in metrics:
        m_base = _validate_hex64(metrics["baselines_sha256"], "metrics.baselines_sha256")
        if m_base != expected_baselines_sha:
            raise ValueError(
                f"metrics.baselines_sha256 ({m_base}) != authorized ({expected_baselines_sha})"
            )
    if "lock_id" in metrics:
        m_lid = _validate_nonempty_str(metrics["lock_id"], "metrics.lock_id")
        if m_lid != expected_lock_id:
            raise ValueError(
                f"metrics.lock_id ({m_lid!r}) != authorized ({expected_lock_id!r})"
            )


def authorize_holdout_test_evaluation(
    lock_path: Path,
    bundle_path: Path,
    baselines_path: Path,
    expected_dataset_version: str,
    receipt_dir: Path | None = None,
    mode: Literal["evaluate", "recover_completed"] = "evaluate",
    output_dir: Path | None = None,
    allow_custom_receipt_dir: bool = False,
    history_start_date: date = OFFICIAL_HISTORY_START_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    test_end_date: date = OFFICIAL_TEST_END_DATE,
) -> dict[str, Any]:
    """Validate 3-way provenance & eval_window and atomically authorize one-shot holdout.

    - Every input file (lock, bundle, baselines, receipt, published artifacts) is read
      strictly once into raw bytes before hashing and parsing to eliminate TOCTOU.
    - No directory or file is created until all validations pass in mode='evaluate'.
    - mode='recover_completed' is strictly read-only across all success and error paths.
    """
    if not isinstance(mode, str) or mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
    effective_receipt_dir = _resolve_effective_receipt_dir(
        receipt_dir, allow_custom_receipt_dir
    )
    eval_window = _validate_eval_window(
        history_start_date, test_start_date, test_end_date
    )
    eval_window_iso = {k: v.isoformat() for k, v in eval_window.items()}
    exp_ver = _validate_nonempty_str(expected_dataset_version, "expected_dataset_version")
    lp = _validate_path_arg(lock_path, "lock_path")
    bp = _validate_path_arg(bundle_path, "bundle_path")
    bsp = _validate_path_arg(baselines_path, "baselines_path")
    resolved_output_dir: Path | None = (
        _validate_path_arg(output_dir, "output_dir").resolve()
        if output_dir is not None
        else None
    )

    # Single-read locked_selection.json (reuse preloaded snapshot when handed off by run_holdout_evaluation)
    preloaded_lock = _consume_matching_lock_snapshot(lp)
    if preloaded_lock is not None:
        lock_bytes, lock_sha256, _ = preloaded_lock
    else:
        lock_bytes, lock_sha256, _ = _read_regular_file_bytes_with_sha256(lp, "Lock file")
    lock = _parse_json_object_bytes(lock_bytes, "Lock file")
    _validate_lock_payload(lock, require_approved=True)

    # Single-read model bundle bytes and verify digest + size BEFORE any joblib.load call
    bundle_bytes, actual_bundle_sha, actual_bundle_size = (
        _read_regular_file_bytes_with_sha256(bp, "Model bundle")
    )
    _verify_bundle_buffer_integrity(
        actual_bundle_sha,
        actual_bundle_size,
        expected_sha256=lock["bundle_sha256"],
        expected_size_bytes=int(lock["bundle_size_bytes"]),
    )

    # Single-read baselines JSON and verify digest + size before deserializing joblib bundle
    baselines, actual_base_sha, actual_base_size = (
        _load_baselines_bundle_with_digest_and_size(bsp, expected_dataset_version=None)
    )
    if actual_base_sha != lock["baselines_sha256"]:
        raise ValueError(
            f"Baselines SHA-256 mismatch: lock={lock['baselines_sha256']} vs disk={actual_base_sha}"
        )
    if actual_base_size != int(lock["baselines_size_bytes"]):
        raise ValueError(
            f"Baselines size mismatch: lock={lock['baselines_size_bytes']} vs disk={actual_base_size}"
        )

    # Deserialize bundle from the already-authenticated in-memory byte snapshot
    bundle = _deserialize_and_validate_bundle(
        bundle_bytes, bp, expected_dataset_version=None
    )

    # 3-way provenance checks (lock <-> bundle <-> baselines)
    if (
        lock["dataset_version"] != exp_ver
        or bundle["dataset_version"] != exp_ver
        or baselines["dataset_version"] != exp_ver
    ):
        raise ValueError(
            "3-way dataset_version mismatch among lock, bundle, baselines, and expected version"
        )

    b_train_cnt = _validate_strict_int(
        bundle.get("train_row_count"), "bundle.train_row_count", min_val=1
    )
    l_train_cnt = int(lock["train_row_count"])
    bs_train_cnt = _validate_strict_int(
        baselines.get("train_row_count"), "baselines.train_row_count", min_val=1
    )
    if not (l_train_cnt == b_train_cnt == bs_train_cnt):
        raise ValueError(
            f"3-way train_row_count mismatch: lock={l_train_cnt}, "
            f"bundle={b_train_cnt}, baselines={bs_train_cnt}"
        )

    l_train_sha = lock["train_key_sha256"]
    b_train_sha = _validate_hex64(bundle.get("train_key_sha256"), "bundle.train_key_sha256")
    bs_train_sha = _validate_hex64(
        baselines.get("train_key_sha256"), "baselines.train_key_sha256"
    )
    if not (l_train_sha == b_train_sha == bs_train_sha):
        raise ValueError("3-way train_key_sha256 mismatch among lock, bundle, and baselines")

    if bundle["model_version"] != lock["model_version"]:
        raise ValueError(
            f"model_version mismatch: lock={lock['model_version']!r} vs "
            f"bundle={bundle['model_version']!r}"
        )
    b_cid = _validate_nonempty_str(bundle.get("candidate_id"), "bundle.candidate_id")
    if b_cid != lock["candidate_id"]:
        raise ValueError(
            f"candidate_id mismatch: lock={lock['candidate_id']!r} vs bundle={b_cid!r}"
        )
    b_fs = bundle.get("feature_set_name")
    if not isinstance(b_fs, str) or b_fs not in OFFICIAL_FEATURE_SETS:
        raise ValueError(f"Unsupported bundle feature_set_name {b_fs!r}")
    if b_fs != lock["feature_set_name"]:
        raise ValueError(
            f"feature_set_name mismatch: lock={lock['feature_set_name']!r} vs bundle={b_fs!r}"
        )
    actual_fn_sha = compute_feature_names_sha256(list(bundle["feature_names"]))
    if actual_fn_sha != lock["feature_names_sha256"]:
        raise ValueError(
            f"feature_names_sha256 mismatch: lock={lock['feature_names_sha256']} "
            f"vs bundle={actual_fn_sha}"
        )
    l_thr = float(lock["threshold"])
    b_thr = float(bundle["threshold"])
    if abs(l_thr - b_thr) > PROB_ATOL:
        raise ValueError(f"threshold mismatch: lock={l_thr!r} vs bundle={b_thr!r}")
    b_seed = _validate_strict_int(bundle.get("random_seed"), "bundle.random_seed")
    if b_seed != int(lock["random_seed"]):
        raise ValueError(
            f"random_seed mismatch: lock={lock['random_seed']!r} vs bundle={b_seed!r}"
        )

    canonical_path = resolve_canonical_receipt_path(effective_receipt_dir, lock_sha256)
    _scan_registry_for_lock_id_reuse(
        effective_receipt_dir, canonical_path, lock["lock_id"], lock_sha256
    )

    if mode == "recover_completed":
        rec_bytes, _, _ = _read_regular_file_bytes_with_sha256(
            canonical_path, "Holdout receipt"
        )
        receipt = _parse_json_object_bytes(rec_bytes, "Holdout receipt")
        if receipt.get("schema_version") not in _SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported receipt schema_version {receipt.get('schema_version')!r}"
            )
        rec_status = receipt.get("status")
        if not isinstance(rec_status, str) or rec_status not in _VALID_RECEIPT_STATUSES:
            raise ValueError(f"Invalid receipt status {rec_status!r}")
        if rec_status != "COMPLETED":
            raise RuntimeError(
                f"Cannot recover holdout receipt with status {rec_status!r} (expected 'COMPLETED')"
            )

        for field, expected_val in (
            ("lock_id", lock["lock_id"]),
            ("lock_sha256", lock_sha256),
            ("bundle_sha256", actual_bundle_sha),
            ("baselines_sha256", actual_base_sha),
            ("dataset_version", exp_ver),
        ):
            if receipt.get(field) != expected_val:
                raise ValueError(
                    f"Receipt field '{field}' mismatch: expected {expected_val!r}, "
                    f"got {receipt.get(field)!r}"
                )
        if receipt.get("eval_window") != eval_window_iso:
            raise ValueError(
                f"Receipt eval_window mismatch: expected {eval_window_iso!r}, "
                f"got {receipt.get('eval_window')!r}"
            )

        pub_raw = _validate_nonempty_str(
            receipt.get("published_output_dir"), "receipt.published_output_dir"
        )
        pub_path_obj = Path(pub_raw)
        if not pub_path_obj.is_absolute():
            raise ValueError(
                f"Receipt 'published_output_dir' must be an absolute path: {pub_raw!r}"
            )
        pub_dir = pub_path_obj.resolve()
        if resolved_output_dir is not None and resolved_output_dir != pub_dir:
            raise ValueError(
                f"Recovery output_dir ({resolved_output_dir}) != "
                f"published_output_dir ({pub_dir})"
            )
        if not pub_dir.is_dir():
            raise FileNotFoundError(f"Published output directory not found: {pub_dir}")

        raw_checksums = receipt.get("artifact_checksums")
        if not isinstance(raw_checksums, dict) or not raw_checksums:
            raise ValueError("Receipt 'artifact_checksums' must be a non-empty dict")
        metrics_rel = _validate_nonempty_str(
            receipt.get("metrics_path_rel"), "receipt.metrics_path_rel"
        )
        metrics_rel, _ = _resolve_safe_relative_artifact(pub_dir, metrics_rel)
        if metrics_rel not in raw_checksums:
            raise ValueError(
                f"Receipt 'metrics_path_rel' ({metrics_rel!r}) missing from artifact_checksums"
            )
        rec_metrics_sha = _validate_hex64(
            receipt.get("metrics_sha256"), "receipt.metrics_sha256"
        )

        prepared_targets = _prepare_unique_artifact_targets(
            pub_dir, raw_checksums.keys(), label="receipt"
        )
        expected_digests: list[tuple[str, Path, str]] = [
            (
                norm_rel,
                art_path,
                _validate_hex64(
                    raw_checksums[norm_rel], f"artifact_checksums[{norm_rel!r}]"
                ),
            )
            for norm_rel, art_path in prepared_targets
        ]

        verified_checksums: dict[str, str] = {}
        seen_file_ids: dict[tuple[int, int], str] = {}
        saved_metrics: dict[str, Any] | None = None
        for norm_rel, art_path, exp_hex in expected_digests:
            art_bytes, act_hex, _, _ = _read_regular_file_bytes_with_sha256_and_identity(
                art_path,
                f"Published artifact '{norm_rel}'",
                seen_file_ids=seen_file_ids,
                entry_rel=norm_rel,
            )
            if act_hex != exp_hex:
                raise ValueError(
                    f"Published artifact SHA-256 mismatch for {norm_rel!r}: "
                    f"expected {exp_hex}, got {act_hex}"
                )
            verified_checksums[norm_rel] = act_hex
            if norm_rel == metrics_rel:
                saved_metrics = _parse_json_object_bytes(art_bytes, "Published metrics.json")

        if verified_checksums[metrics_rel] != rec_metrics_sha:
            raise ValueError("Receipt metrics_sha256 disagrees with artifact_checksums entry")
        if saved_metrics is None:
            raise ValueError("Failed to read published metrics.json during recovery")

        verify_bundle_matches_metrics(bundle, saved_metrics)
        _verify_optional_metrics_provenance(
            saved_metrics,
            expected_bundle_sha=actual_bundle_sha,
            expected_baselines_sha=actual_base_sha,
            expected_lock_id=lock["lock_id"],
        )
        return {
            "status": "RECOVERED",
            "loader_permitted": False,
            "lock_id": lock["lock_id"],
            "lock_sha256": lock_sha256,
            "receipt_path": canonical_path,
            "published_output_dir": str(pub_dir),
            "eval_window": dict(eval_window),
            "metrics": saved_metrics,
            "artifact_checksums": verified_checksums,
            "bundle": bundle,
            "baselines": baselines,
            "lock": lock,
            "bundle_sha256": actual_bundle_sha,
            "baselines_sha256": actual_base_sha,
            "dataset_version": exp_ver,
        }

    # mode == "evaluate": fast-fail if output_dir is a regular file or receipt exists (before mkdir!)
    if resolved_output_dir is not None and resolved_output_dir.exists() and not resolved_output_dir.is_dir():
        raise ValueError(f"Parameter 'output_dir' points to a non-directory path: {resolved_output_dir}")
    if canonical_path.exists():
        raise RuntimeError(
            f"Holdout evaluation receipt already exists for lock_sha256={lock_sha256}: "
            f"{canonical_path}"
        )

    effective_receipt_dir.mkdir(parents=True, exist_ok=True)
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY
    run_id = str(uuid4())
    target_out_str = str(resolved_output_dir) if resolved_output_dir is not None else None
    initial_receipt: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "pid": int(os.getpid()),
        "lock_id": lock["lock_id"],
        "lock_sha256": lock_sha256,
        "bundle_sha256": actual_bundle_sha,
        "baselines_sha256": actual_base_sha,
        "dataset_version": exp_ver,
        "target_output_dir": target_out_str,
        "published_output_dir": None,
        "eval_window": eval_window_iso,
        "status": "IN_PROGRESS",
        "loader_invoked": False,
        "started_at_utc": _utc_now_iso(),
        "completed_at_utc": None,
        "failed_at_utc": None,
        "error_summary": None,
        "metrics_path_rel": None,
        "metrics_sha256": None,
        "artifact_checksums": {},
    }
    encoded = _serialize_strict_json(initial_receipt)

    # Serialize same-lock_id re-scan + exclusive receipt creation + fsync so at most
    # one concurrent caller can be authorized per lock_id, even across distinct lock bytes.
    with _acquire_lock_id_guard(effective_receipt_dir, lock["lock_id"]):
        if canonical_path.exists():
            raise RuntimeError(
                f"Holdout evaluation receipt already exists for lock_sha256={lock_sha256}: "
                f"{canonical_path}"
            )
        _scan_registry_for_lock_id_reuse_impl(
            effective_receipt_dir, canonical_path, lock["lock_id"], lock_sha256
        )
        try:
            fd = os.open(str(canonical_path), open_flags, 0o600)
        except FileExistsError as exc:
            raise RuntimeError(
                f"Holdout evaluation receipt already exists for lock_sha256={lock_sha256}: "
                f"{canonical_path}"
            ) from exc
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    return {
        "status": "AUTHORIZED",
        "loader_permitted": True,
        "run_id": run_id,
        "lock_id": lock["lock_id"],
        "lock_sha256": lock_sha256,
        "receipt_path": canonical_path,
        "target_output_dir": target_out_str,
        "eval_window": dict(eval_window),
        "lock": lock,
        "bundle": bundle,
        "baselines": baselines,
        "bundle_sha256": actual_bundle_sha,
        "baselines_sha256": actual_base_sha,
        "dataset_version": exp_ver,
    }


def run_holdout_evaluation(
    *,
    lock_path: Path,
    bundle_path: Path,
    baselines_path: Path,
    dataset_path: Path,
    output_dir: Path,
    expected_dataset_version: str,
    receipt_dir: Path | None = None,
    allow_custom_receipt_dir: bool = False,
    mode: Literal["evaluate", "recover_completed"] = "evaluate",
    history_start_date: date = OFFICIAL_HISTORY_START_DATE,
    test_start_date: date = OFFICIAL_TEST_START_DATE,
    test_end_date: date = OFFICIAL_TEST_END_DATE,
    loader_fn: Callable[..., pd.DataFrame] | None = None,
    evaluator_fn: Callable[[dict[str, Any], pd.DataFrame, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Coordinate single-shot authorized holdout evaluation or read-only recovery.

    Strict side-effect order:
    1. Validate mode, registry policy, eval_window, paths, and callables (0 I/O).
    2. Call authorize_holdout_test_evaluation (0 loader/evaluator calls on failure).
    3. On mode='recover_completed', return RECOVERED with loader_called=False (0 writes).
    4. On mode='evaluate', record loader_invoked=True, call loader_fn with exact keyword
       args, create output_dir, call evaluator_fn positionally, single-read & hash every
       artifact, verify metrics.json against pre-call frozen bundle metadata, and commit
       COMPLETED atomically (or FAILED with non-leaking error_summary and re-raise).
    """
    if not isinstance(mode, str) or mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
    effective_registry_dir = _resolve_effective_receipt_dir(
        receipt_dir, allow_custom_receipt_dir
    ).resolve()
    _validate_eval_window(history_start_date, test_start_date, test_end_date)
    ds_path = _validate_path_arg(dataset_path, "dataset_path")
    out_path = _validate_path_arg(output_dir, "output_dir").resolve()
    if loader_fn is not None and not callable(loader_fn):
        raise ValueError("Parameter 'loader_fn' must be callable or None")
    if evaluator_fn is not None and not callable(evaluator_fn):
        raise ValueError("Parameter 'evaluator_fn' must be callable or None")

    if mode == "recover_completed":
        # Keep recover_completed strictly read-only with zero output-lease writes
        return _run_holdout_evaluation_body(
            lock_path=lock_path,
            bundle_path=bundle_path,
            baselines_path=baselines_path,
            ds_path=ds_path,
            out_path=out_path,
            expected_dataset_version=expected_dataset_version,
            receipt_dir=receipt_dir,
            allow_custom_receipt_dir=allow_custom_receipt_dir,
            mode=mode,
            history_start_date=history_start_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
            loader_fn=loader_fn,
            evaluator_fn=evaluator_fn,
        )

    # Validate basic non-I/O arguments in the same order as authorize_holdout_test_evaluation,
    # then pin physical input paths once so reparse/junction retargets or cwd shifts cannot
    # split the leased lock snapshot from authorization.
    _validate_nonempty_str(expected_dataset_version, "expected_dataset_version")
    lp_arg = _validate_path_arg(lock_path, "lock_path")
    bp_arg = _validate_path_arg(bundle_path, "bundle_path")
    bsp_arg = _validate_path_arg(baselines_path, "baselines_path")
    try:
        resolved_lock_path = lp_arg.resolve()
        resolved_bundle_path = bp_arg.resolve()
        resolved_baselines_path = bsp_arg.resolve()
    except OSError as exc:
        raise ValueError(f"Unable to resolve holdout input path: {exc}") from exc
    pinned_lock_norm = Path(os.path.normcase(os.path.abspath(str(resolved_lock_path))))

    handoff_matched, handed_snapshot = _consume_matching_lease_handoff(
        out_path, resolved_lock_path
    )
    if handoff_matched and handed_snapshot is not None:
        lock_raw, snap_lsha, snap_lsize = handed_snapshot
        snap_lid: str | None = None
        try:
            _parsed_h = _parse_json_object_bytes(lock_raw, "Lock file")
            _raw_hid = _parsed_h.get("lock_id")
            if isinstance(_raw_hid, str) and _raw_hid.strip():
                snap_lid = _raw_hid.strip()
        except ValueError:
            snap_lid = None
    else:
        lock_raw, snap_lsha, snap_lsize, snap_lid = _read_lock_snapshot_once(
            resolved_lock_path
        )
    frozen_lock_snapshot = (lock_raw, snap_lsha, snap_lsize)

    def _validate_out_unmixed() -> None:
        _validate_holdout_output_dir_unmixed(
            out_path=out_path,
            effective_registry_dir=effective_registry_dir,
            lock_path=resolved_lock_path,
            bundle_path=resolved_bundle_path,
            baselines_path=resolved_baselines_path,
            lock_sha256=snap_lsha,
        )

    if handoff_matched:
        _validate_out_unmixed()
        return _run_holdout_evaluation_body(
            lock_path=resolved_lock_path,
            bundle_path=resolved_bundle_path,
            baselines_path=resolved_baselines_path,
            ds_path=ds_path,
            out_path=out_path,
            expected_dataset_version=expected_dataset_version,
            receipt_dir=receipt_dir,
            allow_custom_receipt_dir=allow_custom_receipt_dir,
            mode=mode,
            history_start_date=history_start_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
            loader_fn=loader_fn,
            evaluator_fn=evaluator_fn,
            preloaded_lock=frozen_lock_snapshot,
            pinned_lock_norm=pinned_lock_norm,
        )

    with _acquire_stage_output_lease(
        stage="evaluate-test",
        output_dir=out_path,
        lock_id=snap_lid,
        lock_sha256=snap_lsha,
        on_locked_validate=_validate_out_unmixed,
    ):
        return _run_holdout_evaluation_body(
            lock_path=resolved_lock_path,
            bundle_path=resolved_bundle_path,
            baselines_path=resolved_baselines_path,
            ds_path=ds_path,
            out_path=out_path,
            expected_dataset_version=expected_dataset_version,
            receipt_dir=receipt_dir,
            allow_custom_receipt_dir=allow_custom_receipt_dir,
            mode=mode,
            history_start_date=history_start_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
            loader_fn=loader_fn,
            evaluator_fn=evaluator_fn,
            preloaded_lock=frozen_lock_snapshot,
            pinned_lock_norm=pinned_lock_norm,
        )


def _run_holdout_evaluation_body(
    *,
    lock_path: Path,
    bundle_path: Path,
    baselines_path: Path,
    ds_path: Path,
    out_path: Path,
    expected_dataset_version: str,
    receipt_dir: Path | None,
    allow_custom_receipt_dir: bool,
    mode: Literal["evaluate", "recover_completed"],
    history_start_date: date,
    test_start_date: date,
    test_end_date: date,
    loader_fn: Callable[..., pd.DataFrame] | None,
    evaluator_fn: Callable[[dict[str, Any], pd.DataFrame, Path], dict[str, Any]] | None,
    preloaded_lock: tuple[bytes, str, int] | None = None,
    pinned_lock_norm: Path | None = None,
) -> dict[str, Any]:
    """Internal implementation executed while output-dir lease is held (evaluate mode)."""
    if preloaded_lock is not None:
        with _handoff_lock_snapshot(
            lock_path, preloaded_lock, pinned_lock_norm=pinned_lock_norm
        ):
            auth_ctx = authorize_holdout_test_evaluation(
                lock_path=lock_path,
                bundle_path=bundle_path,
                baselines_path=baselines_path,
                expected_dataset_version=expected_dataset_version,
                receipt_dir=receipt_dir,
                mode=mode,
                output_dir=out_path,
                allow_custom_receipt_dir=allow_custom_receipt_dir,
                history_start_date=history_start_date,
                test_start_date=test_start_date,
                test_end_date=test_end_date,
            )
        if str(auth_ctx.get("lock_sha256")) != preloaded_lock[1]:
            raise ValueError(
                f"Authorized lock_sha256 ({auth_ctx.get('lock_sha256')!r}) diverged "
                f"from leased lock snapshot ({preloaded_lock[1]!r})"
            )
    else:
        auth_ctx = authorize_holdout_test_evaluation(
            lock_path=lock_path,
            bundle_path=bundle_path,
            baselines_path=baselines_path,
            expected_dataset_version=expected_dataset_version,
            receipt_dir=receipt_dir,
            mode=mode,
            output_dir=out_path,
            allow_custom_receipt_dir=allow_custom_receipt_dir,
            history_start_date=history_start_date,
            test_start_date=test_start_date,
            test_end_date=test_end_date,
        )

    if mode == "recover_completed":
        return {
            "status": "RECOVERED",
            "lock_id": auth_ctx["lock_id"],
            "lock_sha256": auth_ctx["lock_sha256"],
            "receipt_path": auth_ctx["receipt_path"],
            "published_output_dir": auth_ctx["published_output_dir"],
            "eval_window": dict(auth_ctx["eval_window"]),
            "metrics": auth_ctx["metrics"],
            "artifact_checksums": dict(auth_ctx["artifact_checksums"]),
            "loader_called": False,
        }

    # Resolve defaults lazily so unit tests avoid unnecessary imports
    if loader_fn is None:
        from src.prediction.data_loader import load_daily_prediction_dataset

        eff_loader: Callable[..., pd.DataFrame] = load_daily_prediction_dataset
    else:
        eff_loader = loader_fn
    if evaluator_fn is None:
        from src.prediction.evaluate import evaluate_holdout_snapshot

        eff_evaluator: Callable[[dict[str, Any], pd.DataFrame, Path], dict[str, Any]] = (
            evaluate_holdout_snapshot
        )
    else:
        eff_evaluator = evaluator_fn

    # Freeze immutable copies of authorized provenance before invoking user/external hooks
    run_id: str = auth_ctx["run_id"]
    receipt_path: Path = auth_ctx["receipt_path"]
    authorized_out_str: str = _validate_nonempty_str(
        auth_ctx.get("target_output_dir"), "auth_ctx.target_output_dir"
    )
    authorized_out_dir = Path(authorized_out_str)
    if not authorized_out_dir.is_absolute():
        raise ValueError(
            f"Authorized target_output_dir must be absolute: {authorized_out_str!r}"
        )
    lock_id: str = str(auth_ctx["lock_id"])
    lock_sha256: str = str(auth_ctx["lock_sha256"])
    bundle_sha256: str = str(auth_ctx["bundle_sha256"])
    baselines_sha256: str = str(auth_ctx["baselines_sha256"])
    exp_ver: str = str(auth_ctx["dataset_version"])
    frozen_window: dict[str, date] = dict(auth_ctx["eval_window"])
    frozen_window_iso: dict[str, str] = {k: v.isoformat() for k, v in frozen_window.items()}
    frozen_bundle_meta: dict[str, Any] = {
        "dataset_version": str(auth_ctx["bundle"]["dataset_version"]),
        "model_version": str(auth_ctx["bundle"]["model_version"]),
        "threshold": float(auth_ctx["bundle"]["threshold"]),
        "candidate_id": str(auth_ctx["bundle"]["candidate_id"]),
        "bundle_sha256": bundle_sha256,
    }
    eval_ctx: dict[str, Any] = {
        **auth_ctx,
        "eval_window": copy.deepcopy(frozen_window),
        "lock": copy.deepcopy(auth_ctx["lock"]),
        "baselines": copy.deepcopy(auth_ctx["baselines"]),
    }

    loader_invoked = False
    try:
        _update_receipt_for_lease(receipt_path, run_id, {"loader_invoked": True})
        loader_invoked = True
        df_holdout = eff_loader(
            path=ds_path,
            expected_dataset_version=exp_ver,
            min_obs_date=frozen_window["history_start_date"],
            max_obs_date=frozen_window["test_end_date"],
            allow_holdout_2024=True,
        )
        if authorized_out_dir.is_symlink():
            raise ValueError(
                f"Authorized output_dir cannot be a symlink: {authorized_out_dir}"
            )
        authorized_out_dir.mkdir(parents=True, exist_ok=True)
        if (
            os.path.normcase(os.path.abspath(str(authorized_out_dir.resolve())))
            != os.path.normcase(os.path.abspath(authorized_out_str))
        ):
            raise ValueError(
                f"Authorized output_dir drifted after resolution: {authorized_out_dir}"
            )
        eval_out = eff_evaluator(eval_ctx, df_holdout, authorized_out_dir)
        if not isinstance(eval_out, dict):
            raise ValueError("evaluator_fn must return a dict")
        metrics_rel_raw = eval_out.get("metrics_path_rel")
        artifact_list_raw = eval_out.get("artifact_paths_rel")
        if isinstance(artifact_list_raw, (str, bytes)) or not isinstance(
            artifact_list_raw, Sequence
        ):
            raise ValueError("evaluator_fn['artifact_paths_rel'] must be a sequence of paths")
        if len(artifact_list_raw) == 0:
            raise ValueError("evaluator_fn['artifact_paths_rel'] cannot be empty")
        metrics_rel, _ = _resolve_safe_relative_artifact(authorized_out_dir, metrics_rel_raw)

        prepared_targets = _prepare_unique_artifact_targets(
            authorized_out_dir, artifact_list_raw, label="artifact_paths_rel"
        )
        if not any(norm_rel == metrics_rel for norm_rel, _ in prepared_targets):
            raise ValueError(
                f"metrics_path_rel ({metrics_rel!r}) must be included in artifact_paths_rel"
            )

        artifact_checksums: dict[str, str] = {}
        seen_file_ids: dict[tuple[int, int], str] = {}
        saved_metrics: dict[str, Any] | None = None
        for norm_rel, art_full in prepared_targets:
            art_bytes, art_sha, _, _ = _read_regular_file_bytes_with_sha256_and_identity(
                art_full,
                f"Evaluated artifact '{norm_rel}'",
                seen_file_ids=seen_file_ids,
                entry_rel=norm_rel,
            )
            artifact_checksums[norm_rel] = art_sha
            if norm_rel == metrics_rel:
                saved_metrics = _parse_json_object_bytes(art_bytes, "Evaluated metrics.json")

        if metrics_rel not in artifact_checksums or saved_metrics is None:
            raise ValueError(
                f"metrics_path_rel ({metrics_rel!r}) must be included in artifact_paths_rel"
            )
        verify_bundle_matches_metrics(frozen_bundle_meta, saved_metrics)
        _verify_optional_metrics_provenance(
            saved_metrics,
            expected_bundle_sha=bundle_sha256,
            expected_baselines_sha=baselines_sha256,
            expected_lock_id=lock_id,
        )

        published_dir_str = authorized_out_str
        _update_receipt_for_lease(
            receipt_path,
            run_id,
            {
                "status": "COMPLETED",
                "loader_invoked": True,
                "published_output_dir": published_dir_str,
                "eval_window": frozen_window_iso,
                "metrics_path_rel": metrics_rel,
                "metrics_sha256": artifact_checksums[metrics_rel],
                "artifact_checksums": artifact_checksums,
                "completed_at_utc": _utc_now_iso(),
            },
        )
        return {
            "status": "COMPLETED",
            "lock_id": lock_id,
            "lock_sha256": lock_sha256,
            "receipt_path": receipt_path,
            "published_output_dir": published_dir_str,
            "eval_window": dict(frozen_window),
            "metrics": saved_metrics,
            "artifact_checksums": artifact_checksums,
            "loader_called": True,
        }
    except BaseException as exc:
        # Record safe summary only — never leak holdout rows or metrics into receipt
        safe_summary = f"{type(exc).__name__}: holdout evaluation failed"[:200]
        try:
            _update_receipt_for_lease(
                receipt_path,
                run_id,
                {
                    "status": "FAILED",
                    "loader_invoked": bool(loader_invoked),
                    "published_output_dir": None,
                    "failed_at_utc": _utc_now_iso(),
                    "error_summary": safe_summary,
                },
            )
        except Exception:
            pass
        raise
