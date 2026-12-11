"""CLI entry point for the TV4 binary next-day rain prediction pipeline.

Two strictly separated stages:
  1. --stage dev:
       Reads strictly <= 2023-12-31 (allow_holdout_2024=False), computes labels and
       ordered allow-list features (core=50, extended=75), fits frozen baselines and
       the fixed candidate grid on model_ready_train, selects the winner and threshold
       on model_ready_val, saves rain_model_bundle.joblib, and writes a DRAFT
       locked_selection.json with approved_by_user=false.
  2. --stage evaluate-test --lock-file <path>:
       Authorizes and runs the official single-shot holdout evaluation (or read-only
       --mode recover-completed) strictly through src.prediction.artifacts.run_holdout_evaluation.
       No CLI flags exist to override the shared canonical receipt registry
       (receipt_dir=None, allow_custom_receipt_dir=False) or the official holdout
       window (2023-12-24..2024-12-31, Test 2024-01-01..2024-12-31).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import artifacts as _artifacts_mod  # noqa: E402
from src.prediction.artifacts import (  # noqa: E402
    _STAGE_LEASE_POLL_SECONDS,
    _acquire_stage_output_lease,
    _cleanup_empty_created_dirs,
    _handoff_output_lease,
    _is_same_file_path,
    _is_same_or_descendant,
    _load_model_bundle_with_digest_and_size,
    _mkdir_tracking_created,
    _normalize_resolved_path,
    _parse_json_object_bytes,
    _paths_overlap,
    _read_lock_snapshot_once,
    _read_regular_file_bytes_with_sha256,
    predict_rain,
    run_holdout_evaluation,
    save_locked_selection,
    save_model_bundle,
    verify_bundle_matches_metrics,
)
from src.prediction.config import (  # noqa: E402
    AP_TOL,
    CORE_FEATURE_NAMES,
    DATASET_VERSION,
    DEFAULT_FIGURES_DIR,
    DEFAULT_LOCATIONS_PATH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PREDICTION_DATASET_PATH,
    DEV_MAX_OBS_DATE,
    DEV_START_DATE,
    DROP_INITIAL_DAYS,
    DUPLICATE_GRID_PAIRS,
    F1_TOL,
    FEATURE_SET_COLUMNS,
    HISTORY_WINDOW_DAYS,
    MODEL_FAMILIES,
    OFFICIAL_HISTORY_START_DATE,
    OFFICIAL_TEST_END_DATE,
    OFFICIAL_TEST_START_DATE,
    RAIN_THRESHOLD_MM,
    RANDOM_SEED,
    ROC_TOL,
    THRESHOLD_GRID,
    TRAIN_END_DATE,
    VAL_END_DATE,
    VAL_START_DATE,
    WORKSPACE_WORK_DIR,
    compute_feature_names_sha256,
    load_expected_cities,
)
from src.prediction.data_loader import (  # noqa: E402
    load_daily_prediction_dataset,
    validate_input_continuity,
)
from src.prediction.evaluate import (  # noqa: E402
    _atomic_write_parquet,
    build_threshold_sweep,
    compute_60_grid_sample_weights,
    compute_binary_classification_metrics,
    select_best_candidate,
    select_best_threshold,
)
from src.prediction.features import build_prediction_features  # noqa: E402
from src.prediction.labeling import build_strict_next_day_label  # noqa: E402
from src.prediction.models import (  # noqa: E402
    _atomic_write_bytes,
    _atomic_write_csv,
    _atomic_write_json,
    evaluate_model_grid,
    fit_baselines,
    fit_candidate,
)
from src.prediction.splits import assign_strict_splits  # noqa: E402

DEFAULT_DEV_OUTPUT_DIR = WORKSPACE_WORK_DIR / "models" / "prediction_dev"
DEFAULT_ANALYSIS_DIR = WORKSPACE_WORK_DIR / "t011_error_analysis"
_DEFAULT_BUNDLE_FILENAME = "rain_model_bundle.joblib"
_DEFAULT_BASELINES_FILENAME = "baselines_bundle.json"
_DEFAULT_LOCK_FILENAME = "locked_selection.json"
_DEFAULT_DEV_FEATURES_FILENAME = "dev_prediction_features.parquet"

_PROTECTED_DEV_OR_HOLDOUT_FILENAMES: frozenset[str] = frozenset(
    {
        "baselines_bundle.json",
        "validation_comparison.csv",
        "threshold_sweep_val.csv",
        "rain_model_bundle.joblib",
        "locked_selection.json",
        "metrics.json",
        "metrics_by_city.csv",
        "metrics_by_season.csv",
        "metrics_by_region.csv",
        "metrics_60_grids.csv",
        "test_predictions.parquet",
        "dev_prediction_features.parquet",
    }
)
_SEALED_CORE_FILENAMES: frozenset[str] = frozenset(
    {
        "baselines_bundle.json",
        "rain_model_bundle.joblib",
        "locked_selection.json",
        "metrics.json",
        "test_predictions.parquet",
    }
)
_EXCLUSIVE_COPY_CHUNK_BYTES = 1024 * 1024


def _is_protected_artifact_name(filename: str) -> bool:
    """Return True if filename matches any managed Dev/Holdout/receipt artifact."""
    low = filename.lower()
    if low in _PROTECTED_DEV_OR_HOLDOUT_FILENAMES:
        return True
    if low.startswith("test_eval_receipt__") and low.endswith(".json"):
        return True
    if low.startswith("inference_") and low.endswith("_features.parquet"):
        return True
    return False


def _collect_registry_sealed_dirs(registry_dir: Path) -> list[Path]:
    """Read-only scan collecting target/published output dirs recorded in holdout receipts."""
    if not registry_dir.exists():
        return []
    if not registry_dir.is_dir():
        raise ValueError(f"Receipt registry path is not a directory: {registry_dir}")
    sealed: list[Path] = []
    for rec_path in sorted(registry_dir.glob("test_eval_receipt__*.json")):
        raw_bytes: bytes | None = None
        for attempt in range(5):
            try:
                raw_bytes, _, _ = _read_regular_file_bytes_with_sha256(
                    rec_path, "Existing holdout receipt"
                )
            except FileNotFoundError:
                raw_bytes = None
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(_STAGE_LEASE_POLL_SECONDS)
                continue
            if len(raw_bytes) > 0:
                break
            if attempt < 4:
                time.sleep(_STAGE_LEASE_POLL_SECONDS)
        if not raw_bytes:
            continue
        rec_data = _parse_json_object_bytes(
            raw_bytes, f"Existing holdout receipt ({rec_path.name})"
        )
        for key in ("published_output_dir", "target_output_dir"):
            raw_dir = rec_data.get(key)
            if isinstance(raw_dir, str) and raw_dir.strip():
                sealed.append(Path(raw_dir).resolve())
    return sealed


def _has_published_holdout_marker(directory: Path) -> bool:
    """Return True if directory contains both locked_selection.json and metrics.json."""
    if not directory.is_dir():
        return False
    try:
        names = {entry.name.lower() for entry in directory.iterdir()}
    except OSError:
        return False
    return "locked_selection.json" in names and "metrics.json" in names


def _ancestor_is_published_holdout_dir(path: Path) -> Path | None:
    """Return the first existing ancestor (including path if dir) holding a published snapshot."""
    resolved = Path(path).resolve()
    candidates = (resolved, *resolved.parents)
    for anc in candidates:
        if _has_published_holdout_marker(anc):
            return anc
    return None


def _validate_dev_write_targets(
    out_dir: Path,
    dev_feat_path: Path,
    *,
    dataset_path: Path,
    locations_path: Path,
    _allowed_existing_files: frozenset[Path] = frozenset(),
) -> tuple[Path, Path]:
    """Fail-fast before any Dev mkdir/write if outputs collide with sealed/existing artifacts."""
    if not str(out_dir).strip():
        raise ValueError("Parameter '--output-dir' cannot be empty")
    if not str(dev_feat_path).strip():
        raise ValueError("Parameter '--dev-features-path' cannot be empty")

    out_resolved = Path(out_dir).resolve()
    feat_resolved = Path(dev_feat_path).resolve()
    feat_norm = _normalize_resolved_path(feat_resolved)
    registry_dir = Path(_artifacts_mod.DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR).resolve()

    if out_resolved.exists() and not out_resolved.is_dir():
        raise ValueError(
            f"--output-dir points to an existing non-directory path: {out_resolved}"
        )
    if _paths_overlap(out_resolved, registry_dir):
        raise ValueError(
            f"--output-dir ({out_resolved}) overlaps receipt registry ({registry_dir})"
        )

    sealed_dirs = _collect_registry_sealed_dirs(registry_dir)
    for s_dir in sealed_dirs:
        if _paths_overlap(out_resolved, s_dir):
            raise ValueError(
                f"Refusing to run --stage dev targeting sealed holdout directory "
                f"({s_dir}); got --output-dir={out_resolved}"
            )
        if _is_same_or_descendant(feat_resolved, s_dir):
            raise ValueError(
                f"Refusing to write --dev-features-path ({feat_resolved}) inside "
                f"sealed holdout directory ({s_dir})"
            )

    anc_pub_out = _ancestor_is_published_holdout_dir(out_resolved)
    if anc_pub_out is not None:
        raise ValueError(
            f"Refusing to run --stage dev inside published holdout directory "
            f"({anc_pub_out}); got --output-dir={out_resolved}"
        )

    if out_resolved.is_dir():
        for entry in sorted(out_resolved.iterdir(), key=lambda p: p.name.lower()):
            if (
                _allowed_existing_files
                and _normalize_resolved_path(entry) in _allowed_existing_files
            ):
                continue
            if _is_protected_artifact_name(entry.name):
                raise ValueError(
                    f"Refusing to overwrite existing protected artifact {entry.name!r} "
                    f"in {out_resolved}; supply a fresh --output-dir"
                )

    if feat_resolved.is_dir():
        raise ValueError(
            f"--dev-features-path points to an existing directory: {feat_resolved}"
        )
    if feat_norm not in _allowed_existing_files and (
        feat_resolved.exists() or feat_resolved.is_symlink()
    ):
        raise ValueError(
            f"Refusing to overwrite existing --dev-features-path: {feat_resolved}; "
            f"supply a fresh file path"
        )
    if _is_same_or_descendant(feat_resolved, registry_dir):
        raise ValueError(
            f"--dev-features-path ({feat_resolved}) cannot be inside receipt registry "
            f"({registry_dir})"
        )
    anc_pub_feat = _ancestor_is_published_holdout_dir(feat_resolved.parent)
    if anc_pub_feat is not None:
        raise ValueError(
            f"Refusing to write --dev-features-path ({feat_resolved}) inside "
            f"published holdout directory ({anc_pub_feat})"
        )
    feat_low = feat_resolved.name.lower()
    if feat_low != _DEFAULT_DEV_FEATURES_FILENAME and _is_protected_artifact_name(feat_low):
        raise ValueError(
            f"--dev-features-path cannot use reserved artifact filename {feat_resolved.name!r}"
        )
    if _is_same_file_path(feat_resolved, Path(dataset_path).resolve()):
        raise ValueError("--dev-features-path cannot point to --dataset-path")
    if _is_same_file_path(feat_resolved, Path(locations_path).resolve()):
        raise ValueError("--dev-features-path cannot point to --locations-path")

    return out_resolved, feat_resolved


def _publish_new_file_exclusive(src_path: Path, dst_path: Path) -> None:
    """Publish src_path to dst_path via O_CREAT | O_EXCL, refusing any overwrite."""
    dst_resolved = Path(dst_path).resolve()
    if dst_resolved.is_symlink() or dst_resolved.exists():
        raise ValueError(
            f"Refusing to overwrite existing output file: {dst_resolved}"
        )
    open_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        open_flags |= os.O_BINARY
    try:
        fd = os.open(str(dst_resolved), open_flags, 0o644)
    except FileExistsError:
        raise ValueError(
            f"Refusing to overwrite existing output file: {dst_resolved}"
        ) from None
    try:
        with os.fdopen(fd, "wb") as dst_handle, open(src_path, "rb") as src_handle:
            shutil.copyfileobj(src_handle, dst_handle, length=_EXCLUSIVE_COPY_CHUNK_BYTES)
            dst_handle.flush()
            os.fsync(dst_handle.fileno())
    except BaseException:
        try:
            dst_resolved.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _validate_diagnostic_output_dirs(
    published_output_dir: Path,
    figures_dir: Path,
    analysis_dir: Path,
) -> tuple[Path, Path, Path]:
    """Reject figures/analysis dirs equal to or beneath published_output_dir or registry."""
    for flag_name, raw_p in (
        ("published_output_dir", published_output_dir),
        ("--figures-dir", figures_dir),
        ("--analysis-dir", analysis_dir),
    ):
        if not str(raw_p).strip():
            raise ValueError(f"Parameter '{flag_name}' cannot be empty")

    pub_resolved = Path(published_output_dir).resolve()
    fig_resolved = Path(figures_dir).resolve()
    ana_resolved = Path(analysis_dir).resolve()
    registry_dir = Path(_artifacts_mod.DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR).resolve()
    sealed_dirs = _collect_registry_sealed_dirs(registry_dir)

    for flag_name, target_dir in (
        ("--figures-dir", fig_resolved),
        ("--analysis-dir", ana_resolved),
    ):
        if target_dir.exists() and not target_dir.is_dir():
            raise ValueError(
                f"{flag_name} points to an existing non-directory path: {target_dir}"
            )
        if _is_same_or_descendant(target_dir, pub_resolved):
            raise ValueError(
                f"{flag_name} ({target_dir}) cannot equal or be a subdirectory of "
                f"published_output_dir ({pub_resolved})"
            )
        if _is_same_or_descendant(target_dir, registry_dir):
            raise ValueError(
                f"{flag_name} ({target_dir}) cannot equal or be a subdirectory of "
                f"receipt registry ({registry_dir})"
            )
        for s_dir in sealed_dirs:
            if _is_same_or_descendant(target_dir, s_dir):
                raise ValueError(
                    f"{flag_name} ({target_dir}) cannot equal or be a subdirectory of "
                    f"sealed holdout directory ({s_dir})"
                )
        anc_pub = _ancestor_is_published_holdout_dir(target_dir)
        if anc_pub is not None:
            raise ValueError(
                f"{flag_name} ({target_dir}) cannot equal or be inside published "
                f"holdout directory ({anc_pub})"
            )
        if target_dir.is_dir():
            for entry in sorted(target_dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.name.lower() in _SEALED_CORE_FILENAMES:
                    raise ValueError(
                        f"{flag_name} ({target_dir}) directly contains sealed artifact "
                        f"{entry.name!r}; supply a dedicated external directory"
                    )

    return pub_resolved, fig_resolved, ana_resolved


def _normalize_mode_arg(raw_mode: str) -> Literal["evaluate", "recover_completed"]:
    """Map CLI mode spelling to run_holdout_evaluation literal."""
    if raw_mode == "evaluate":
        return "evaluate"
    if raw_mode in ("recover-completed", "recover_completed"):
        return "recover_completed"
    raise ValueError(f"Unsupported mode: {raw_mode!r}")


def build_parser() -> argparse.ArgumentParser:
    """Construct strict CLI parser without registry or holdout-window override flags."""
    parser = argparse.ArgumentParser(
        description=(
            "Run TV4 next-day rain prediction pipeline: strictly separated "
            "development stage (<= 2023-12-31) and official one-shot holdout "
            "evaluation stage (Test 2024)."
        )
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=("dev", "evaluate-test"),
        help="Pipeline stage to execute ('dev' or 'evaluate-test').",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_PREDICTION_DATASET_PATH,
        help=(
            "TV2 input Parquet; defaults to "
            "<repo>/data/processed/tv4_prediction/daily_prediction_dataset.parquet. "
            "Use this option when preprocessing used a custom --output-dir."
        ),
    )
    parser.add_argument(
        "--locations-path",
        type=Path,
        default=DEFAULT_LOCATIONS_PATH,
        help="Path to configs/locations.csv (used in --stage dev continuity validation).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for stage outputs. Defaults to ../_work_data/models/prediction_dev "
            "for --stage dev and ../_work_data/models/prediction for --stage evaluate-test."
        ),
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Directory for rendered PNG diagnostic figures (must be outside published output).",
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=DEFAULT_ANALYSIS_DIR,
        help="Directory for supplementary error-analysis files (must be outside published output).",
    )
    parser.add_argument(
        "--dev-features-path",
        type=Path,
        default=None,
        help=(
            "Output path for materialized Dev feature Parquet (--stage dev only); "
            "defaults to <output-dir>/dev_prediction_features.parquet."
        ),
    )
    parser.add_argument(
        "--expected-dataset-version",
        type=str,
        default=DATASET_VERSION,
        help="Expected dataset_version string enforced across all inputs and outputs.",
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help="Path to approved locked_selection.json (required for --stage evaluate-test).",
    )
    parser.add_argument(
        "--bundle-file",
        type=Path,
        default=None,
        help=(
            "Optional path to rain_model_bundle.joblib (--stage evaluate-test); "
            "defaults to rain_model_bundle.joblib next to --lock-file."
        ),
    )
    parser.add_argument(
        "--baselines-file",
        type=Path,
        default=None,
        help=(
            "Optional path to baselines_bundle.json (--stage evaluate-test); "
            "defaults to baselines_bundle.json next to --lock-file."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("evaluate", "recover-completed", "recover_completed"),
        default="evaluate",
        help=(
            "Holdout execution mode (--stage evaluate-test only). "
            "'recover-completed' is strictly read-only unless --render-figures is passed."
        ),
    )
    fig_group = parser.add_mutually_exclusive_group()
    fig_group.add_argument(
        "--render-figures",
        action="store_true",
        help="Explicitly render post-hoc diagnostic PNGs and error-analysis tables.",
    )
    fig_group.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip rendering diagnostic PNGs and error-analysis tables.",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=MODEL_FAMILIES,
        default=list(MODEL_FAMILIES),
        help="Model families to evaluate in --stage dev.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=("core", "extended"),
        default=["core", "extended"],
        help="Official feature sets to evaluate in --stage dev.",
    )
    parser.add_argument(
        "--compress",
        type=int,
        default=3,
        help="Joblib compression level [0..9] for bundle export in --stage dev.",
    )
    parser.add_argument(
        "--lock-id",
        type=str,
        default=None,
        help="Optional explicit lock_id for draft locked_selection.json in --stage dev.",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and cross-validate CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage == "dev":
        if args.mode != "evaluate":
            parser.error("--mode recover-completed is only valid with --stage evaluate-test")
        if args.lock_file is not None:
            parser.error("--lock-file is only valid with --stage evaluate-test")
        if args.bundle_file is not None or args.baselines_file is not None:
            parser.error("--bundle-file/--baselines-file are only valid with --stage evaluate-test")
        if not (0 <= args.compress <= 9):
            parser.error("--compress must be an integer between 0 and 9")
        if args.output_dir is None:
            args.output_dir = DEFAULT_DEV_OUTPUT_DIR
        if args.dev_features_path is None:
            args.dev_features_path = Path(args.output_dir) / _DEFAULT_DEV_FEATURES_FILENAME
    else:
        if args.lock_file is None:
            parser.error("--stage evaluate-test requires --lock-file <locked_selection.json>")
        if args.dev_features_path is not None:
            parser.error("--dev-features-path is only valid with --stage dev")
        if args.output_dir is None:
            args.output_dir = DEFAULT_OUTPUT_DIR
    return args


def _save_matplotlib_figure_atomic(fig: Any, target: Path, dpi: int = 150) -> Path:
    """Render a matplotlib figure to memory PNG bytes and write atomically."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return _atomic_write_bytes(target, buf.getvalue())


def _safe_float(val: Any) -> float | None:
    """Convert finite scalar to Python float, mapping None/NaN to None."""
    if val is None:
        return None
    fv = float(val)
    if not np.isfinite(fv):
        return None
    return fv


def _compute_calibration_bins(
    y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, n_bins: int = 10
) -> tuple[pd.DataFrame, float]:
    """Compute uniform probability calibration bins and Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    total_n = len(y_true)
    ece = 0.0
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
            label = f"[{lo:.1f}, {hi:.1f})"
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
            label = f"[{lo:.1f}, {hi:.1f}]"
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin_index": idx,
                    "prob_bin": label,
                    "bin_low": lo,
                    "bin_high": hi,
                    "n_samples": 0,
                    "share_of_total": 0.0,
                    "mean_pred_prob": np.nan,
                    "empirical_rain_rate": np.nan,
                    "abs_calibration_gap": np.nan,
                    "error_count": 0,
                    "error_rate": np.nan,
                    "fp": 0,
                    "fn": 0,
                }
            )
            continue
        yt_b = y_true[mask]
        yp_b = y_prob[mask]
        yd_b = y_pred[mask]
        mean_p = float(yp_b.mean())
        emp_r = float(yt_b.mean())
        gap = abs(mean_p - emp_r)
        ece += (cnt / total_n) * gap
        fp_b = int(((yt_b == 0) & (yd_b == 1)).sum())
        fn_b = int(((yt_b == 1) & (yd_b == 0)).sum())
        err_b = fp_b + fn_b
        rows.append(
            {
                "bin_index": idx,
                "prob_bin": label,
                "bin_low": lo,
                "bin_high": hi,
                "n_samples": cnt,
                "share_of_total": cnt / total_n,
                "mean_pred_prob": mean_p,
                "empirical_rain_rate": emp_r,
                "abs_calibration_gap": gap,
                "error_count": err_b,
                "error_rate": err_b / cnt,
                "fp": fp_b,
                "fn": fn_b,
            }
        )
    return pd.DataFrame(rows), float(ece)


def generate_holdout_diagnostics(
    *,
    published_output_dir: Path,
    bundle_path: Path,
    figures_dir: Path,
    analysis_dir: Path,
    expected_dataset_version: str,
    lock_metrics_val: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Render post-hoc holdout figures and error-analysis tables strictly from published outputs.

    Does NOT access raw/holdout Parquet datasets and does NOT modify any file inside
    published_output_dir (leaving all receipt-tracked checksums untouched).
    """
    pub_dir, fig_dir, ana_dir = _validate_diagnostic_output_dirs(
        published_output_dir, figures_dir, analysis_dir
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_bytes, _, _ = _read_regular_file_bytes_with_sha256(
        pub_dir / "metrics.json", "Published metrics.json"
    )
    metrics = _parse_json_object_bytes(metrics_bytes, "Published metrics.json")
    expected_bundle_sha = str(metrics["bundle_sha256"])

    # Authenticate bundle SHA-256 against published metrics before joblib.load
    bundle, _, _ = _load_model_bundle_with_digest_and_size(
        bundle_path,
        expected_dataset_version=expected_dataset_version,
        expected_sha256=expected_bundle_sha,
    )
    verify_bundle_matches_metrics(bundle, metrics)

    df_pred = pd.read_parquet(pub_dir / "test_predictions.parquet")
    df_city = pd.read_csv(pub_dir / "metrics_by_city.csv")
    df_season = pd.read_csv(pub_dir / "metrics_by_season.csv")
    df_grid = pd.read_csv(pub_dir / "metrics_60_grids.csv")
    region_csv = pub_dir / "metrics_by_region.csv"
    df_region = pd.read_csv(region_csv) if region_csv.is_file() else pd.DataFrame()

    y_true = df_pred["y_true"].to_numpy(dtype=np.int8)
    y_prob = df_pred["prob_rain"].to_numpy(dtype=np.float64)
    y_pred = df_pred["pred_rain"].to_numpy(dtype=np.int8)
    threshold = float(metrics["threshold"])
    cm = metrics["confusion_matrix"]

    # 1. Monthly breakdown by target_date
    target_dates = pd.to_datetime(df_pred["target_date"])
    target_months = target_dates.dt.month.to_numpy(dtype=int)
    monthly_rows: list[dict[str, Any]] = []
    for month_num in sorted(np.unique(target_months).tolist()):
        m_mask = target_months == month_num
        sub = compute_binary_classification_metrics(
            y_true[m_mask],
            y_prob[m_mask],
            threshold=threshold,
            y_pred_override=y_pred[m_mask],
        )
        scm = sub["confusion_matrix"]
        n_neg = int(scm["tn"] + scm["fp"])
        n_pos = int(scm["tp"] + scm["fn"])
        monthly_rows.append(
            {
                "target_month": int(month_num),
                "n_samples": int(sub["n_samples"]),
                "n_positive": int(sub["n_positive"]),
                "positive_rate": float(sub["positive_rate"]),
                "status": sub["status"],
                "pr_auc": np.nan if sub["pr_auc"] is None else float(sub["pr_auc"]),
                "roc_auc": np.nan if sub["roc_auc"] is None else float(sub["roc_auc"]),
                "accuracy": float(sub["accuracy"]),
                "precision": float(sub["precision"]),
                "recall": float(sub["recall"]),
                "f1": float(sub["f1"]),
                "brier_score": float(sub["brier_score"]),
                "fp_rate": float(scm["fp"] / n_neg) if n_neg > 0 else np.nan,
                "fn_rate": float(scm["fn"] / n_pos) if n_pos > 0 else np.nan,
                "error_rate": float((scm["fp"] + scm["fn"]) / sub["n_samples"]),
                "tn": int(scm["tn"]),
                "fp": int(scm["fp"]),
                "fn": int(scm["fn"]),
                "tp": int(scm["tp"]),
            }
        )
    df_monthly = pd.DataFrame(monthly_rows)

    # 2. Calibration & probability bins
    df_bins, ece = _compute_calibration_bins(y_true, y_prob, y_pred, n_bins=10)

    # 3. City ranking & error rates
    df_city_rank = df_city.copy()
    neg_cnt = df_city_rank["tn"] + df_city_rank["fp"]
    pos_cnt = df_city_rank["tp"] + df_city_rank["fn"]
    df_city_rank["fp_rate"] = np.where(neg_cnt > 0, df_city_rank["fp"] / neg_cnt, np.nan)
    df_city_rank["fn_rate"] = np.where(pos_cnt > 0, df_city_rank["fn"] / pos_cnt, np.nan)
    df_city_rank["error_count"] = df_city_rank["fp"] + df_city_rank["fn"]
    df_city_rank["error_rate"] = df_city_rank["error_count"] / df_city_rank["n_samples"]
    df_city_rank = df_city_rank.sort_values(
        by=["f1", "pr_auc", "city_id"], ascending=[True, True, True]
    ).reset_index(drop=True)
    df_city_rank.insert(0, "rank_f1_asc", np.arange(1, len(df_city_rank) + 1))

    # 4. Borderline probability concentration around locked threshold (+/- 0.10)
    lo_band = max(0.0, threshold - 0.10)
    hi_band = min(1.0, threshold + 0.10)
    band_mask = (y_prob >= lo_band) & (y_prob <= hi_band)
    total_errors = int((y_true != y_pred).sum())
    band_errors = int(((y_true != y_pred) & band_mask).sum())
    band_count = int(band_mask.sum())

    # 5. Duplicate ERA5 grid pairs parity check on Test predictions
    pair_parity: list[dict[str, Any]] = []
    present_cities = set(df_pred["city_id"].astype(str).unique().tolist())
    for c_a, c_b in DUPLICATE_GRID_PAIRS:
        if c_a in present_cities and c_b in present_cities:
            pa = (
                df_pred.loc[df_pred["city_id"] == c_a, ["obs_date", "y_true", "prob_rain", "pred_rain"]]
                .sort_values("obs_date")
                .reset_index(drop=True)
            )
            pb = (
                df_pred.loc[df_pred["city_id"] == c_b, ["obs_date", "y_true", "prob_rain", "pred_rain"]]
                .sort_values("obs_date")
                .reset_index(drop=True)
            )
            if len(pa) == len(pb) and len(pa) > 0:
                pair_parity.append(
                    {
                        "pair": [c_a, c_b],
                        "n_rows": int(len(pa)),
                        "labels_identical": bool(np.array_equal(pa["y_true"], pb["y_true"])),
                        "preds_identical": bool(np.array_equal(pa["pred_rain"], pb["pred_rain"])),
                        "max_prob_abs_diff": float(
                            np.max(np.abs(pa["prob_rain"].to_numpy() - pb["prob_rain"].to_numpy()))
                        ),
                    }
                )

    # 6. Feature importances (tree-based or linear coef magnitude)
    feat_names = list(bundle["feature_names"])
    core_set = set(CORE_FEATURE_NAMES)
    raw_model = bundle["model"]
    if hasattr(raw_model, "feature_importances_"):
        imp_vals = np.asarray(raw_model.feature_importances_, dtype=np.float64)
        imp_kind = "gini_feature_importance"
    elif hasattr(raw_model, "coef_"):
        imp_vals = np.abs(np.asarray(raw_model.coef_, dtype=np.float64).ravel())
        imp_kind = "abs_coefficient"
    else:
        imp_vals = np.zeros(len(feat_names), dtype=np.float64)
        imp_kind = "unavailable"
    df_imp = pd.DataFrame(
        {
            "feature": feat_names,
            "importance": imp_vals,
            "group": ["core" if f in core_set else "extended_only" for f in feat_names],
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    # 7. Write supplementary error-analysis artifacts (strictly outside published_output_dir)
    analysis_written: list[str] = []
    for fname, frame in (
        ("error_analysis_by_month.csv", df_monthly),
        ("error_analysis_by_prob_bin.csv", df_bins),
        ("error_analysis_city_ranking.csv", df_city_rank),
        ("feature_importances.csv", df_imp),
    ):
        _atomic_write_csv(ana_dir / fname, frame)
        analysis_written.append(fname)

    bl_test = metrics.get("baselines_test", {})
    bl_summary: dict[str, dict[str, float | None]] = {}
    for b_key in (
        "majority_class",
        "historical_prior_default_0_50",
        "historical_prior_val_f1_opt",
        "persistence",
    ):
        if b_key in bl_test and isinstance(bl_test[b_key], dict):
            bm = bl_test[b_key]
            bl_summary[b_key] = {
                "threshold": _safe_float(bm.get("threshold")),
                "pr_auc": _safe_float(bm.get("pr_auc")),
                "roc_auc": _safe_float(bm.get("roc_auc")),
                "accuracy": _safe_float(bm.get("accuracy")),
                "precision": _safe_float(bm.get("precision")),
                "recall": _safe_float(bm.get("recall")),
                "f1": _safe_float(bm.get("f1")),
                "brier_score": _safe_float(bm.get("brier_score")),
            }

    best_bl_pr = max(
        (v["pr_auc"] for v in bl_summary.values() if v["pr_auc"] is not None), default=None
    )
    best_bl_f1 = max(
        (v["f1"] for v in bl_summary.values() if v["f1"] is not None), default=None
    )
    best_bl_brier = min(
        (v["brier_score"] for v in bl_summary.values() if v["brier_score"] is not None),
        default=None,
    )

    val_vs_test: dict[str, float | None] = {}
    if isinstance(lock_metrics_val, dict):
        for vk, tk in (
            ("pr_auc", "pr_auc"),
            ("roc_auc", "roc_auc"),
            ("f1_opt", "f1"),
            ("precision_opt", "precision"),
            ("recall_opt", "recall"),
            ("accuracy_opt", "accuracy"),
            ("brier_score", "brier_score"),
        ):
            vv = _safe_float(lock_metrics_val.get(vk))
            tv = _safe_float(metrics.get(tk))
            if vv is not None and tv is not None:
                val_vs_test[f"delta_{tk}_test_minus_val"] = float(tv - vv)

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": str(metrics["dataset_version"]),
        "model_version": str(metrics["model_version"]),
        "candidate_id": str(metrics["candidate_id"]),
        "lock_id": str(metrics["lock_id"]),
        "bundle_sha256": expected_bundle_sha,
        "test_period": str(metrics["test_period"]),
        "threshold": threshold,
        "n_samples_test": int(metrics["n_samples_test"]),
        "n_positive_test": int(metrics["n_positive_test"]),
        "positive_rate_test": float(metrics["positive_rate_test"]),
        "n_cities": int(len(df_city)),
        "overall_test": {
            "pr_auc": _safe_float(metrics["pr_auc"]),
            "roc_auc": _safe_float(metrics["roc_auc"]),
            "accuracy": _safe_float(metrics["accuracy"]),
            "precision": _safe_float(metrics["precision"]),
            "recall": _safe_float(metrics["recall"]),
            "f1": _safe_float(metrics["f1"]),
            "brier_score": _safe_float(metrics["brier_score"]),
            "ece_10_bins": float(ece),
            "confusion_matrix": cm,
            "total_errors": total_errors,
            "overall_error_rate": float(total_errors / len(y_true)),
            "fp_share_of_errors": float(cm["fp"] / total_errors) if total_errors > 0 else 0.0,
            "fn_share_of_errors": float(cm["fn"] / total_errors) if total_errors > 0 else 0.0,
        },
        "baselines_test_summary": bl_summary,
        "gain_vs_best_baseline": {
            "pr_auc_gain": (
                float(metrics["pr_auc"] - best_bl_pr)
                if best_bl_pr is not None and metrics["pr_auc"] is not None
                else None
            ),
            "f1_gain": float(metrics["f1"] - best_bl_f1) if best_bl_f1 is not None else None,
            "brier_reduction": (
                float(best_bl_brier - metrics["brier_score"])
                if best_bl_brier is not None
                else None
            ),
        },
        "val_to_test_shift": val_vs_test,
        "borderline_probability_band": {
            "low": round(lo_band, 4),
            "high": round(hi_band, 4),
            "n_samples": band_count,
            "share_of_test": float(band_count / len(y_true)),
            "n_errors": band_errors,
            "band_error_rate": float(band_errors / band_count) if band_count > 0 else 0.0,
            "share_of_all_errors": float(band_errors / total_errors) if total_errors > 0 else 0.0,
        },
        "grid_60_sensitivity": df_grid.to_dict(orient="records"),
        "duplicate_grid_pair_parity": pair_parity,
        "bottom_5_cities_by_f1": df_city_rank.head(5)[
            ["city_id", "f1", "pr_auc", "precision", "recall", "positive_rate", "error_rate"]
        ].to_dict(orient="records"),
        "top_5_cities_by_f1": df_city_rank.tail(5).iloc[::-1][
            ["city_id", "f1", "pr_auc", "precision", "recall", "positive_rate", "error_rate"]
        ].to_dict(orient="records"),
        "importance_kind": imp_kind,
        "top_15_features": df_imp.head(15).to_dict(orient="records"),
        "extended_only_importance_share": float(
            df_imp.loc[df_imp["group"] == "extended_only", "importance"].sum()
        ),
    }
    _atomic_write_json(ana_dir / "error_analysis_summary.json", summary_payload)
    analysis_written.append("error_analysis_summary.json")

    # 8. Render 5 crisp PNG diagnostic figures
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figures_written: list[str] = []

    # Figure 1: Confusion Matrix + Model vs Baselines comparison
    fig, (ax_cm, ax_bl) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
    row_sums = mat.sum(axis=1, keepdims=True)
    row_pct = np.divide(mat, row_sums, out=np.zeros_like(mat, dtype=float), where=row_sums > 0) * 100.0
    im = ax_cm.imshow(mat, cmap="Blues", aspect="auto")
    ax_cm.grid(False)
    ax_cm.set_xticks([0, 1], ["Pred: Dry (0)", "Pred: Rain (1)"])
    ax_cm.set_yticks([0, 1], ["True: Dry (0)", "True: Rain (1)"])
    ax_cm.set_title(f"Test 2024 Confusion Matrix (thr = {threshold:.2f}, n = {len(y_true):,})")
    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    vmax = float(mat.max()) if mat.max() > 0 else 1.0
    for r in range(2):
        for c in range(2):
            color = "white" if mat[r, c] > 0.55 * vmax else "#111827"
            ax_cm.text(
                c,
                r,
                f"{cell_labels[r][c]}\n{mat[r, c]:,}\n({row_pct[r, c]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    comp_entries: list[tuple[str, float, float, float, float]] = [
        (
            f"Final RF\n(thr={threshold:.2f})",
            float(metrics["pr_auc"] or 0.0),
            float(metrics["roc_auc"] or 0.0),
            float(metrics["f1"]),
            float(metrics["brier_score"]),
        )
    ]
    prior_opt_thr = bl_summary.get("historical_prior_val_f1_opt", {}).get("threshold")
    prior_lbl = (
        f"BL-2 Prior\n(thr={prior_opt_thr:.2f})"
        if prior_opt_thr is not None
        else "BL-2 Prior\n(opt F1)"
    )
    for b_key, b_label in (
        ("persistence", "BL-3\nPersistence"),
        ("historical_prior_val_f1_opt", prior_lbl),
        ("majority_class", "BL-1\nMajority"),
    ):
        if b_key in bl_summary:
            bv = bl_summary[b_key]
            comp_entries.append(
                (
                    b_label,
                    float(bv["pr_auc"] or 0.0),
                    float(bv["roc_auc"] or 0.0),
                    float(bv["f1"] or 0.0),
                    float(bv["brier_score"] or 0.0),
                )
            )
    x_pos = np.arange(len(comp_entries))
    width = 0.20
    metric_specs = [
        ("PR-AUC (AP)", 1, "#1d4ed8"),
        ("ROC-AUC", 2, "#0d9488"),
        ("F1-Score", 3, "#d97706"),
        ("Brier (lower=better)", 4, "#dc2626"),
    ]
    for m_idx, (m_label, tup_idx, col) in enumerate(metric_specs):
        vals = [e[tup_idx] for e in comp_entries]
        bars = ax_bl.bar(x_pos + (m_idx - 1.5) * width, vals, width, label=m_label, color=col, alpha=0.9)
        for bar, v in zip(bars, vals):
            ax_bl.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )
    ax_bl.set_xticks(x_pos, [e[0] for e in comp_entries])
    ax_bl.set_ylim(0.0, 1.12)
    ax_bl.set_ylabel("Score")
    ax_bl.set_title("Test 2024: Locked RF vs Frozen Baselines (No Refit)")
    ax_bl.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.suptitle(f"Holdout Evaluation Summary — {metrics['candidate_id']}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_matplotlib_figure_atomic(fig, fig_dir / "test_confusion_and_baseline_comparison.png")
    plt.close(fig)
    figures_written.append("test_confusion_and_baseline_comparison.png")

    # Figure 2: Precision-Recall & ROC curves (only when both classes are present)
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    if len(np.unique(y_true)) == 2:
        prec_c, rec_c, _ = precision_recall_curve(y_true, y_prob)
        fpr_c, tpr_c, _ = roc_curve(y_true, y_prob)
        pos_rate = float(metrics["positive_rate_test"])
        ax_pr.plot(rec_c, prec_c, color="#1d4ed8", lw=2.2, label=f"RF (PR-AUC = {metrics['pr_auc']:.4f})")
        ax_pr.axhline(pos_rate, color="#6b7280", ls="--", lw=1.3, label=f"Prevalence baseline ({pos_rate:.4f})")
        ax_pr.scatter(
            [metrics["recall"]],
            [metrics["precision"]],
            color="#dc2626",
            s=80,
            zorder=5,
            label=f"thr={threshold:.2f} (P={metrics['precision']:.3f}, R={metrics['recall']:.3f})",
        )
        ax_pr.set_xlim(0.0, 1.01)
        ax_pr.set_ylim(max(0.0, pos_rate - 0.12), 1.02)
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title("Precision-Recall Curve (Test 2024)")
        ax_pr.legend(loc="lower left", fontsize=9)

        n_neg_tot = cm["tn"] + cm["fp"]
        op_fpr = cm["fp"] / n_neg_tot if n_neg_tot > 0 else 0.0
        ax_roc.plot(fpr_c, tpr_c, color="#0d9488", lw=2.2, label=f"RF (ROC-AUC = {metrics['roc_auc']:.4f})")
        ax_roc.plot([0, 1], [0, 1], color="#6b7280", ls="--", lw=1.3, label="Random (0.5000)")
        ax_roc.scatter(
            [op_fpr],
            [metrics["recall"]],
            color="#dc2626",
            s=80,
            zorder=5,
            label=f"thr={threshold:.2f} (FPR={op_fpr:.3f}, TPR={metrics['recall']:.3f})",
        )
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.02)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.set_title("ROC Curve (Test 2024)")
        ax_roc.legend(loc="lower right", fontsize=9)
    else:
        ax_pr.text(0.5, 0.5, "Single class in y_true", ha="center", va="center")
        ax_roc.text(0.5, 0.5, "Single class in y_true", ha="center", va="center")
    fig.tight_layout()
    _save_matplotlib_figure_atomic(fig, fig_dir / "test_pr_roc_curves.png")
    plt.close(fig)
    figures_written.append("test_pr_roc_curves.png")

    # Figure 3: Calibration Curve + Predicted Probability Distribution
    fig, (ax_cal, ax_hist) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    valid_bins = df_bins.dropna(subset=["mean_pred_prob", "empirical_rain_rate"])
    ax_cal.plot([0, 1], [0, 1], color="#6b7280", ls="--", lw=1.3, label="Perfect calibration")
    ax_cal.plot(
        valid_bins["mean_pred_prob"],
        valid_bins["empirical_rain_rate"],
        marker="o",
        color="#1d4ed8",
        lw=2.0,
        markersize=6.5,
        label=f"RF (Brier={metrics['brier_score']:.4f}, ECE={ece:.4f})",
    )
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Rain Frequency")
    ax_cal.set_title("Probability Calibration Curve (10 Bins, Test 2024)")
    ax_cal.legend(loc="upper left", fontsize=9)

    hist_bins = np.linspace(0.0, 1.0, 26)
    ax_hist.hist(
        y_prob[y_true == 0],
        bins=hist_bins,
        alpha=0.60,
        color="#f59e0b",
        label=f"True Dry (y=0, n={(y_true == 0).sum():,})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax_hist.hist(
        y_prob[y_true == 1],
        bins=hist_bins,
        alpha=0.60,
        color="#2563eb",
        label=f"True Rain (y=1, n={(y_true == 1).sum():,})",
        edgecolor="white",
        linewidth=0.5,
    )
    ax_hist.axvline(threshold, color="#dc2626", ls="--", lw=2.0, label=f"Locked threshold = {threshold:.2f}")
    ax_hist.axvspan(lo_band, hi_band, color="#dc2626", alpha=0.08, label=f"Borderline [{lo_band:.2f}, {hi_band:.2f}]")
    ax_hist.set_xlabel("Predicted Probability P(rain_tomorrow = 1)")
    ax_hist.set_ylabel("Number of Province-Days")
    ax_hist.set_title("Predicted Probability Distribution by True Label")
    ax_hist.legend(loc="upper center", fontsize=8.5)
    fig.tight_layout()
    _save_matplotlib_figure_atomic(fig, fig_dir / "test_calibration_and_prob_dist.png")
    plt.close(fig)
    figures_written.append("test_calibration_and_prob_dist.png")

    # Figure 4: Breakdown by Season (target_date), Region (post-hoc), and 60-grid sensitivity
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 5.4), gridspec_kw={"width_ratios": [1.0, 1.6, 0.95]})
    ax_s, ax_r, ax_g = axes
    sx = np.arange(len(df_season))
    sw = 0.25
    ax_s.bar(sx - sw, df_season["pr_auc"].fillna(0), sw, label="PR-AUC", color="#1d4ed8")
    ax_s.bar(sx, df_season["f1"], sw, label="F1", color="#d97706")
    ax_s.bar(sx + sw, df_season["positive_rate"], sw, label="Rain rate", color="#64748b", alpha=0.75)
    for i, row in df_season.iterrows():
        ax_s.text(i, float(row["f1"]) + 0.015, f"{row['f1']:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax_s.set_xticks(sx, df_season["season"].tolist())
    ax_s.set_ylim(0.0, 1.08)
    ax_s.set_ylabel("Score / Rate")
    ax_s.set_title("By Season (assigned on target_date)")
    ax_s.legend(loc="lower right", fontsize=8)

    if len(df_region) > 0:
        rx = np.arange(len(df_region))
        ax_r.bar(rx - sw, df_region["pr_auc"].fillna(0), sw, label="PR-AUC", color="#1d4ed8")
        ax_r.bar(rx, df_region["f1"], sw, label="F1", color="#0d9488")
        ax_r.bar(rx + sw, df_region["positive_rate"], sw, label="Rain rate", color="#64748b", alpha=0.75)
        for i, row in df_region.iterrows():
            ax_r.text(i, float(row["f1"]) + 0.015, f"{row['f1']:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax_r.set_xticks(rx, [str(r).replace("_", " ") for r in df_region["region"].tolist()], fontsize=8.3, rotation=28, ha="right")
        ax_r.set_ylim(0.0, 1.08)
        ax_r.set_title("By Region (post-hoc breakdown)")
        ax_r.legend(loc="lower right", fontsize=8)
    else:
        ax_r.text(0.5, 0.5, "No region column", ha="center", va="center")
        ax_r.set_title("By Region")

    g_labels = ["63 Provinces\n(unweighted)"]
    g_ap = [float(metrics["pr_auc"] or 0.0)]
    g_f1 = [float(metrics["f1"])]
    for _, grow in df_grid.iterrows():
        lbl = "60 Grids\n(weighted)" if "weight" in str(grow["method"]) else "60 Grids\n(1 rep/cell)"
        g_labels.append(lbl)
        g_ap.append(float(grow["pr_auc"]) if pd.notna(grow["pr_auc"]) else 0.0)
        g_f1.append(float(grow["f1"]))
    gx = np.arange(len(g_labels))
    gw = 0.32
    ax_g.bar(gx - gw / 2, g_ap, gw, label="PR-AUC", color="#1d4ed8")
    ax_g.bar(gx + gw / 2, g_f1, gw, label="F1", color="#d97706")
    for i, (ap_v, f1_v) in enumerate(zip(g_ap, g_f1)):
        ax_g.text(i - gw / 2, ap_v + 0.008, f"{ap_v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax_g.text(i + gw / 2, f1_v + 0.008, f"{f1_v:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax_g.set_xticks(gx, g_labels, fontsize=8.5)
    lo_y = max(0.0, min(g_ap + g_f1) - 0.12)
    ax_g.set_ylim(lo_y, min(1.05, max(g_ap + g_f1) + 0.12))
    ax_g.set_title("63 Provinces vs 60 ERA5 Grids")
    ax_g.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    _save_matplotlib_figure_atomic(fig, fig_dir / "test_season_region_60grid.png")
    plt.close(fig)
    figures_written.append("test_season_region_60grid.png")

    # Figure 5: Top/Bottom provinces by F1 + Top-20 Feature Importances
    fig, (ax_ct, ax_fi) = plt.subplots(1, 2, figsize=(14.4, 6.4), gridspec_kw={"width_ratios": [1.0, 1.15]})
    k_show = min(10, max(1, len(df_city_rank) // 2))
    if len(df_city_rank) <= 20:
        subset_cities = df_city_rank.copy()
        city_colors = ["#2563eb"] * len(subset_cities)
        ct_title = f"Province F1-Score on Test 2024 (n = {len(subset_cities)})"
    else:
        bot = df_city_rank.head(k_show)
        top = df_city_rank.tail(k_show)
        subset_cities = pd.concat([bot, top], ignore_index=True)
        city_colors = ["#dc2626"] * len(bot) + ["#16a34a"] * len(top)
        ct_title = f"Bottom-{k_show} (red) & Top-{k_show} (green) Provinces by Test F1"
    cy = np.arange(len(subset_cities))
    ax_ct.barh(cy, subset_cities["f1"], color=city_colors, alpha=0.88)
    ax_ct.axvline(float(metrics["f1"]), color="#111827", ls="--", lw=1.2, label=f"Overall F1 = {metrics['f1']:.3f}")
    for i, row in subset_cities.iterrows():
        ax_ct.text(float(row["f1"]) + 0.008, i, f"{row['f1']:.3f}", va="center", fontsize=8)
    ax_ct.set_yticks(cy, subset_cities["city_id"].tolist(), fontsize=8.5)
    ax_ct.set_xlim(0.0, 1.06)
    ax_ct.set_xlabel("F1-Score (Test 2024)")
    ax_ct.set_title(ct_title)
    ax_ct.legend(loc="lower right", fontsize=8.5)

    top_fi = df_imp.head(min(20, len(df_imp))).iloc[::-1].reset_index(drop=True)
    fy = np.arange(len(top_fi))
    fi_colors = ["#1d4ed8" if g == "core" else "#7c3aed" for g in top_fi["group"]]
    ax_fi.barh(fy, top_fi["importance"], color=fi_colors, alpha=0.88)
    for i, row in top_fi.iterrows():
        ax_fi.text(float(row["importance"]) + 0.001, i, f"{row['importance']:.3f}", va="center", fontsize=7.8)
    ax_fi.set_yticks(fy, top_fi["feature"].tolist(), fontsize=8.3)
    ax_fi.set_xlim(0.0, float(top_fi["importance"].max()) * 1.18 + 1e-6)
    ax_fi.set_xlabel("Feature Importance (Train-only RF Gini)")
    ax_fi.set_title("Top-20 Features (blue=CORE, purple=EXTENDED-only)")
    fig.tight_layout()
    _save_matplotlib_figure_atomic(fig, fig_dir / "test_city_performance_and_importance.png")
    plt.close(fig)
    figures_written.append("test_city_performance_and_importance.png")

    return {"figures_written": figures_written, "analysis_written": analysis_written}


def run_dev_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Execute strictly Dev-only pipeline (<= 2023-12-31, approved_by_user=false)."""
    raw_out_dir = args.output_dir if args.output_dir is not None else DEFAULT_DEV_OUTPUT_DIR
    raw_feat_path = (
        args.dev_features_path
        if args.dev_features_path is not None
        else Path(raw_out_dir) / _DEFAULT_DEV_FEATURES_FILENAME
    )
    dataset_resolved = Path(args.dataset_path).resolve()
    locations_resolved = Path(args.locations_path).resolve()

    # Fast read-only pre-check before touching any lease or directory on disk
    out_dir, dev_feat_path = _validate_dev_write_targets(
        raw_out_dir,
        raw_feat_path,
        dataset_path=dataset_resolved,
        locations_path=locations_resolved,
    )

    def _revalidate(allowed: frozenset[Path] = frozenset()) -> None:
        _validate_dev_write_targets(
            out_dir,
            dev_feat_path,
            dataset_path=dataset_resolved,
            locations_path=locations_resolved,
            _allowed_existing_files=allowed,
        )

    with _acquire_stage_output_lease(
        stage="dev",
        output_dir=out_dir,
        dev_features_path=dev_feat_path,
        on_locked_validate=_revalidate,
    ):
        expected_cities = load_expected_cities(locations_resolved)

        df_raw = load_daily_prediction_dataset(
            path=dataset_resolved,
            expected_dataset_version=args.expected_dataset_version,
            max_obs_date=DEV_MAX_OBS_DATE,
            allow_holdout_2024=False,
        )
        validate_input_continuity(
            df_raw,
            expected_cities=expected_cities,
            expected_start_date=DEV_START_DATE,
            expected_end_date=DEV_MAX_OBS_DATE,
            strict=True,
        )
        df_labeled = build_strict_next_day_label(
            df_raw, rain_threshold_mm=RAIN_THRESHOLD_MM
        )

        ordered_profiles = list(dict.fromkeys(args.feature_sets))
        ordered_families = list(dict.fromkeys(args.families))
        build_profile: Literal["core", "extended"] = (
            "extended" if "extended" in ordered_profiles else "core"
        )
        df_feat = build_prediction_features(
            df_labeled, feature_set=build_profile, include_label_cols=True
        )

        splits_by_profile: dict[str, dict[str, Any]] = {}
        ref_train_sha: str | None = None
        ref_val_sha: str | None = None
        for profile in ordered_profiles:
            feat_cols = list(FEATURE_SET_COLUMNS[profile])
            sp = assign_strict_splits(
                df_feat,
                feat_cols,
                stage="dev",
                drop_initial_days=DROP_INITIAL_DAYS,
                require_full_24h=True,
                train_end_date=TRAIN_END_DATE,
                val_start_date=VAL_START_DATE,
                val_end_date=VAL_END_DATE,
                test_start_date=OFFICIAL_TEST_START_DATE,
                test_end_date=OFFICIAL_TEST_END_DATE,
                expected_train_key_sha256=ref_train_sha,
                expected_val_key_sha256=ref_val_sha,
            )
            if ref_train_sha is None:
                ref_train_sha = str(sp["train_key_sha256"])
                ref_val_sha = str(sp["val_key_sha256"])
            splits_by_profile[profile] = sp

        # Fail fast before fitting if an external direct holdout call sealed the target
        _revalidate()

        # Build all Dev outputs inside an isolated temporary staging dir first
        with tempfile.TemporaryDirectory(prefix=".tv4_dev_stage_") as tmp_stage_str:
            stage_dir = Path(tmp_stage_str)
            staged_feat_path = stage_dir / _DEFAULT_DEV_FEATURES_FILENAME
            _atomic_write_parquet(staged_feat_path, df_feat)

            first_sp = splits_by_profile[ordered_profiles[0]]
            staged_baselines_path = stage_dir / _DEFAULT_BASELINES_FILENAME
            fit_baselines(
                first_sp["train"],
                output_path=staged_baselines_path,
                val=first_sp["val"],
                train_end_date=TRAIN_END_DATE,
                val_start_date=VAL_START_DATE,
                val_end_date=VAL_END_DATE,
                test_start_date=OFFICIAL_TEST_START_DATE,
                enforce_strict_label_boundary=True,
            )
            base_bytes, base_sha, base_size = _read_regular_file_bytes_with_sha256(
                staged_baselines_path, "Baselines bundle"
            )
            _ = base_bytes

            grid_frames: list[pd.DataFrame] = []
            for profile in ordered_profiles:
                sp = splits_by_profile[profile]
                df_grid = evaluate_model_grid(
                    sp["train"],
                    sp["val"],
                    feature_set_name=profile,
                    model_families=ordered_families,
                    expected_baselines=staged_baselines_path,
                    baselines_sha256=base_sha,
                    random_seed=RANDOM_SEED,
                    train_end_date=TRAIN_END_DATE,
                    val_start_date=VAL_START_DATE,
                    val_end_date=VAL_END_DATE,
                    test_start_date=OFFICIAL_TEST_START_DATE,
                    enforce_strict_label_boundary=True,
                )
                grid_frames.append(df_grid)
            df_all = pd.concat(grid_frames, ignore_index=True)
            staged_comparison_path = stage_dir / "validation_comparison.csv"
            _atomic_write_csv(staged_comparison_path, df_all)

            winner = select_best_candidate(
                df_all, ap_tol=AP_TOL, roc_tol=ROC_TOL, require_cohort_hashes=True
            )
            win_profile = str(winner["feature_set_name"])
            win_family = str(winner["model_family"])
            win_cid = str(winner["candidate_id"])
            win_row = df_all.loc[df_all["candidate_id"] == win_cid].iloc[0]
            win_hparams = json.loads(str(win_row["hyperparams_json"]))
            win_sp = splits_by_profile[win_profile]
            win_feats = list(FEATURE_SET_COLUMNS[win_profile])

            fitted = fit_candidate(
                win_sp["train"],
                win_family,
                hyperparams=win_hparams,
                feature_names=win_feats,
                random_seed=RANDOM_SEED,
                train_end_date=TRAIN_END_DATE,
                val_start_date=VAL_START_DATE,
                val_end_date=VAL_END_DATE,
                test_start_date=OFFICIAL_TEST_START_DATE,
                enforce_strict_label_boundary=True,
            )
            temp_bundle = {
                "schema_version": "1.0",
                "model": fitted["model"],
                "preprocessor": fitted["preprocessor"],
                "feature_names": win_feats,
                "feature_set_name": win_profile,
                "candidate_id": win_cid,
                "threshold": 0.50,
                "dataset_version": args.expected_dataset_version,
                "model_version": f"tv4_{win_cid}_v1",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            val_preds_raw = predict_rain(
                temp_bundle,
                win_sp["val"]["X"],
                expected_dataset_version=args.expected_dataset_version,
            )
            y_val = win_sp["val"]["y"].to_numpy(dtype=np.int8)
            p_val = val_preds_raw["prob_rain"].to_numpy(dtype=np.float64)
            df_sweep = build_threshold_sweep(y_val, p_val, thresholds=THRESHOLD_GRID)
            staged_sweep_path = stage_dir / "threshold_sweep_val.csv"
            _atomic_write_csv(staged_sweep_path, df_sweep)
            best_thr = select_best_threshold(df_sweep, f1_tol=F1_TOL)
            opt_thr = float(best_thr["threshold"])

            val_m_05 = compute_binary_classification_metrics(y_val, p_val, threshold=0.50)
            val_m_opt = compute_binary_classification_metrics(
                y_val, p_val, threshold=opt_thr
            )
            sw_60 = compute_60_grid_sample_weights(
                win_sp["val"]["meta"]["city_id"].tolist()
            )
            val_60_05 = compute_binary_classification_metrics(
                y_val, p_val, threshold=0.50, sample_weight=sw_60
            )
            val_60_opt = compute_binary_classification_metrics(
                y_val, p_val, threshold=opt_thr, sample_weight=sw_60
            )

            bundle_payload = {
                "schema_version": "1.0",
                "model": fitted["model"],
                "preprocessor": fitted["preprocessor"],
                "feature_names": win_feats,
                "feature_dtypes": {col: "float64" for col in win_feats},
                "feature_set_name": win_profile,
                "candidate_id": win_cid,
                "positive_class_label": 1,
                "rain_threshold_mm": RAIN_THRESHOLD_MM,
                "history_window_days": HISTORY_WINDOW_DAYS,
                "require_full_24h": True,
                "threshold": opt_thr,
                "dataset_version": args.expected_dataset_version,
                "model_version": f"tv4_{win_cid}_v1",
                "train_row_count": int(len(win_sp["train"]["X"])),
                "train_key_sha256": str(win_sp["train_key_sha256"]),
                "cutoff_convention": "ending_at_valid_time_23h_local_Asia_Ho_Chi_Minh",
                "random_seed": RANDOM_SEED,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "library_versions": {
                    "pandas": pd.__version__,
                    "numpy": np.__version__,
                    "scikit-learn": sklearn.__version__,
                    "joblib": joblib.__version__,
                },
            }
            staged_bundle_path = stage_dir / _DEFAULT_BUNDLE_FILENAME
            bundle_info = save_model_bundle(
                bundle_payload, staged_bundle_path, compress=int(args.compress)
            )

            lock_id = (
                args.lock_id or f"lock-tv4-{win_cid}-{date.today().strftime('%Y%m%d')}-v1"
            )
            tr_dates = win_sp["train"]["meta"]["obs_date"]
            va_dates = win_sp["val"]["meta"]["obs_date"]
            lock_payload: dict[str, Any] = {
                "schema_version": "1.0",
                "lock_id": lock_id,
                "supersedes_lock_id": None,
                "dataset_version": args.expected_dataset_version,
                "model_version": bundle_payload["model_version"],
                "candidate_id": win_cid,
                "feature_set_name": win_profile,
                "feature_names_sha256": compute_feature_names_sha256(win_feats),
                "model_family": win_family,
                "hyperparams": win_hparams,
                "threshold": opt_thr,
                "train_row_count": int(len(win_sp["train"]["X"])),
                "train_key_sha256": str(win_sp["train_key_sha256"]),
                "train_period": f"{min(tr_dates).isoformat()}..{max(tr_dates).isoformat()}",
                "val_row_count": int(len(win_sp["val"]["X"])),
                "val_key_sha256": str(win_sp["val_key_sha256"]),
                "validation_period": f"{min(va_dates).isoformat()}..{max(va_dates).isoformat()}",
                "val_metrics": {
                    "pr_auc": float(val_m_05["pr_auc"]),
                    "roc_auc": float(val_m_05["roc_auc"]),
                    "brier_score": float(val_m_05["brier_score"]),
                    "accuracy_0_50": float(val_m_05["accuracy"]),
                    "precision_0_50": float(val_m_05["precision"]),
                    "recall_0_50": float(val_m_05["recall"]),
                    "f1_0_50": float(val_m_05["f1"]),
                    "opt_threshold": opt_thr,
                    "accuracy_opt": float(val_m_opt["accuracy"]),
                    "precision_opt": float(val_m_opt["precision"]),
                    "recall_opt": float(val_m_opt["recall"]),
                    "f1_opt": float(val_m_opt["f1"]),
                    "confusion_matrix_opt": val_m_opt["confusion_matrix"],
                    "val_60g_pr_auc": float(val_60_05["pr_auc"]),
                    "val_60g_roc_auc": float(val_60_05["roc_auc"]),
                    "val_60g_brier_score": float(val_60_05["brier_score"]),
                    "val_60g_f1_0_50": float(val_60_05["f1"]),
                    "val_60g_f1_opt": float(val_60_opt["f1"]),
                },
                "bundle_path_rel": _DEFAULT_BUNDLE_FILENAME,
                "bundle_sha256": bundle_info["sha256"],
                "bundle_size_bytes": int(bundle_info["size_bytes"]),
                "baselines_path_rel": _DEFAULT_BASELINES_FILENAME,
                "baselines_sha256": base_sha,
                "baselines_size_bytes": int(base_size),
                "random_seed": RANDOM_SEED,
                "locked_at_utc": datetime.now(timezone.utc).isoformat(),
                # Always write draft lock with strict False; human sign-off flips to True
                "approved_by_user": False,
            }
            staged_lock_path = stage_dir / _DEFAULT_LOCK_FILENAME
            lock_info = save_locked_selection(lock_payload, staged_lock_path)

            final_lock_path = out_dir / _DEFAULT_LOCK_FILENAME
            publish_plan: list[tuple[Path, Path]] = [
                (staged_feat_path, dev_feat_path),
                (staged_baselines_path, out_dir / _DEFAULT_BASELINES_FILENAME),
                (staged_comparison_path, out_dir / "validation_comparison.csv"),
                (staged_sweep_path, out_dir / "threshold_sweep_val.csv"),
                (staged_bundle_path, out_dir / _DEFAULT_BUNDLE_FILENAME),
                (staged_lock_path, final_lock_path),
            ]

            # Re-validate immediately before creating dirs and before every exclusive write.
            _revalidate()
            created_dirs: list[Path] = []
            published_files: list[Path] = []
            published_norms: set[Path] = set()
            try:
                created_dirs.extend(_mkdir_tracking_created(out_dir))
                created_dirs.extend(_mkdir_tracking_created(dev_feat_path.parent))
                for src_file, dst_file in publish_plan:
                    _revalidate(frozenset(published_norms))
                    _publish_new_file_exclusive(src_file, dst_file)
                    published_files.append(dst_file)
                    published_norms.add(_normalize_resolved_path(dst_file))
            except BaseException:
                # Roll back strictly files and empty dirs created by this Dev invocation.
                for own_file in reversed(published_files):
                    try:
                        own_file.unlink(missing_ok=True)
                    except OSError:
                        pass
                _cleanup_empty_created_dirs(created_dirs)
                raise

        return {
            "stage": "dev",
            "dataset_version": args.expected_dataset_version,
            "rows_loaded": int(len(df_raw)),
            "max_obs_date_loaded": max(df_raw["obs_date"]).isoformat(),
            "candidates_evaluated": int(len(df_all)),
            "selected_candidate_id": win_cid,
            "selected_threshold": opt_thr,
            "bundle_sha256": bundle_info["sha256"],
            "bundle_size_bytes": int(bundle_info["size_bytes"]),
            "baselines_sha256": base_sha,
            "lock_path": str(final_lock_path),
            "lock_sha256": lock_info["sha256"],
            "approved_by_user": False,
        }


def run_evaluate_test_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Execute official one-shot holdout evaluation or strictly read-only recovery.

    Registry (receipt_dir=None, allow_custom_receipt_dir=False) and official holdout
    window (OFFICIAL_HISTORY_START_DATE, OFFICIAL_TEST_START_DATE, OFFICIAL_TEST_END_DATE)
    are unconditionally hard-coded and cannot be overridden via CLI flags.
    """
    internal_mode = _normalize_mode_arg(args.mode)
    out_dir = Path(
        args.output_dir if args.output_dir is not None else DEFAULT_OUTPUT_DIR
    ).resolve()
    figures_resolved = Path(args.figures_dir).resolve()
    analysis_resolved = Path(args.analysis_dir).resolve()
    dataset_resolved = Path(args.dataset_path).resolve()
    # Strict read-only default for recover_completed; opt-in via --render-figures
    should_render = (
        (internal_mode == "evaluate" and not args.no_figures)
        or (internal_mode == "recover_completed" and args.render_figures)
    )
    if should_render:
        _validate_diagnostic_output_dirs(out_dir, figures_resolved, analysis_resolved)
    if internal_mode == "evaluate":
        registry_dir = Path(_artifacts_mod.DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR).resolve()
        if _paths_overlap(out_dir, registry_dir):
            raise ValueError(
                f"--output-dir ({out_dir}) overlaps receipt registry ({registry_dir})"
            )

    lock_path = Path(args.lock_file).resolve()
    bundle_path = (
        Path(args.bundle_file).resolve()
        if args.bundle_file is not None
        else lock_path.parent / _DEFAULT_BUNDLE_FILENAME
    )
    baselines_path = (
        Path(args.baselines_file).resolve()
        if args.baselines_file is not None
        else lock_path.parent / _DEFAULT_BASELINES_FILENAME
    )

    def _run_eval_and_optional_diag(
        preloaded_lock_bytes: tuple[bytes, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, list[str]]]:
        eval_res = run_holdout_evaluation(
            lock_path=lock_path,
            bundle_path=bundle_path,
            baselines_path=baselines_path,
            dataset_path=dataset_resolved,
            output_dir=out_dir,
            expected_dataset_version=args.expected_dataset_version,
            receipt_dir=None,
            allow_custom_receipt_dir=False,
            mode=internal_mode,
            history_start_date=OFFICIAL_HISTORY_START_DATE,
            test_start_date=OFFICIAL_TEST_START_DATE,
            test_end_date=OFFICIAL_TEST_END_DATE,
        )

        diag_res: dict[str, list[str]] = {"figures_written": [], "analysis_written": []}
        if should_render:
            if preloaded_lock_bytes is not None:
                lock_bytes, lock_sha_check = preloaded_lock_bytes
            else:
                lock_bytes, lock_sha_check, _ = _read_regular_file_bytes_with_sha256(
                    lock_path, "Lock file"
                )
            lock_val_metrics: dict[str, Any] | None = None
            if lock_sha_check == eval_res["lock_sha256"]:
                parsed_lock = _parse_json_object_bytes(lock_bytes, "Lock file")
                raw_vm = parsed_lock.get("val_metrics")
                if isinstance(raw_vm, dict):
                    lock_val_metrics = raw_vm
            diag_res = generate_holdout_diagnostics(
                published_output_dir=Path(eval_res["published_output_dir"]),
                bundle_path=bundle_path,
                figures_dir=figures_resolved,
                analysis_dir=analysis_resolved,
                expected_dataset_version=args.expected_dataset_version,
                lock_metrics_val=lock_val_metrics,
            )
        return eval_res, diag_res

    if internal_mode == "evaluate":
        extra_lease_dirs = (
            (figures_resolved, analysis_resolved) if should_render else ()
        )
        lock_raw, snap_lsha, snap_lsize, snap_lid = _read_lock_snapshot_once(lock_path)
        lock_snapshot = (lock_raw, snap_lsha, snap_lsize)
        with _acquire_stage_output_lease(
            stage="evaluate-test",
            output_dir=out_dir,
            extra_dirs=extra_lease_dirs,
            lock_id=snap_lid,
            lock_sha256=snap_lsha,
        ) as cli_lease_path:
            with _handoff_output_lease(
                cli_lease_path, out_dir, lock_path, lock_snapshot=lock_snapshot
            ):
                result, diag = _run_eval_and_optional_diag(
                    preloaded_lock_bytes=(lock_raw, snap_lsha)
                )
    else:
        # Keep recover_completed strictly read-only with zero output-lease writes
        result, diag = _run_eval_and_optional_diag()

    m = result["metrics"]
    return {
        "stage": "evaluate-test",
        "mode": internal_mode,
        "status": result["status"],
        "loader_called": bool(result["loader_called"]),
        "lock_id": result["lock_id"],
        "lock_sha256": result["lock_sha256"],
        "receipt_path": str(result["receipt_path"]),
        "published_output_dir": str(result["published_output_dir"]),
        "eval_window": {k: v.isoformat() for k, v in result["eval_window"].items()},
        "artifact_count": int(len(result["artifact_checksums"])),
        "artifact_checksums": dict(result["artifact_checksums"]),
        "headline_metrics": {
            "test_period": m.get("test_period"),
            "n_samples_test": m.get("n_samples_test"),
            "positive_rate_test": m.get("positive_rate_test"),
            "threshold": m.get("threshold"),
            "pr_auc": m.get("pr_auc"),
            "roc_auc": m.get("roc_auc"),
            "f1": m.get("f1"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "accuracy": m.get("accuracy"),
            "brier_score": m.get("brier_score"),
        },
        "figures_dir": str(figures_resolved) if should_render else None,
        "figures_written": diag["figures_written"],
        "analysis_dir": str(analysis_resolved) if should_render else None,
        "analysis_written": diag["analysis_written"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI main entry point."""
    args = parse_args(argv)
    if args.stage == "dev":
        summary = run_dev_stage(args)
    else:
        summary = run_evaluate_test_stage(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
