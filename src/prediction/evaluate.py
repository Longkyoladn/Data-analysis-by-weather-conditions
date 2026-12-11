"""Binary classification metrics, threshold sweeping, and selection helpers for TV4."""

from __future__ import annotations

import io
import math
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.prediction.config import (
    AP_TOL,
    DUPLICATE_GRID_PAIRS,
    F1_TOL,
    HISTORY_WINDOW_DAYS,
    MODEL_FAMILIES,
    OFFICIAL_FEATURE_SETS,
    RAIN_THRESHOLD_MM,
    ROC_TOL,
    THRESHOLD_GRID,
)
from src.prediction.splits import _validate_hex64

_DUPLICATE_GRID_CITIES: frozenset[str] = frozenset(
    city for pair in DUPLICATE_GRID_PAIRS for city in pair
)
_DUPLICATE_GRID_SECOND_CITIES: frozenset[str] = frozenset(
    sorted(pair)[1] for pair in DUPLICATE_GRID_PAIRS
)
_FEATURE_SET_RANK: dict[str, int] = {
    "core": 0,
    "extended": 1,
}
_MODEL_FAMILY_RANK: dict[str, int] = {
    "logistic_regression": 0,
    "decision_tree": 1,
    "random_forest": 2,
}
_TIE_BREAK_KEY_NAMES: tuple[str, ...] = (
    "feature_set_rank",
    "model_family_rank",
    "val_pr_auc",
    "val_roc_auc",
    "val_brier_score",
    "complexity_key",
    "class_weight_rank",
    "candidate_id",
)

_MONTH_TO_SEASON: dict[int, str] = {
    12: "DJF",
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
}


def validate_real_scalar(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Validate that a scalar is a finite real number (strictly rejecting bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"'{name}' must be a finite real number (not bool), "
            f"got {type(value).__name__}: {value!r}"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' must be finite, got {value!r}")
    if fval == 0.0:
        fval = 0.0  # Normalize -0.0 -> 0.0
    if min_val is not None:
        if (min_inclusive and fval < min_val) or (not min_inclusive and fval <= min_val):
            op = ">=" if min_inclusive else ">"
            raise ValueError(f"'{name}' must be {op} {min_val}, got {fval!r}")
    if max_val is not None:
        if (max_inclusive and fval > max_val) or (not max_inclusive and fval >= max_val):
            op = "<=" if max_inclusive else "<"
            raise ValueError(f"'{name}' must be {op} {max_val}, got {fval!r}")
    return fval


def validate_strict_binary_labels(
    values: pd.Series | np.ndarray | Sequence[Any], name: str = "y_true"
) -> np.ndarray:
    """Validate strictly binary {0, 1} labels without truncating floats or accepting bools."""
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if len(series) == 0:
        raise ValueError(f"'{name}' cannot be empty")
    if series.isna().any():
        raise ValueError(f"'{name}' contains {int(series.isna().sum())} missing value(s)")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"'{name}' must contain binary integer {{0, 1}}, not bool")
    if pd.api.types.is_integer_dtype(series.dtype):
        raw_ints = series.to_numpy(copy=False)
        if not bool(((raw_ints == 0) | (raw_ints == 1)).all()):
            raise ValueError(f"'{name}' contains values outside {{0, 1}}")
        return raw_ints.astype(np.int8)
    if pd.api.types.is_float_dtype(series.dtype):
        raw_floats = series.to_numpy(dtype=np.float64, copy=False)
        if not bool(np.isfinite(raw_floats).all()) or not bool(
            ((raw_floats == 0.0) | (raw_floats == 1.0)).all()
        ):
            raise ValueError(
                f"'{name}' contains non-binary or fractional values; expected {{0, 1}}"
            )
        return raw_floats.astype(np.int8)
    if series.dtype == "object":
        parsed: list[int] = []
        for val in series.tolist():
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(
                    f"'{name}' contains boolean value {val!r}; expected {{0, 1}}"
                )
            if isinstance(val, (int, np.integer)):
                iv = int(val)
                if iv not in (0, 1):
                    raise ValueError(f"'{name}' contains value {val!r} outside {{0, 1}}")
                parsed.append(iv)
            elif isinstance(val, (float, np.floating)):
                fv = float(val)
                if not math.isfinite(fv) or fv not in (0.0, 1.0):
                    raise ValueError(
                        f"'{name}' contains non-binary/fractional value {val!r}"
                    )
                parsed.append(int(fv))
            else:
                raise ValueError(
                    f"'{name}' contains unsupported value {val!r} of type "
                    f"{type(val).__name__}"
                )
        return np.asarray(parsed, dtype=np.int8)
    raise ValueError(f"'{name}' has invalid dtype {series.dtype}; expected {{0, 1}}")


def _check_series_index_alignment(
    ref_index: pd.Index, ref_name: str, other: Any, other_name: str
) -> None:
    """Reject a pandas.Series whose index does not exactly match ref_index."""
    if not isinstance(other, pd.Series):
        return
    if len(other) != len(ref_index):
        raise ValueError(
            f"Length mismatch between '{ref_name}' ({len(ref_index)}) "
            f"and '{other_name}' ({len(other)})"
        )
    if not ref_index.is_unique:
        raise ValueError(
            f"Index of '{ref_name}' must be unique when aligning with "
            f"pandas.Series '{other_name}'"
        )
    if not other.index.equals(ref_index):
        raise ValueError(
            f"Index mismatch between '{ref_name}' and '{other_name}'; "
            "align indices explicitly before passing pandas.Series inputs"
        )


def _validate_real_series_in_range(
    series: pd.Series,
    col_name: str,
    *,
    min_val: float,
    max_val: float,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> np.ndarray:
    """Validate every value in a Series is finite real (no bool/complex) inside bounds."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains null/NaN values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column '{col_name}' must be a finite real numeric series, not bool")
    if pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(
            f"Column '{col_name}' must contain real numbers, not complex dtype {series.dtype}"
        )
    if series.dtype == "object":
        out = [
            validate_real_scalar(
                v,
                col_name,
                min_val=min_val,
                max_val=max_val,
                min_inclusive=min_inclusive,
                max_inclusive=max_inclusive,
            )
            for v in series.tolist()
        ]
        return np.asarray(out, dtype=np.float64)
    if not (
        pd.api.types.is_integer_dtype(series.dtype)
        or pd.api.types.is_float_dtype(series.dtype)
    ):
        raise ValueError(
            f"Column '{col_name}' must have real integer/float dtype, got {series.dtype}"
        )
    arr = series.to_numpy(dtype=np.float64, copy=True)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"Column '{col_name}' contains NaN or infinite values")
    arr[arr == 0.0] = 0.0
    low_bad = (arr < min_val) if min_inclusive else (arr <= min_val)
    high_bad = (arr > max_val) if max_inclusive else (arr >= max_val)
    if bool((low_bad | high_bad).any()):
        l_br = "[" if min_inclusive else "("
        r_br = "]" if max_inclusive else ")"
        raise ValueError(
            f"Column '{col_name}' contains values outside {l_br}{min_val}, {max_val}{r_br}"
        )
    return arr


def within_tol(score: float, best_score: float, tol: float) -> bool:
    """Check whether score is inside the max-anchored tolerance pool (D-012 r08).

    - tol == 0.0: exact maximum match (score == best_score), always non-empty.
    - tol > 0.0: strict '<' using Decimal(str(float(...))) shortest decimal representation
      to avoid binary64 artifacts such as 0.602 - 0.600 = 0.0019999999999998908.
    """
    s = 0.0 if score == 0.0 else float(score)
    b = 0.0 if best_score == 0.0 else float(best_score)
    t = 0.0 if tol == 0.0 else float(tol)
    if t == 0.0:
        return s == b
    return (Decimal(str(b)) - Decimal(str(s))) < Decimal(str(t))


def assign_meteorological_season(target_dates: Iterable[date]) -> list[str]:
    """Map target_date (t+1) values to meteorological seasons (DJF/MAM/JJA/SON)."""
    return [_MONTH_TO_SEASON[d.month] for d in target_dates]


def compute_60_grid_sample_weights(city_ids: Iterable[str]) -> np.ndarray:
    """Assign weight 0.5 to each city in the 3 duplicate ERA5 grid pairs, 1.0 elsewhere."""
    return np.fromiter(
        (0.5 if cid in _DUPLICATE_GRID_CITIES else 1.0 for cid in city_ids),
        dtype=np.float64,
    )


def compute_binary_classification_metrics(
    y_true: pd.Series | np.ndarray | Sequence[Any],
    y_prob: pd.Series | np.ndarray | Sequence[Any],
    *,
    threshold: float = 0.50,
    y_pred_override: pd.Series | np.ndarray | Sequence[Any] | None = None,
    sample_weight: pd.Series | np.ndarray | Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute official TV4 binary classification metrics (D-012 / RESEARCH.md §5.1).

    Returns pr_auc=None and roc_auc=None with status='single_class' if y_true has < 2
    distinct classes.
    """
    thr = validate_real_scalar(
        threshold, "threshold", min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False
    )
    series_inputs = [
        (lbl, obj)
        for lbl, obj in (
            ("y_true", y_true),
            ("y_prob", y_prob),
            ("y_pred_override", y_pred_override),
            ("sample_weight", sample_weight),
        )
        if isinstance(obj, pd.Series)
    ]
    if len(series_inputs) > 1:
        ref_name, ref_series = series_inputs[0]
        for other_name, other_series in series_inputs[1:]:
            _check_series_index_alignment(ref_series.index, ref_name, other_series, other_name)
    yt = validate_strict_binary_labels(y_true, "y_true")
    prob_s = y_prob if isinstance(y_prob, pd.Series) else pd.Series(y_prob)
    if len(prob_s) != len(yt):
        raise ValueError(
            f"Length mismatch: y_true ({len(yt)}) vs y_prob ({len(prob_s)})"
        )
    yp = _validate_real_series_in_range(
        prob_s, "y_prob", min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=True
    )

    if y_pred_override is not None:
        yhat = validate_strict_binary_labels(y_pred_override, "y_pred_override")
        if len(yhat) != len(yt):
            raise ValueError(
                f"Length mismatch: y_true ({len(yt)}) vs y_pred_override ({len(yhat)})"
            )
    else:
        yhat = (yp >= thr).astype(np.int8)

    sw: np.ndarray | None = None
    if sample_weight is not None:
        sw_s = sample_weight if isinstance(sample_weight, pd.Series) else pd.Series(sample_weight)
        if len(sw_s) != len(yt):
            raise ValueError(
                f"Length mismatch: y_true ({len(yt)}) vs sample_weight ({len(sw_s)})"
            )
        sw = _validate_real_series_in_range(
            sw_s, "sample_weight", min_val=0.0, max_val=float("inf"), min_inclusive=True, max_inclusive=False
        )
        if float(sw.sum()) <= 0.0:
            raise ValueError("sample_weight sum must be > 0")

    active_y = yt if sw is None else yt[sw > 0.0]
    unique_classes = np.unique(active_y)
    if len(unique_classes) < 2:
        pr_auc: float | None = None
        roc_auc: float | None = None
        status = "single_class"
    else:
        pr_auc = float(average_precision_score(yt, yp, sample_weight=sw))
        roc_auc = float(roc_auc_score(yt, yp, sample_weight=sw))
        status = "ok"

    cm = confusion_matrix(yt, yhat, labels=[0, 1], sample_weight=sw)
    tn, fp, fn, tp = cm.ravel()
    if sw is None:
        cm_dict = {"labels": [0, 1], "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        n_pos: int | float = int(yt.sum())
        pos_rate = float(yt.mean())
        eff_n: int | float = int(len(yt))
    else:
        cm_dict = {"labels": [0, 1], "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp)}
        n_pos = float(np.sum(sw * yt))
        eff_n = float(sw.sum())
        pos_rate = float(n_pos / eff_n)

    return {
        "status": status,
        "n_samples": int(len(yt)),
        "effective_n_samples": eff_n,
        "n_positive": n_pos,
        "positive_rate": pos_rate,
        "threshold": thr,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "accuracy": float(accuracy_score(yt, yhat, sample_weight=sw)),
        "precision": float(precision_score(yt, yhat, zero_division=0, sample_weight=sw)),
        "recall": float(recall_score(yt, yhat, zero_division=0, sample_weight=sw)),
        "f1": float(f1_score(yt, yhat, zero_division=0, sample_weight=sw)),
        "brier_score": float(brier_score_loss(yt, yp, sample_weight=sw)),
        "confusion_matrix": cm_dict,
    }


def build_threshold_sweep(
    y_true: pd.Series | np.ndarray | Sequence[Any],
    y_prob: pd.Series | np.ndarray | Sequence[Any],
    thresholds: Sequence[float] = THRESHOLD_GRID,
) -> pd.DataFrame:
    """Evaluate precision, recall, F1, and accuracy across the fixed threshold grid."""
    if isinstance(y_true, pd.Series) and isinstance(y_prob, pd.Series):
        _check_series_index_alignment(y_true.index, "y_true", y_prob, "y_prob")
    yt = validate_strict_binary_labels(y_true, "y_true")
    prob_s = y_prob if isinstance(y_prob, pd.Series) else pd.Series(y_prob)
    if len(prob_s) != len(yt):
        raise ValueError(
            f"Length mismatch: y_true ({len(yt)}) vs y_prob ({len(prob_s)})"
        )
    yp = _validate_real_series_in_range(
        prob_s, "y_prob", min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=True
    )
    if len(thresholds) == 0:
        raise ValueError("thresholds cannot be empty")

    rows: list[dict[str, float]] = []
    pos_total = int(yt.sum())
    n_total = len(yt)
    for raw_t in thresholds:
        thr = validate_real_scalar(
            raw_t, "threshold", min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False
        )
        yhat = yp >= thr
        tp = int(np.sum(yhat & (yt == 1)))
        pred_pos = int(np.sum(yhat))
        tn = int(np.sum((~yhat) & (yt == 0)))
        precision = (tp / pred_pos) if pred_pos > 0 else 0.0
        recall = (tp / pos_total) if pos_total > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / n_total
        rows.append(
            {
                "threshold": thr,
                "f1": float(f1),
                "recall": float(recall),
                "precision": float(precision),
                "accuracy": float(accuracy),
            }
        )
    return pd.DataFrame(rows)


def select_best_threshold(
    df_sweep: pd.DataFrame,
    f1_tol: float = F1_TOL,
) -> dict[str, Any]:
    """Select the unique winning threshold using max-anchored D-012 tie breaking.

    Pool rule: within_tol(f1, best_f1, f1_tol) ('<' via Decimal when f1_tol > 0,
    exact '==' when f1_tol == 0.0). Tie break: (-round(recall, 12),
    round(abs(threshold - 0.50), 12), threshold).
    """
    if not isinstance(df_sweep, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df_sweep).__name__}")
    if len(df_sweep) == 0:
        raise ValueError("df_sweep cannot be empty")
    if len(df_sweep.columns) != len(set(df_sweep.columns)):
        raise ValueError("df_sweep contains duplicate column names")

    tol = validate_real_scalar(f1_tol, "f1_tol", min_val=0.0, min_inclusive=True)
    required = ("threshold", "f1", "recall", "precision")
    missing = [c for c in required if c not in df_sweep.columns]
    if missing:
        raise ValueError(f"df_sweep missing required column(s): {missing}")

    thr_arr = _validate_real_series_in_range(
        df_sweep["threshold"],
        "threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    if len(np.unique(thr_arr)) != len(thr_arr):
        raise ValueError("df_sweep contains duplicate threshold values")

    f1_arr = _validate_real_series_in_range(
        df_sweep["f1"], "f1", min_val=0.0, max_val=1.0
    )
    rec_arr = _validate_real_series_in_range(
        df_sweep["recall"], "recall", min_val=0.0, max_val=1.0
    )
    prec_arr = _validate_real_series_in_range(
        df_sweep["precision"], "precision", min_val=0.0, max_val=1.0
    )

    best_f1 = float(np.max(f1_arr))
    pool_indices = [
        idx for idx in range(len(df_sweep)) if within_tol(float(f1_arr[idx]), best_f1, tol)
    ]
    if not pool_indices:
        raise ValueError("Internal error: empty threshold tolerance pool")

    winner_idx = min(
        pool_indices,
        key=lambda i: (
            -round(float(rec_arr[i]), 12),
            round(abs(float(thr_arr[i]) - 0.50), 12),
            float(thr_arr[i]),
        ),
    )
    return {
        "threshold": float(thr_arr[winner_idx]),
        "f1": float(f1_arr[winner_idx]),
        "recall": float(rec_arr[winner_idx]),
        "precision": float(prec_arr[winner_idx]),
        "pool_count": len(pool_indices),
        "best_f1": best_f1,
        "f1_tol": tol,
    }


def _validate_positive_int_cell(value: Any, name: str, row_pos: int) -> int:
    """Validate a positive integer cell (accepting exact integral floats from mixed CSVs)."""
    if value is None or value is pd.NA:
        raise ValueError(f"Column '{name}' missing value at row {row_pos}")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Column '{name}' must be a positive int (not bool) at row {row_pos}")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"Column '{name}' cannot be complex at row {row_pos}")
    if isinstance(value, (int, np.integer)):
        iv = int(value)
    elif isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(
                f"Column '{name}' must be an exact positive integer at row {row_pos}, got {value!r}"
            )
        iv = int(fv)
    else:
        raise ValueError(
            f"Column '{name}' must be a positive integer at row {row_pos}, "
            f"got {type(value).__name__}: {value!r}"
        )
    if iv < 1:
        raise ValueError(f"Column '{name}' must be >= 1 at row {row_pos}, got {iv}")
    return iv


def _validate_uniform_positive_int_column(series: pd.Series, col_name: str) -> int:
    """Validate a strict positive integer column has uniform value across all rows."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains null/NaN values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column '{col_name}' must contain positive integers, not bool")
    if pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(f"Column '{col_name}' must contain positive integers, not complex")
    parsed: list[int] = []
    for idx, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise ValueError(
                f"Column '{col_name}' must contain strict positive int at row {idx}, got {val!r}"
            )
        iv = int(val)
        if iv < 1:
            raise ValueError(f"Column '{col_name}' must be >= 1 at row {idx}, got {iv}")
        parsed.append(iv)
    unique_vals = set(parsed)
    if len(unique_vals) != 1:
        raise ValueError(
            f"Column '{col_name}' must be uniform across all candidates, found {sorted(unique_vals)}"
        )
    return parsed[0]


def _validate_uniform_hex64_column(series: pd.Series, col_name: str) -> str:
    """Validate a cohort SHA-256 column is non-null lowercase 64-hex and uniform."""
    if series.isna().any():
        raise ValueError(f"Column '{col_name}' contains null/missing cohort hash values")
    if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_numeric_dtype(series.dtype):
        raise ValueError(f"Column '{col_name}' must contain 64-char lowercase hex strings")
    hashes = [_validate_hex64(val, col_name) for val in series.tolist()]
    unique_hashes = set(hashes)
    if len(unique_hashes) != 1:
        raise ValueError(
            f"Column '{col_name}' mismatch across candidate rows "
            f"({len(unique_hashes)} distinct hashes)"
        )
    return hashes[0]


def select_best_candidate(
    df_candidates: pd.DataFrame,
    ap_tol: float = AP_TOL,
    roc_tol: float = ROC_TOL,
    require_cohort_hashes: bool = True,
) -> dict[str, Any]:
    """Select the unique order-independent winning candidate under D-012.

    Step 1: max-anchored PR-AUC pool via within_tol(score, best_ap, ap_tol).
    Step 2: max-anchored ROC-AUC pool within pool_1 via within_tol(score, best_roc, roc_tol).
    Step 3: deterministic 8-key lexicographic minimum on pool_2 ending in candidate_id.

    Official paths keep require_cohort_hashes=True (fail-closed if either
    train_key_sha256 or val_key_sha256 is missing). Whenever either hash column is
    present, strict lowercase 64-hex format and uniformity across all rows are always
    enforced regardless of require_cohort_hashes.
    """
    if not isinstance(df_candidates, pd.DataFrame):
        raise ValueError(f"Expected pandas.DataFrame, got {type(df_candidates).__name__}")
    if len(df_candidates) == 0:
        raise ValueError("df_candidates cannot be empty")
    if len(df_candidates.columns) != len(set(df_candidates.columns)):
        raise ValueError("df_candidates contains duplicate column names")

    ap_t = validate_real_scalar(ap_tol, "ap_tol", min_val=0.0, min_inclusive=True)
    roc_t = validate_real_scalar(roc_tol, "roc_tol", min_val=0.0, min_inclusive=True)
    if not isinstance(require_cohort_hashes, bool):
        raise ValueError(
            "Parameter 'require_cohort_hashes' must be a strict bool, "
            f"got {type(require_cohort_hashes).__name__}: {require_cohort_hashes!r}"
        )

    required_cols = (
        "candidate_id",
        "feature_set_name",
        "model_family",
        "class_weight",
        "val_pr_auc",
        "val_roc_auc",
        "val_brier_score",
    )
    missing = [c for c in required_cols if c not in df_candidates.columns]
    if missing:
        raise ValueError(f"df_candidates missing required column(s): {missing}")

    if require_cohort_hashes:
        missing_hashes = [
            c for c in ("train_key_sha256", "val_key_sha256") if c not in df_candidates.columns
        ]
        if missing_hashes:
            raise ValueError(
                f"Official selection requires cohort hash column(s): {missing_hashes}"
            )

    train_key_sha: str | None = None
    if "train_key_sha256" in df_candidates.columns:
        train_key_sha = _validate_uniform_hex64_column(
            df_candidates["train_key_sha256"], "train_key_sha256"
        )
    val_key_sha: str | None = None
    if "val_key_sha256" in df_candidates.columns:
        val_key_sha = _validate_uniform_hex64_column(
            df_candidates["val_key_sha256"], "val_key_sha256"
        )

    train_row_count: int | None = None
    if "train_row_count" in df_candidates.columns:
        train_row_count = _validate_uniform_positive_int_column(
            df_candidates["train_row_count"], "train_row_count"
        )
    val_row_count: int | None = None
    if "val_row_count" in df_candidates.columns:
        val_row_count = _validate_uniform_positive_int_column(
            df_candidates["val_row_count"], "val_row_count"
        )

    dataset_version_val: str | None = None
    if "dataset_version" in df_candidates.columns:
        dv_s = df_candidates["dataset_version"]
        if dv_s.isna().any():
            raise ValueError("Column 'dataset_version' contains null values")
        dv_vals = dv_s.tolist()
        for idx, v in enumerate(dv_vals):
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"Invalid dataset_version at row {idx}: {v!r}")
        if len(set(dv_vals)) != 1:
            raise ValueError("Column 'dataset_version' must be uniform across all candidates")
        dataset_version_val = dv_vals[0]

    baselines_sha_val: str | None = None
    if "baselines_sha256" in df_candidates.columns:
        bs_s = df_candidates["baselines_sha256"]
        bs_vals = bs_s.tolist()
        normalized_bs: list[str] = []
        for idx, v in enumerate(bs_vals):
            if v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                normalized_bs.append("")
            elif isinstance(v, str):
                if v == "":
                    normalized_bs.append("")
                else:
                    normalized_bs.append(_validate_hex64(v, "baselines_sha256"))
            else:
                raise ValueError(f"Invalid baselines_sha256 at row {idx}: {v!r}")
        if len(set(normalized_bs)) != 1:
            raise ValueError("Column 'baselines_sha256' must be uniform across all candidates")
        baselines_sha_val = normalized_bs[0] or None

    ap_arr = _validate_real_series_in_range(
        df_candidates["val_pr_auc"], "val_pr_auc", min_val=0.0, max_val=1.0
    )
    roc_arr = _validate_real_series_in_range(
        df_candidates["val_roc_auc"], "val_roc_auc", min_val=0.0, max_val=1.0
    )
    brier_arr = _validate_real_series_in_range(
        df_candidates["val_brier_score"], "val_brier_score", min_val=0.0, max_val=1.0
    )

    for opt_num in ("C", "max_depth", "min_samples_leaf", "n_estimators"):
        if opt_num in df_candidates.columns:
            dt = df_candidates[opt_num].dtype
            if pd.api.types.is_complex_dtype(dt):
                raise ValueError(f"Column '{opt_num}' cannot have complex dtype {dt}")
            if pd.api.types.is_bool_dtype(dt):
                raise ValueError(f"Column '{opt_num}' cannot have boolean dtype")

    n_rows = len(df_candidates)
    cid_raw = df_candidates["candidate_id"].tolist()
    fs_raw = df_candidates["feature_set_name"].tolist()
    fam_raw = df_candidates["model_family"].tolist()
    cw_raw = df_candidates["class_weight"].tolist()

    if pd.api.types.is_bool_dtype(df_candidates["class_weight"].dtype) or (
        pd.api.types.is_numeric_dtype(df_candidates["class_weight"].dtype)
    ):
        raise ValueError("Column 'class_weight' must contain 'none'/None or 'balanced'")

    has_c = "C" in df_candidates.columns
    has_md = "max_depth" in df_candidates.columns
    has_msl = "min_samples_leaf" in df_candidates.columns
    has_ne = "n_estimators" in df_candidates.columns
    c_vals = df_candidates["C"].tolist() if has_c else None
    md_vals = df_candidates["max_depth"].tolist() if has_md else None
    msl_vals = df_candidates["min_samples_leaf"].tolist() if has_msl else None
    ne_vals = df_candidates["n_estimators"].tolist() if has_ne else None

    if "feature_count" in df_candidates.columns:
        for i, fc in enumerate(df_candidates["feature_count"].tolist()):
            _validate_positive_int_cell(fc, "feature_count", i)

    cand_ids: list[str] = []
    seen_cids: set[str] = set()
    feat_sets: list[str] = []
    families: list[str] = []
    cw_labels: list[str] = []
    tie_keys: list[tuple[Any, ...]] = []

    for i in range(n_rows):
        cid = cid_raw[i]
        if not isinstance(cid, str) or not cid.strip() or not cid.isascii():
            raise ValueError(
                f"Column 'candidate_id' must be a non-empty ASCII string at row {i}, got {cid!r}"
            )
        if cid in seen_cids:
            raise ValueError(f"Duplicate candidate_id {cid!r}")
        seen_cids.add(cid)
        cand_ids.append(cid)

        fs = fs_raw[i]
        if not isinstance(fs, str) or fs not in OFFICIAL_FEATURE_SETS:
            raise ValueError(
                f"Invalid feature_set_name {fs!r} at row {i}; "
                f"expected one of {sorted(OFFICIAL_FEATURE_SETS)}"
            )
        feat_sets.append(fs)

        fam = fam_raw[i]
        if not isinstance(fam, str) or fam not in MODEL_FAMILIES:
            raise ValueError(
                f"Invalid model_family {fam!r} at row {i}; expected one of {MODEL_FAMILIES}"
            )
        families.append(fam)

        cw = cw_raw[i]
        if cw is None or (isinstance(cw, str) and cw == "none"):
            cw_rank = 0
            cw_lbl = "none"
        elif isinstance(cw, str) and cw == "balanced":
            cw_rank = 1
            cw_lbl = "balanced"
        else:
            raise ValueError(
                f"Invalid class_weight {cw!r} at row {i}; expected 'none', None, or 'balanced'"
            )
        cw_labels.append(cw_lbl)

        if fam == "logistic_regression":
            if not has_c or c_vals is None:
                raise ValueError("Missing required complexity column 'C' for logistic_regression")
            c_num = validate_real_scalar(c_vals[i], "C", min_val=0.0, min_inclusive=False)
            complexity_key: tuple[Any, ...] = (c_num,)
        elif fam == "decision_tree":
            if not has_md or not has_msl or md_vals is None or msl_vals is None:
                raise ValueError(
                    "Missing required complexity columns ('max_depth', 'min_samples_leaf') "
                    "for decision_tree"
                )
            md_num = _validate_positive_int_cell(md_vals[i], "max_depth", i)
            msl_num = _validate_positive_int_cell(msl_vals[i], "min_samples_leaf", i)
            complexity_key = (md_num, -msl_num)
        else:  # random_forest
            if (
                not has_md
                or not has_msl
                or not has_ne
                or md_vals is None
                or msl_vals is None
                or ne_vals is None
            ):
                raise ValueError(
                    "Missing required complexity columns "
                    "('max_depth', 'min_samples_leaf', 'n_estimators') for random_forest"
                )
            md_num = _validate_positive_int_cell(md_vals[i], "max_depth", i)
            msl_num = _validate_positive_int_cell(msl_vals[i], "min_samples_leaf", i)
            ne_num = _validate_positive_int_cell(ne_vals[i], "n_estimators", i)
            complexity_key = (md_num, -msl_num, ne_num)

        tie_keys.append(
            (
                _FEATURE_SET_RANK[fs],
                _MODEL_FAMILY_RANK[fam],
                -round(float(ap_arr[i]), 12),
                -round(float(roc_arr[i]), 12),
                round(float(brier_arr[i]), 12),
                complexity_key,
                cw_rank,
                cid,
            )
        )

    best_ap = float(np.max(ap_arr))
    pool_1 = [i for i in range(n_rows) if within_tol(float(ap_arr[i]), best_ap, ap_t)]
    if not pool_1:
        raise ValueError("Internal error: empty PR-AUC tolerance pool")

    best_roc = max(float(roc_arr[i]) for i in pool_1)
    pool_2 = [i for i in pool_1 if within_tol(float(roc_arr[i]), best_roc, roc_t)]
    if not pool_2:
        raise ValueError("Internal error: empty ROC-AUC tolerance pool")

    winner_idx = min(pool_2, key=lambda idx: tie_keys[idx])

    if len(pool_1) == 1:
        tie_break_reason = "unique_pool_1_pr_auc"
    elif len(pool_2) == 1:
        tie_break_reason = "unique_pool_2_roc_auc"
    else:
        remaining = list(pool_2)
        decided_by = "candidate_id"
        for k_pos, k_name in enumerate(_TIE_BREAK_KEY_NAMES):
            best_part = min(tie_keys[idx][k_pos] for idx in remaining)
            remaining = [idx for idx in remaining if tie_keys[idx][k_pos] == best_part]
            if len(remaining) == 1:
                decided_by = k_name
                break
        tie_break_reason = f"pool_2_tie_break:{decided_by}"

    result: dict[str, Any] = {
        "candidate_id": cand_ids[winner_idx],
        "feature_set_name": feat_sets[winner_idx],
        "model_family": families[winner_idx],
        "class_weight": cw_labels[winner_idx],
        "val_pr_auc": float(ap_arr[winner_idx]),
        "val_roc_auc": float(roc_arr[winner_idx]),
        "val_brier_score": float(brier_arr[winner_idx]),
        "pool_1_count": len(pool_1),
        "pool_2_count": len(pool_2),
        "pool_1_candidate_ids": sorted(cand_ids[i] for i in pool_1),
        "pool_2_candidate_ids": sorted(cand_ids[i] for i in pool_2),
        "best_pr_auc": best_ap,
        "best_pool_1_roc_auc": best_roc,
        "ap_tol": ap_t,
        "roc_tol": roc_t,
        "tie_break_reason": tie_break_reason,
        "train_key_sha256": train_key_sha,
        "val_key_sha256": val_key_sha,
        "train_row_count": train_row_count,
        "val_row_count": val_row_count,
        "dataset_version": dataset_version_val,
        "baselines_sha256": baselines_sha_val,
    }
    win_row = df_candidates.iloc[winner_idx]
    for opt_col in (
        "feature_count",
        "feature_names_sha256",
        "hyperparams_json",
        "val_opt_threshold",
        "val_opt_f1",
        "val_opt_precision",
        "val_opt_recall",
        "val_opt_accuracy",
        "val_accuracy_0_50",
        "val_precision_0_50",
        "val_recall_0_50",
        "val_f1_0_50",
        "val_60g_pr_auc",
        "val_60g_roc_auc",
        "val_60g_brier_score",
        "val_60g_f1_0_50",
    ):
        if opt_col in df_candidates.columns:
            raw_v = win_row[opt_col]
            if raw_v is not None and raw_v is not pd.NA and not (
                isinstance(raw_v, float) and math.isnan(raw_v)
            ):
                if isinstance(raw_v, np.integer):
                    result[opt_col] = int(raw_v)
                elif isinstance(raw_v, np.floating):
                    result[opt_col] = float(raw_v)
                else:
                    result[opt_col] = raw_v
    return result


def _flatten_metrics_row(prefix: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Flatten compute_binary_classification_metrics output into a CSV-friendly dict."""
    cm = metrics["confusion_matrix"]
    return {
        **prefix,
        "status": metrics["status"],
        "n_samples": metrics["n_samples"],
        "effective_n_samples": metrics["effective_n_samples"],
        "n_positive": metrics["n_positive"],
        "positive_rate": metrics["positive_rate"],
        "threshold": metrics["threshold"],
        "pr_auc": np.nan if metrics["pr_auc"] is None else metrics["pr_auc"],
        "roc_auc": np.nan if metrics["roc_auc"] is None else metrics["roc_auc"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "brier_score": metrics["brier_score"],
        "tn": cm["tn"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tp": cm["tp"],
    }


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> Path:
    """Serialize DataFrame to Parquet in memory and write atomically."""
    from src.prediction.models import _atomic_write_bytes

    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return _atomic_write_bytes(path, buf.getvalue())


def evaluate_holdout_snapshot(
    auth_ctx: dict[str, Any],
    df_holdout: pd.DataFrame,
    output_dir: Path,
    *,
    expected_cities: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a locked model and frozen baselines on an authorized holdout snapshot.

    Uses auth_ctx['eval_window'] strictly to forward test_start_date and test_end_date
    into assign_strict_splits(..., stage='test'), never refits baselines or models, and
    atomically writes official breakdown CSVs, predictions Parquet, inference last-day
    features Parquet, and metrics.json inside output_dir.

    The default cohort is the canonical locations.csv, never the cities inferred
    from the snapshot. expected_cities is injectable for small synthetic tests.
    """
    from src.prediction.artifacts import predict_rain
    from src.prediction.config import load_expected_cities
    from src.prediction.data_loader import normalize_obs_date_column, validate_input_continuity
    from src.prediction.features import build_prediction_features
    from src.prediction.labeling import build_strict_next_day_label
    from src.prediction.models import (
        _atomic_write_csv,
        _atomic_write_json,
        score_baselines,
    )
    from src.prediction.splits import assign_strict_splits

    if not isinstance(auth_ctx, dict):
        raise ValueError("auth_ctx must be a dict produced by authorize_holdout_test_evaluation")
    for req in (
        "bundle",
        "baselines",
        "lock",
        "eval_window",
        "dataset_version",
        "bundle_sha256",
        "baselines_sha256",
    ):
        if req not in auth_ctx:
            raise ValueError(f"auth_ctx missing required key '{req}'")
    if not isinstance(df_holdout, pd.DataFrame) or len(df_holdout) == 0:
        raise ValueError("df_holdout must be a non-empty pandas.DataFrame")

    eval_window = auth_ctx["eval_window"]
    if not isinstance(eval_window, dict):
        raise ValueError("auth_ctx['eval_window'] must be a dict")
    history_start = eval_window.get("history_start_date")
    test_start = eval_window.get("test_start_date")
    test_end = eval_window.get("test_end_date")
    for k, d in (
        ("history_start_date", history_start),
        ("test_start_date", test_start),
        ("test_end_date", test_end),
    ):
        if type(d) is not date:
            raise ValueError(f"eval_window['{k}'] must be an exact datetime.date, got {d!r}")
    if history_start > test_start - timedelta(days=HISTORY_WINDOW_DAYS):
        raise ValueError("eval_window history_start_date must precede test_start_date by >= 7 days")
    if test_start >= test_end:
        raise ValueError("eval_window test_start_date must be strictly before test_end_date")

    bundle = auth_ctx["bundle"]
    baselines = auth_ctx["baselines"]
    lock = auth_ctx["lock"]
    expected_version = str(auth_ctx["dataset_version"])
    feature_set_name = str(lock["feature_set_name"])
    feature_names = list(bundle["feature_names"])
    threshold = validate_real_scalar(
        bundle["threshold"],
        "bundle.threshold",
        min_val=0.0,
        max_val=1.0,
        min_inclusive=False,
        max_inclusive=False,
    )
    rain_thr_mm = validate_real_scalar(
        bundle.get("rain_threshold_mm", RAIN_THRESHOLD_MM),
        "bundle.rain_threshold_mm",
        min_val=0.0,
        min_inclusive=False,
    )
    require_full_24h = bundle.get("require_full_24h", True)
    if not isinstance(require_full_24h, bool):
        raise ValueError("bundle['require_full_24h'] must be a strict bool")

    df_norm = normalize_obs_date_column(df_holdout)
    validate_input_continuity(
        df_norm,
        expected_cities=load_expected_cities() if expected_cities is None else expected_cities,
        expected_start_date=history_start,
        expected_end_date=test_end,
        strict=True,
    )
    df_labeled = build_strict_next_day_label(df_norm, rain_threshold_mm=rain_thr_mm)
    df_feat = build_prediction_features(
        df_labeled,
        feature_set=feature_set_name,  # type: ignore[arg-type]
        include_label_cols=True,
    )
    splits = assign_strict_splits(
        df_feat,
        feature_names,
        stage="test",
        require_full_24h=require_full_24h,
        test_start_date=test_start,
        test_end_date=test_end,
        locked_train_key_sha256=str(lock["train_key_sha256"]),
    )
    test_pack = splits["test"]
    inf_pack = splits["inference_last_day"]
    x_test = test_pack["X"]
    y_test = test_pack["y"]
    meta_test = test_pack["meta"]

    preds_df = predict_rain(bundle, x_test, expected_dataset_version=expected_version)
    y_prob = preds_df["prob_rain"].to_numpy(dtype=np.float64)
    y_pred = preds_df["pred_rain"].to_numpy(dtype=np.int8)
    y_true_arr = y_test.to_numpy(dtype=np.int8)

    overall = compute_binary_classification_metrics(
        y_true_arr, y_prob, threshold=threshold, y_pred_override=y_pred
    )
    baselines_test = score_baselines(baselines, x_test, y_test)

    sw_60 = compute_60_grid_sample_weights(meta_test["city_id"].tolist())
    m_60_weighted = compute_binary_classification_metrics(
        y_true_arr,
        y_prob,
        threshold=threshold,
        y_pred_override=y_pred,
        sample_weight=sw_60,
    )
    rep_mask = ~meta_test["city_id"].isin(_DUPLICATE_GRID_SECOND_CITIES).to_numpy()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    artifact_paths_rel: list[str] = []

    has_region = "region" in meta_test.columns
    city_rows: list[dict[str, Any]] = []
    for cid in sorted(meta_test["city_id"].unique().tolist()):
        mask = (meta_test["city_id"] == cid).to_numpy()
        cm_sub = compute_binary_classification_metrics(
            y_true_arr[mask],
            y_prob[mask],
            threshold=threshold,
            y_pred_override=y_pred[mask],
        )
        prefix: dict[str, Any] = {"city_id": str(cid)}
        if has_region:
            prefix["region"] = str(meta_test.loc[mask, "region"].iloc[0])
        city_rows.append(_flatten_metrics_row(prefix, cm_sub))
    _atomic_write_csv(out_root / "metrics_by_city.csv", pd.DataFrame(city_rows))
    artifact_paths_rel.append("metrics_by_city.csv")

    seasons = np.asarray(assign_meteorological_season(meta_test["target_date"].tolist()))
    season_rows: list[dict[str, Any]] = []
    for season_name in ("DJF", "MAM", "JJA", "SON"):
        mask = seasons == season_name
        if not bool(mask.any()):
            continue
        sm_sub = compute_binary_classification_metrics(
            y_true_arr[mask],
            y_prob[mask],
            threshold=threshold,
            y_pred_override=y_pred[mask],
        )
        season_rows.append(
            _flatten_metrics_row(
                {"season": season_name, "season_date_field": "target_date"}, sm_sub
            )
        )
    _atomic_write_csv(out_root / "metrics_by_season.csv", pd.DataFrame(season_rows))
    artifact_paths_rel.append("metrics_by_season.csv")

    if has_region:
        region_rows: list[dict[str, Any]] = []
        for reg in sorted(meta_test["region"].astype(str).unique().tolist()):
            mask = (meta_test["region"].astype(str) == reg).to_numpy()
            rm_sub = compute_binary_classification_metrics(
                y_true_arr[mask],
                y_prob[mask],
                threshold=threshold,
                y_pred_override=y_pred[mask],
            )
            region_rows.append(_flatten_metrics_row({"region": reg}, rm_sub))
        _atomic_write_csv(out_root / "metrics_by_region.csv", pd.DataFrame(region_rows))
        artifact_paths_rel.append("metrics_by_region.csv")

    grid_rows = [
        _flatten_metrics_row({"method": "sample_weight_60_grids"}, m_60_weighted),
    ]
    if bool(rep_mask.any()):
        m_60_rep = compute_binary_classification_metrics(
            y_true_arr[rep_mask],
            y_prob[rep_mask],
            threshold=threshold,
            y_pred_override=y_pred[rep_mask],
        )
        grid_rows.append(
            _flatten_metrics_row({"method": "single_representative_60_grids"}, m_60_rep)
        )
    _atomic_write_csv(out_root / "metrics_60_grids.csv", pd.DataFrame(grid_rows))
    artifact_paths_rel.append("metrics_60_grids.csv")

    pred_export = pd.DataFrame(
        {
            "city_id": meta_test["city_id"].to_numpy(),
            "obs_date": meta_test["obs_date"].to_numpy(),
            "target_date": meta_test["target_date"].to_numpy(),
        }
    )
    if has_region:
        pred_export["region"] = meta_test["region"].to_numpy()
    pred_export["y_true"] = y_true_arr
    pred_export["prob_rain"] = y_prob
    pred_export["pred_rain"] = y_pred
    pred_export["threshold"] = float(threshold)
    pred_export["dataset_version"] = expected_version
    pred_export["model_version"] = str(bundle["model_version"])
    _atomic_write_parquet(out_root / "test_predictions.parquet", pred_export)
    artifact_paths_rel.append("test_predictions.parquet")

    inf_name = f"inference_{test_end.isoformat().replace('-', '_')}_features.parquet"
    _atomic_write_parquet(out_root / inf_name, inf_pack["X"].reset_index(drop=True))
    artifact_paths_rel.append(inf_name)

    metrics_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": expected_version,
        "model_version": str(bundle["model_version"]),
        "train_period": str(lock.get("train_period", "2010-01-09..2021-12-30")),
        "validation_period": str(lock.get("validation_period", "2022-01-01..2023-12-30")),
        "test_period": f"{min(meta_test['obs_date']).isoformat()}..{max(meta_test['obs_date']).isoformat()}",
        "model_name": str(lock["model_family"]),
        "model_family": str(lock["model_family"]),
        "candidate_id": str(lock["candidate_id"]),
        "feature_set_name": feature_set_name,
        "feature_count": int(len(feature_names)),
        "threshold": float(threshold),
        "status": overall["status"],
        "pr_auc": overall["pr_auc"],
        "roc_auc": overall["roc_auc"],
        "accuracy": overall["accuracy"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "f1": overall["f1"],
        "brier_score": overall["brier_score"],
        "pr_auc_definition": "sklearn.metrics.average_precision_score",
        "season_date_field": "target_date",
        "n_samples_test": int(overall["n_samples"]),
        "n_positive_test": int(overall["n_positive"]),
        "positive_rate_test": float(overall["positive_rate"]),
        "confusion_matrix": overall["confusion_matrix"],
        "split_counts": {k: int(v) for k, v in splits["counts"].items()},
        "eval_window": {
            "history_start_date": history_start.isoformat(),
            "test_start_date": test_start.isoformat(),
            "test_end_date": test_end.isoformat(),
        },
        "train_row_count": int(lock["train_row_count"]),
        "train_key_sha256": str(lock["train_key_sha256"]),
        "test_key_sha256": str(splits["test_key_sha256"]),
        "baselines_test": baselines_test,
        "baselines_sha256": str(auth_ctx["baselines_sha256"]),
        "bundle_sha256": str(auth_ctx["bundle_sha256"]),
        "lock_id": str(lock["lock_id"]),
        "random_seed": int(lock["random_seed"]),
        "library_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    _atomic_write_json(out_root / "metrics.json", metrics_payload)
    artifact_paths_rel.insert(0, "metrics.json")

    return {
        "metrics": metrics_payload,
        "metrics_path_rel": "metrics.json",
        "artifact_paths_rel": artifact_paths_rel,
    }
