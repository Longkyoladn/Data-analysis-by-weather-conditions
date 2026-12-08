"""TV4 next-day rain prediction package (ERA5 Vietnam 63 provinces)."""

from __future__ import annotations

from src.prediction.data_loader import (
    load_daily_prediction_dataset,
    normalize_obs_date_column,
    validate_input_continuity,
)
from src.prediction.features import (
    build_prediction_features,
    build_single_city_inference_row,
)
from src.prediction.labeling import build_strict_next_day_label
from src.prediction.splits import assign_strict_splits

__all__ = [
    "normalize_obs_date_column",
    "load_daily_prediction_dataset",
    "validate_input_continuity",
    "build_strict_next_day_label",
    "build_prediction_features",
    "build_single_city_inference_row",
    "assign_strict_splits",
]
