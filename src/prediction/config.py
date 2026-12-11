"""Configuration, paths, fixed allow-lists, and experiment constants for TV4."""

from __future__ import annotations

import csv
import hashlib
from datetime import date
from itertools import product
from pathlib import Path
from typing import Any

# Anchor all default paths to the repository location (independent of cwd/output_dir)
REPO_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_WORK_DIR = REPO_ROOT.parent / "_work_data"

DEFAULT_LOCATIONS_PATH = REPO_ROOT / "configs" / "locations.csv"
# TV2 exports here by default; model/figure/receipt outputs remain external.
DEFAULT_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_PREDICTION_DATASET_PATH = (
    DEFAULT_PROCESSED_DIR / "tv4_prediction" / "daily_prediction_dataset.parquet"
)
DEFAULT_DEV_FEATURES_PATH = DEFAULT_PROCESSED_DIR / "dev_prediction_features.parquet"
DEFAULT_TEST_FEATURES_PATH = DEFAULT_PROCESSED_DIR / "test_prediction_features.parquet"
DEFAULT_INFERENCE_LAST_DAY_PATH = (
    DEFAULT_PROCESSED_DIR / "inference_2024_12_31_features.parquet"
)
DEFAULT_OUTPUT_DIR = WORKSPACE_WORK_DIR / "models" / "prediction"
DEFAULT_FIGURES_DIR = WORKSPACE_WORK_DIR / "figures" / "prediction"

# Single shared canonical holdout receipt registry (strictly independent of output_dir and cwd)
DEFAULT_HOLDOUT_RECEIPT_REGISTRY_DIR = WORKSPACE_WORK_DIR / "holdout_receipt_registry"

DATASET_VERSION = "era5_hourly_vietnam_63_locations_2010_2024_v1"
TARGET_TIMEZONE = "Asia/Ho_Chi_Minh"
RAIN_THRESHOLD_MM = 1.0
RANDOM_SEED = 42
HISTORY_WINDOW_DAYS = 7
DROP_INITIAL_DAYS = 8
FULL_DAY_HOURS = 24

EXPECTED_CITY_COUNT = 63
EXPECTED_GRID_COUNT = 60
DUPLICATE_GRID_PAIRS: tuple[tuple[str, str], ...] = (
    ("binh_duong", "dong_nai"),
    ("nam_dinh", "thai_binh"),
    ("phu_tho", "vinh_phuc"),
)

# Strict temporal boundaries (D-008 & D-011 PA-A)
DEV_START_DATE = date(2010, 1, 1)
DEV_MAX_OBS_DATE = date(2023, 12, 31)
TRAIN_END_DATE = date(2021, 12, 31)
VAL_START_DATE = date(2022, 1, 1)
VAL_END_DATE = date(2023, 12, 31)

OFFICIAL_HISTORY_START_DATE = date(2023, 12, 24)
OFFICIAL_TEST_START_DATE = date(2024, 1, 1)
OFFICIAL_TEST_END_DATE = date(2024, 12, 31)
OFFICIAL_HOLDOUT_WINDOW: tuple[date, date, date] = (
    OFFICIAL_HISTORY_START_DATE,
    OFFICIAL_TEST_START_DATE,
    OFFICIAL_TEST_END_DATE,
)

# Exact 35-column TV2 daily_prediction_dataset.parquet contract
TV2_PREDICTION_DATASET_COLUMNS: tuple[str, ...] = (
    "dataset_version",
    "city_id",
    "date",
    "latitude",
    "longitude",
    "elevation",
    "region",
    "temperature_mean",
    "temperature_min",
    "temperature_max",
    "relative_humidity_mean",
    "precipitation_sum",
    "precipitation_hours",
    "wind_speed_max",
    "wind_direction",
    "wind_sin",
    "wind_cos",
    "pressure_mean",
    "cloud_cover_mean",
    "month",
    "quarter",
    "day_of_year",
    "year",
    "dewpoint_mean",
    "dewpoint_depression",
    "pressure_msl_mean",
    "wind_speed_mean_kmh",
    "cape_max",
    "tcwv_mean",
    "solar_radiation_sum_mj",
    "hours_in_day",
    "rain_today",
    "rain_tomorrow_precip_mm",
    "rain_tomorrow",
    "split",
)

# Minimal columns verified by load_daily_prediction_dataset before reading rows
CORE_LOADER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "dataset_version",
    "city_id",
    "date",
    "precipitation_sum",
)

STATIC_FEATURE_COLUMNS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "elevation",
)

CALENDAR_SOURCE_COLUMNS: tuple[str, ...] = (
    "month",
    "quarter",
    "day_of_year",
)

CORE_BASE_DAY_COLUMNS: tuple[str, ...] = (
    "temperature_mean",
    "temperature_min",
    "temperature_max",
    "relative_humidity_mean",
    "precipitation_sum",
    "precipitation_hours",
    "wind_speed_max",
    "wind_sin",
    "wind_cos",
    "pressure_mean",
    "cloud_cover_mean",
)

EXTENDED_EXTRA_SOURCE_COLUMNS: tuple[str, ...] = (
    "dewpoint_mean",
    "dewpoint_depression",
    "pressure_msl_mean",
    "wind_speed_mean_kmh",
    "cape_max",
    "tcwv_mean",
    "solar_radiation_sum_mj",
)

CORE_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "dataset_version",
    "city_id",
    *STATIC_FEATURE_COLUMNS,
    *CALENDAR_SOURCE_COLUMNS,
    *CORE_BASE_DAY_COLUMNS,
)

EXTENDED_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    *CORE_REQUIRED_SOURCE_COLUMNS,
    *EXTENDED_EXTRA_SOURCE_COLUMNS,
)

LAG_STEPS_MULTI: tuple[int, ...] = (1, 2, 3, 7)
ROLLING_WINDOWS: tuple[int, ...] = (3, 7)

CORE_LAG_MULTI_SOURCE_COLUMNS: tuple[str, ...] = (
    "precipitation_sum",
    "precipitation_hours",
    "relative_humidity_mean",
    "temperature_mean",
    "pressure_mean",
)
CORE_LAG1_SOURCE_COLUMNS: tuple[str, ...] = (
    "cloud_cover_mean",
    "rain_today",
)
EXTENDED_TEMPORAL_SOURCE_COLUMNS: tuple[str, ...] = (
    "dewpoint_depression",
    "tcwv_mean",
    "pressure_msl_mean",
)

# Pre-specified ordered allow-lists (D-013): CORE = 50, EXTENDED = 75
CORE_FEATURE_NAMES: tuple[str, ...] = (
    *STATIC_FEATURE_COLUMNS,
    "month",
    "quarter",
    "doy_sin",
    "doy_cos",
    *CORE_BASE_DAY_COLUMNS,
    "rain_today",
    "diurnal_temp_range",
    *(
        f"{col}_lag{lag}"
        for col in CORE_LAG_MULTI_SOURCE_COLUMNS
        for lag in LAG_STEPS_MULTI
    ),
    *(f"{col}_lag1" for col in CORE_LAG1_SOURCE_COLUMNS),
    *(f"precipitation_sum_roll_sum_{w}" for w in ROLLING_WINDOWS),
    *(f"precipitation_sum_roll_mean_{w}" for w in ROLLING_WINDOWS),
    *(f"relative_humidity_mean_roll_mean_{w}" for w in ROLLING_WINDOWS),
    *(f"temperature_mean_roll_mean_{w}" for w in ROLLING_WINDOWS),
)

EXTENDED_FEATURE_NAMES: tuple[str, ...] = (
    *CORE_FEATURE_NAMES,
    *EXTENDED_EXTRA_SOURCE_COLUMNS,
    *(
        f"{col}_lag{lag}"
        for col in EXTENDED_TEMPORAL_SOURCE_COLUMNS
        for lag in LAG_STEPS_MULTI
    ),
    *(
        f"{col}_roll_mean_{w}"
        for col in EXTENDED_TEMPORAL_SOURCE_COLUMNS
        for w in ROLLING_WINDOWS
    ),
)

assert len(CORE_FEATURE_NAMES) == 50 and len(set(CORE_FEATURE_NAMES)) == 50
assert len(EXTENDED_FEATURE_NAMES) == 75 and len(set(EXTENDED_FEATURE_NAMES)) == 75

FEATURE_SET_COLUMNS: dict[str, tuple[str, ...]] = {
    "core": CORE_FEATURE_NAMES,
    "extended": EXTENDED_FEATURE_NAMES,
}

OFFICIAL_FEATURE_SETS: frozenset[str] = frozenset({"core", "extended"})
EXPERIMENTAL_UNVERIFIED_SSRD_NAME = "experimental_unverified_ssrd"

FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {"rain_tomorrow", "rain_tomorrow_precip_mm"}
)
LABEL_COLUMNS: tuple[str, ...] = (
    "target_date",
    "rain_tomorrow",
    "rain_tomorrow_precip_mm",
)
ALLOWED_PASSTHROUGH_COLS: frozenset[str] = frozenset(
    {
        "dataset_version",
        "city_id",
        "date",
        "obs_date",
        "target_date",
        "region",
        "split",
        "year",
        "hours_in_day",
        "history_complete",
        "window_all_24h",
        "features_all_finite",
    }
)

# Selection & evaluation constants (D-012)
MODEL_FAMILIES: tuple[str, ...] = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
)
AP_TOL = 0.002
ROC_TOL = 0.002
F1_TOL = 1e-6
PROB_ATOL = 1e-12
THRESHOLD_GRID: tuple[float, ...] = tuple(round(0.05 + 0.01 * i, 2) for i in range(91))

# Pre-specified fixed hyperparameter grids (44 configs per profile -> 88 fits total)
LR_PARAM_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "C": c_val,
        "class_weight": cw,
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": RANDOM_SEED,
    }
    for c_val, cw in product((0.01, 0.1, 1.0, 10.0), (None, "balanced"))
)

DT_PARAM_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "max_depth": md,
        "min_samples_leaf": msl,
        "class_weight": cw,
        "random_state": RANDOM_SEED,
    }
    for md, msl, cw in product((6, 10, 14, 18), (20, 50, 100), (None, "balanced"))
)

RF_PARAM_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "n_estimators": 120,
        "max_depth": md,
        "min_samples_leaf": msl,
        "max_features": "sqrt",
        "class_weight": cw,
        "n_jobs": 4,
        "random_state": RANDOM_SEED,
    }
    for md, msl, cw in product((10, 14, 18), (20, 50), (None, "balanced"))
)

assert len(LR_PARAM_GRID) == 8
assert len(DT_PARAM_GRID) == 24
assert len(RF_PARAM_GRID) == 12


def compute_feature_names_sha256(feature_names: tuple[str, ...] | list[str]) -> str:
    """Compute canonical lowercase SHA-256 hex digest of ordered feature names."""
    payload = "\n".join(feature_names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_repo_processed_dir(repo_root: Path = REPO_ROOT) -> Path:
    """Resolve data/PROCESSED or data/processed portably across case-sensitive OSes."""
    root = Path(repo_root)
    for name in ("PROCESSED", "processed"):
        candidate = root / "data" / name
        if candidate.is_dir():
            return candidate
    return root / "data" / "PROCESSED"


def load_expected_cities(locations_path: Path = DEFAULT_LOCATIONS_PATH) -> set[str]:
    """Load the set of expected province city_id values from configs/locations.csv."""
    path = Path(locations_path)
    if not path.is_file():
        raise FileNotFoundError(f"Locations file not found: {path}")
    cities: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "city_id" not in reader.fieldnames:
            raise ValueError(f"Locations file missing 'city_id' column: {path}")
        for row in reader:
            cid = (row.get("city_id") or "").strip()
            if not cid:
                raise ValueError(f"Blank city_id encountered in {path}")
            if cid in cities:
                raise ValueError(f"Duplicate city_id '{cid}' in {path}")
            cities.add(cid)
    if not cities:
        raise ValueError(f"Locations file contains no cities: {path}")
    return cities
