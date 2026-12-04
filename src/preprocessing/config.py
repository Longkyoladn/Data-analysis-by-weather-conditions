"""Configuration, paths, thresholds, and data contract schema for TV2 preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOURLY_DIR = PROJECT_ROOT / "data" / "PROCESSED" / "hourly"
DEFAULT_LOCATIONS_PATH = PROJECT_ROOT / "configs" / "locations.csv"
DEFAULT_GEOJSON_PATH = PROJECT_ROOT / "configs" / "geojson" / "vietnam_provinces.geojson"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_TIMEZONE = "Asia/Ho_Chi_Minh"
DATE_START = "2010-01-01"
DATE_END = "2024-12-31"

# Meteorological thresholds aligned with task.md and WMO conventions
PRECIP_HOUR_THRESHOLD_MM = 0.1  # Measurable hourly rainfall (filters ERA5 trace drizzle < 0.1 mm)
RAIN_DAY_THRESHOLD_MM = 1.0     # task.md rain_tomorrow >= 1.0 mm definition
HEAVY_RAIN_DAY_THRESHOLD_MM = 20.0
DRY_MONTH_THRESHOLD_MM = 60.0   # Köppen / standard dry month criterion (< 60 mm)

# Train / Validation / Test temporal splits for TV4 (task.md section 9.4)
TRAIN_END_YEAR = 2021
VAL_YEARS = (2022, 2023)
TEST_YEAR = 2024

# Exact 22-column Data Contract for weather_daily.parquet (task.md section 5.2)
DAILY_CONTRACT_COLUMNS: tuple[str, ...] = (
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
)

# Columns required from the hourly ERA5 parquet files
HOURLY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "location_id",
    "province_name",
    "representative_city",
    "grid_latitude",
    "grid_longitude",
    "temperature_2m_c",
    "dewpoint_2m_c",
    "relative_humidity_2m_pct",
    "total_precipitation_mm",
    "surface_pressure_hpa",
    "mean_sea_level_pressure_hpa",
    "u_wind_10m_ms",
    "v_wind_10m_ms",
    "wind_speed_10m_ms",
    "wind_direction_10m_deg",
    "total_cloud_cover_fraction",
    "cape_j_kg",
    "total_column_water_vapour_kg_m2",
    "surface_solar_radiation_downwards_j_m2",
    "dataset_version",
)

REGION_ORDER: tuple[str, ...] = (
    "Tây Bắc Bộ",
    "Đông Bắc Bộ",
    "Đồng bằng sông Hồng",
    "Bắc Trung Bộ",
    "Duyên hải Nam Trung Bộ",
    "Tây Nguyên",
    "Đông Nam Bộ",
    "Đồng bằng sông Cửu Long",
)


@dataclass(frozen=True)
class PreprocessConfig:
    """Runtime configuration for the preprocessing pipeline."""

    hourly_dir: Path = DEFAULT_HOURLY_DIR
    locations_path: Path = DEFAULT_LOCATIONS_PATH
    output_dir: Path = DEFAULT_OUTPUT_DIR
    precip_hour_threshold_mm: float = PRECIP_HOUR_THRESHOLD_MM
    rain_day_threshold_mm: float = RAIN_DAY_THRESHOLD_MM
    build_tv3: bool = True
    build_tv4: bool = True
