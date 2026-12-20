"""Configuration, canonical constants, external path resolution, and cache fingerprints for TV5."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.prediction.config import (
    DATASET_VERSION as TV4_DATASET_VERSION,
    DUPLICATE_GRID_PAIRS as TV4_DUPLICATE_GRID_PAIRS,
    EXPECTED_CITY_COUNT as TV4_EXPECTED_CITY_COUNT,
    EXPECTED_GRID_COUNT as TV4_EXPECTED_GRID_COUNT,
)
from src.preprocessing.config import (
    DAILY_CONTRACT_COLUMNS,
    DATE_END,
    DATE_START,
    PRECIP_HOUR_THRESHOLD_MM,
    RAIN_DAY_THRESHOLD_MM,
    REGION_ORDER,
    TARGET_TIMEZONE,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WORKSPACE_WORK_DIR: Path = REPO_ROOT.parent / "_work_data"

EXPECTED_DATASET_VERSION: str = TV4_DATASET_VERSION
EXPECTED_CITY_COUNT: int = TV4_EXPECTED_CITY_COUNT
EXPECTED_GRID_COUNT: int = TV4_EXPECTED_GRID_COUNT
EXPECTED_DAYS_PER_CITY: int = 5_479
EXPECTED_DAILY_ROWS: int = EXPECTED_CITY_COUNT * EXPECTED_DAYS_PER_CITY  # 345,177
FIRST_BOUNDARY_DATE: date = date(2010, 1, 1)
FIRST_BOUNDARY_HOURS: int = 17
FULL_DAY_HOURS: int = 24

# Out-of-sample boundary: 2024-12-31 predicts 2025-01-01 (unlabeled in snapshot v1)
OUT_OF_SAMPLE_OBS_DATE: date = date(2024, 12, 31)
OUT_OF_SAMPLE_TARGET_DATE: date = date(2025, 1, 1)

# Near-threshold probability uncertainty zone documented in TV4 section 6 & 9.4
UNCERTAINTY_BAND: tuple[float, float] = (0.36, 0.56)

DUPLICATE_GRID_PAIRS: tuple[tuple[str, str], ...] = TV4_DUPLICATE_GRID_PAIRS
DUPLICATE_GRID_COORDS: dict[tuple[str, str], str] = {
    ("binh_duong", "dong_nai"): "11.00°N, 106.75°E",
    ("nam_dinh", "thai_binh"): "20.50°N, 106.25°E",
    ("phu_tho", "vinh_phuc"): "21.25°N, 105.50°E",
}
DUPLICATE_GRID_MAP: dict[str, dict[str, str]] = {}
for _city_a, _city_b in DUPLICATE_GRID_PAIRS:
    _coord = DUPLICATE_GRID_COORDS[(_city_a, _city_b)]
    DUPLICATE_GRID_MAP[_city_a] = {"partner_city_id": _city_b, "grid_coord": _coord}
    DUPLICATE_GRID_MAP[_city_b] = {"partner_city_id": _city_a, "grid_coord": _coord}

MOCK_BANNER_TEXT: str = (
    "[CHẾ ĐỘ KHUNG KIỂM THỬ — DỮ LIỆU MẪU MÔ PHỎNG SCHEMA (MOCK)] "
    "Dữ liệu/mô hình đang hiển thị được sinh tổng hợp chỉ để kiểm tra luồng giao diện và schema, "
    "TUYỆT ĐỐI KHÔNG PHẢI kết quả thực nghiệm và KHÔNG dùng để báo cáo hay nghiệm thu."
)

# Standardized display names & physical units per task.md section 5.2
UNIT_SPECS: dict[str, dict[str, str]] = {
    "temperature_mean": {"label": "Nhiệt độ trung bình ngày", "unit": "°C"},
    "temperature_min": {"label": "Nhiệt độ thấp nhất ngày", "unit": "°C"},
    "temperature_max": {"label": "Nhiệt độ cao nhất ngày", "unit": "°C"},
    "relative_humidity_mean": {"label": "Độ ẩm tương đối trung bình", "unit": "%"},
    "precipitation_sum": {"label": "Tổng lượng mưa ngày", "unit": "mm"},
    "precipitation_hours": {
        "label": f"Số giờ mưa đo được (>= {PRECIP_HOUR_THRESHOLD_MM} mm/giờ)",
        "unit": "giờ",
    },
    "wind_speed_max": {"label": "Tốc độ gió cực đại ngày", "unit": "km/h"},
    "wind_direction": {"label": "Hướng gió vector trung bình ngày", "unit": "° [0, 360)"},
    "pressure_mean": {"label": "Áp suất bề mặt trung bình", "unit": "hPa"},
    "cloud_cover_mean": {"label": "Độ che phủ mây trung bình", "unit": "%"},
    "elevation": {"label": "Độ cao địa hình", "unit": "m"},
}

CLIMATE_PROFILE_LABELS: dict[str, dict[str, str]] = {
    "temp_mean_annual": {"label": "Nhiệt độ TB năm", "unit": "°C"},
    "temp_min_mean": {"label": "Nhiệt độ tối thấp TB", "unit": "°C"},
    "temp_max_mean": {"label": "Nhiệt độ tối cao TB", "unit": "°C"},
    "diurnal_temp_range_mean": {"label": "Biên độ nhiệt ngày TB", "unit": "°C"},
    "temp_annual_range": {"label": "Biên độ nhiệt năm", "unit": "°C"},
    "precip_annual_mean_mm": {"label": "Tổng lượng mưa TB năm", "unit": "mm/năm"},
    "rainy_days_per_year": {
        "label": f"Số ngày mưa/năm (>= {RAIN_DAY_THRESHOLD_MM} mm)",
        "unit": "ngày/năm",
    },
    "heavy_rain_days_per_year": {"label": "Số ngày mưa lớn/năm (>= 20 mm)", "unit": "ngày/năm"},
    "precip_seasonality_index": {"label": "Chỉ số mùa vụ mưa Walsh–Lawler (SI)", "unit": "chỉ số"},
    "dry_months_count": {"label": "Số tháng khô (< 60 mm)", "unit": "tháng"},
    "humidity_mean_annual": {"label": "Độ ẩm tương đối TB năm", "unit": "%"},
    "wind_speed_mean_annual": {"label": "Tốc độ gió TB năm", "unit": "km/h"},
    "wind_speed_max_p95": {"label": "Gió cực đại ngày phân vị 95%", "unit": "km/h"},
    "pressure_mean_annual": {"label": "Áp suất bề mặt TB năm", "unit": "hPa"},
    "cloud_cover_mean_annual": {"label": "Độ che phủ mây TB năm", "unit": "%"},
    "solar_radiation_daily_mean_mj": {"label": "Bức xạ mặt trời ngày TB", "unit": "MJ/m²/ngày"},
    "tcwv_mean_annual": {"label": "Tổng cột hơi nước khí quyển (TCWV)", "unit": "kg/m²"},
}

SEASON_MAP: dict[int, str] = {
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

SEASON_DISPLAY_NAMES: dict[str, str] = {
    "DJF": "DJF — Mùa Đông (T12–T02)",
    "MAM": "MAM — Mùa Xuân / Giao mùa (T03–T05)",
    "JJA": "JJA — Mùa Hè / Gió mùa Tây Nam (T06–T08)",
    "SON": "SON — Mùa Thu / Mưa bão Trung Bộ (T09–T11)",
}


@dataclass(frozen=True)
class DashboardPaths:
    """Resolved external/internal artifact paths for TV5 Dashboard without modifying sealed files."""

    locations_path: Path = REPO_ROOT / "configs" / "locations.csv"
    geojson_path: Path = REPO_ROOT / "configs" / "geojson" / "vietnam_provinces.geojson"
    repo_meta_dir: Path = REPO_ROOT / "data" / "PROCESSED"
    processed_dir: Path = REPO_ROOT / "data" / "processed"
    clustering_dir: Path = REPO_ROOT / "models" / "clustering"
    prediction_dir: Path = WORKSPACE_WORK_DIR / "models" / "prediction"
    prediction_dataset_override: Path | None = None
    figures_dq_dir: Path = REPO_ROOT / "reports" / "figures" / "data_quality"
    figures_eda_dir: Path = REPO_ROOT / "reports" / "figures" / "eda"
    figures_clustering_dir: Path = REPO_ROOT / "reports" / "figures" / "clustering"
    figures_prediction_dir: Path = REPO_ROOT / "reports" / "figures" / "prediction"
    external_figures_prediction_dir: Path = WORKSPACE_WORK_DIR / "figures" / "prediction"

    @property
    def weather_daily_path(self) -> Path:
        return self.processed_dir / "weather_daily.parquet"

    @property
    def prediction_dataset_path(self) -> Path:
        if self.prediction_dataset_override is not None:
            return self.prediction_dataset_override
        return self.processed_dir / "tv4_prediction" / "daily_prediction_dataset.parquet"

    @property
    def quality_report_path(self) -> Path:
        cand = self.processed_dir / "quality_report.json"
        if cand.is_file():
            return cand
        return self.repo_meta_dir / "quality_report.json"

    @property
    def location_coverage_path(self) -> Path:
        cand = self.processed_dir / "location_coverage.csv"
        if cand.is_file():
            return cand
        return self.repo_meta_dir / "location_coverage.csv"

    @property
    def climate_profiles_path(self) -> Path:
        pq = self.processed_dir / "tv3_clustering" / "city_climate_profiles.parquet"
        if pq.is_file():
            return pq
        csv_proc = self.processed_dir / "tv3_clustering" / "city_climate_profiles.csv"
        if csv_proc.is_file():
            return csv_proc
        return self.repo_meta_dir / "tv3_clustering" / "city_climate_profiles.csv"

    @property
    def split_summary_path(self) -> Path:
        cand = self.processed_dir / "tv4_prediction" / "split_summary.csv"
        if cand.is_file():
            return cand
        return self.repo_meta_dir / "tv4_prediction" / "split_summary.csv"

    @classmethod
    def from_env_and_args(
        cls,
        argv: Sequence[str] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> DashboardPaths:
        """Resolve paths from CLI flags (`streamlit run ... -- --prediction-dir ...`) or env vars."""
        env = os.environ if environ is None else environ

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--locations-path", default=env.get("TV5_LOCATIONS_PATH"))
        parser.add_argument("--geojson-path", default=env.get("TV5_GEOJSON_PATH"))
        parser.add_argument("--repo-meta-dir", default=env.get("TV5_REPO_META_DIR"))
        parser.add_argument("--processed-dir", default=env.get("TV5_PROCESSED_DIR"))
        parser.add_argument("--clustering-dir", default=env.get("TV5_CLUSTERING_DIR"))
        parser.add_argument("--prediction-dir", default=env.get("TV5_PREDICTION_DIR"))
        parser.add_argument(
            "--prediction-dataset-path", default=env.get("TV5_PREDICTION_DATASET_PATH")
        )
        parser.add_argument(
            "--figures-clustering-dir", default=env.get("TV5_FIGURES_CLUSTERING_DIR")
        )
        parser.add_argument(
            "--figures-prediction-dir", default=env.get("TV5_FIGURES_PREDICTION_DIR")
        )

        parsed, _ = parser.parse_known_args(list(argv) if argv is not None else [])
        defaults = cls()

        def _p(raw: str | None, fallback: Path) -> Path:
            if raw is None or not str(raw).strip():
                return fallback
            return Path(str(raw).strip()).expanduser()

        pred_ds_override = (
            Path(str(parsed.prediction_dataset_path).strip()).expanduser()
            if parsed.prediction_dataset_path and str(parsed.prediction_dataset_path).strip()
            else None
        )

        return cls(
            locations_path=_p(parsed.locations_path, defaults.locations_path),
            geojson_path=_p(parsed.geojson_path, defaults.geojson_path),
            repo_meta_dir=_p(parsed.repo_meta_dir, defaults.repo_meta_dir),
            processed_dir=_p(parsed.processed_dir, defaults.processed_dir),
            clustering_dir=_p(parsed.clustering_dir, defaults.clustering_dir),
            prediction_dir=_p(parsed.prediction_dir, defaults.prediction_dir),
            prediction_dataset_override=pred_ds_override,
            figures_dq_dir=defaults.figures_dq_dir,
            figures_eda_dir=defaults.figures_eda_dir,
            figures_clustering_dir=_p(
                parsed.figures_clustering_dir, defaults.figures_clustering_dir
            ),
            figures_prediction_dir=_p(
                parsed.figures_prediction_dir, defaults.figures_prediction_dir
            ),
            external_figures_prediction_dir=defaults.external_figures_prediction_dir,
        )


def file_fingerprint(path: Path) -> tuple[str, int, int] | None:
    """Return `(resolved_path, mtime_ns, size_bytes)` for version/file-aware cache invalidation."""
    target = Path(path)
    try:
        st = target.stat()
    except OSError:
        return None
    if not target.is_file():
        return None
    return (str(target.resolve()), int(st.st_mtime_ns), int(st.st_size))


def dir_fingerprint(
    directory: Path, filenames: Sequence[str] | None = None
) -> tuple[tuple[str, int, int], ...]:
    """Return deterministic tuple of file fingerprints inside `directory`."""
    base = Path(directory)
    if not base.is_dir():
        return ()
    candidates: list[Path]
    if filenames is not None:
        candidates = [base / name for name in filenames]
    else:
        candidates = sorted(p for p in base.iterdir() if p.is_file())
    fps: list[tuple[str, int, int]] = []
    for item in candidates:
        fp = file_fingerprint(item)
        if fp is not None:
            fps.append(fp)
    return tuple(fps)


__all__ = [
    "CLIMATE_PROFILE_LABELS",
    "DAILY_CONTRACT_COLUMNS",
    "DATE_END",
    "DATE_START",
    "DUPLICATE_GRID_COORDS",
    "DUPLICATE_GRID_MAP",
    "DUPLICATE_GRID_PAIRS",
    "EXPECTED_CITY_COUNT",
    "EXPECTED_DAILY_ROWS",
    "EXPECTED_DATASET_VERSION",
    "EXPECTED_DAYS_PER_CITY",
    "EXPECTED_GRID_COUNT",
    "FIRST_BOUNDARY_DATE",
    "FIRST_BOUNDARY_HOURS",
    "FULL_DAY_HOURS",
    "MOCK_BANNER_TEXT",
    "OUT_OF_SAMPLE_OBS_DATE",
    "OUT_OF_SAMPLE_TARGET_DATE",
    "PRECIP_HOUR_THRESHOLD_MM",
    "RAIN_DAY_THRESHOLD_MM",
    "REGION_ORDER",
    "REPO_ROOT",
    "SEASON_DISPLAY_NAMES",
    "SEASON_MAP",
    "TARGET_TIMEZONE",
    "UNCERTAINTY_BAND",
    "UNIT_SPECS",
    "WORKSPACE_WORK_DIR",
    "DashboardPaths",
    "dir_fingerprint",
    "file_fingerprint",
]
