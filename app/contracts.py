"""Strict offline data contract validators, handoff loaders (H04–H06), and TV4 inference wrappers.

Follows task.md sections 5, 10.4, 14:
- Read-only consumption of processed datasets and sealed artifacts.
- Never retrains models, never refits clustering, never calls external network APIs,
  and never runs holdout evaluation.
- Reports explicit BLOCKED status with responsible owner (TV2 / TV3 / TV4) when files
  are missing, corrupted, or version/schema mismatched.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.config import (
    DAILY_CONTRACT_COLUMNS,
    DUPLICATE_GRID_MAP,
    EXPECTED_CITY_COUNT,
    EXPECTED_DAILY_ROWS,
    EXPECTED_DATASET_VERSION,
    OUT_OF_SAMPLE_OBS_DATE,
    UNCERTAINTY_BAND,
    DashboardPaths,
)
from src.prediction.artifacts import (
    load_model_bundle,
    predict_rain,
    verify_bundle_matches_metrics,
)
from src.prediction.config import HISTORY_WINDOW_DAYS, TV2_PREDICTION_DATASET_COLUMNS
from src.prediction.features import build_single_city_inference_row

PackageStatus = Literal["READY", "PARTIAL", "BLOCKED", "MOCK"]

LOCATIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "city_id",
    "display_name",
    "province_name",
    "latitude",
    "longitude",
    "elevation",
    "region",
    "geojson_name",
)

CLUSTERING_ASSIGNMENTS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "dataset_version",
    "model_version",
    "city_id",
    "cluster_id",
    "distance_to_centroid",
)

H06_REQUIRED_SEALED_FILES: tuple[str, ...] = (
    "rain_model_bundle.joblib",
    "metrics.json",
    "metrics_by_city.csv",
    "metrics_by_season.csv",
    "metrics_by_region.csv",
    "metrics_60_grids.csv",
)

H06_FULL_12_FILES: tuple[str, ...] = (
    "rain_model_bundle.joblib",
    "metrics.json",
    "metrics_by_city.csv",
    "metrics_by_season.csv",
    "metrics_by_region.csv",
    "metrics_60_grids.csv",
    "test_predictions.parquet",
    "inference_2024_12_31_features.parquet",
    "baselines_bundle.json",
    "validation_comparison.csv",
    "threshold_sweep_val.csv",
    "locked_selection.json",
)


@dataclass
class ContractCheckResult:
    """Structured result of checking a handoff package against task.md contracts."""

    package_id: str
    owner: str
    status: PackageStatus
    summary: str
    is_mock: bool = False
    dataset_version: str | None = None
    model_version: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_paths: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_usable(self) -> bool:
        return self.status in ("READY", "MOCK")


@dataclass
class H04Package:
    """Validated H04 (TV2 -> TV5) daily data, quality reports, and EDA assets."""

    check: ContractCheckResult
    daily_df: pd.DataFrame | None = None
    climate_profiles_df: pd.DataFrame | None = None
    quality_report: dict[str, Any] | None = None
    location_coverage_df: pd.DataFrame | None = None
    split_summary_df: pd.DataFrame | None = None
    dq_figures: list[Path] = field(default_factory=list)
    eda_figures: list[Path] = field(default_factory=list)
    interactive_map_html: Path | None = None


@dataclass
class H05Package:
    """Validated H05 (TV3 -> TV5) clustering assignments, profiles, metrics, and figures."""

    check: ContractCheckResult
    assignments_df: pd.DataFrame | None = None
    joined_cities_df: pd.DataFrame | None = None
    profiles_df: pd.DataFrame | None = None
    metrics: dict[str, Any] | None = None
    figures: list[Path] = field(default_factory=list)


@dataclass
class H06Package:
    """Validated H06 (TV4 -> TV5) rain prediction model bundle, metrics, breakdowns, and figures."""

    check: ContractCheckResult
    bundle: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    metrics_by_city_df: pd.DataFrame | None = None
    metrics_by_season_df: pd.DataFrame | None = None
    metrics_by_region_df: pd.DataFrame | None = None
    metrics_60_grids_df: pd.DataFrame | None = None
    validation_comparison_df: pd.DataFrame | None = None
    threshold_sweep_df: pd.DataFrame | None = None
    inference_last_day_df: pd.DataFrame | None = None
    locked_selection: dict[str, Any] | None = None
    figures: list[Path] = field(default_factory=list)


@dataclass
class SingleCityInferenceResult:
    """Enriched single-city inference output with safety & meteorological warnings."""

    prediction_df: pd.DataFrame
    history_8d_df: pd.DataFrame
    feature_row_df: pd.DataFrame
    city_id: str
    obs_date: date
    target_date: date
    prob_rain: float
    pred_rain: int
    threshold: float
    dataset_version: str
    model_version: str
    is_within_uncertainty_band: bool
    is_out_of_sample: bool
    shared_grid_info: dict[str, str] | None
    warnings: list[str] = field(default_factory=list)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading entire large Parquet into memory."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_locations_catalog(
    locations_path: Path,
    geojson_path: Path | None = None,
    expected_city_count: int = EXPECTED_CITY_COUNT,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Load and validate canonical 63-province metadata and optional Vietnam GeoJSON."""
    loc_file = Path(locations_path)
    if not loc_file.is_file():
        raise FileNotFoundError(
            f"BLOCKED (TV1): Không tìm thấy danh mục địa điểm chuẩn tại {loc_file}"
        )

    df = pd.read_csv(loc_file)
    missing_cols = [c for c in LOCATIONS_REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"BLOCKED (TV1): configs/locations.csv thiếu cột bắt buộc: {missing_cols}"
        )
    if df[list(LOCATIONS_REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("BLOCKED (TV1): configs/locations.csv chứa giá trị Null trong cột bắt buộc")
    if bool(df["city_id"].duplicated().any()):
        dups = sorted(df.loc[df["city_id"].duplicated(), "city_id"].unique().tolist())
        raise ValueError(f"BLOCKED (TV1): configs/locations.csv bị trùng city_id: {dups}")
    if len(df) != expected_city_count:
        raise ValueError(
            f"BLOCKED (TV1): configs/locations.csv phải có đúng {expected_city_count} tỉnh/thành, "
            f"thực tế có {len(df)}"
        )

    df = df.sort_values("city_id").reset_index(drop=True)
    df["shares_era5_grid"] = df["city_id"].isin(DUPLICATE_GRID_MAP)
    df["shared_grid_partner"] = df["city_id"].map(
        lambda cid: DUPLICATE_GRID_MAP[cid]["partner_city_id"]
        if cid in DUPLICATE_GRID_MAP
        else ""
    )
    df["shared_grid_coord"] = df["city_id"].map(
        lambda cid: DUPLICATE_GRID_MAP[cid]["grid_coord"]
        if cid in DUPLICATE_GRID_MAP
        else ""
    )

    geojson_obj: dict[str, Any] | None = None
    if geojson_path is not None:
        gj_file = Path(geojson_path)
        if not gj_file.is_file():
            raise FileNotFoundError(
                f"BLOCKED (TV1): Không tìm thấy tệp bản đồ GeoJSON tại {gj_file}"
            )
        geojson_obj = json.loads(gj_file.read_text(encoding="utf-8"))
        if not isinstance(geojson_obj, dict) or "features" not in geojson_obj:
            raise ValueError(f"BLOCKED (TV1): Tệp GeoJSON không hợp lệ tại {gj_file}")

    return df, geojson_obj


def validate_daily_dataframe_contract(
    daily_df: pd.DataFrame,
    canonical_cities: set[str],
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
    require_full_calendar: bool = True,
) -> list[str]:
    """Validate 22-column weather_daily schema, version, keys, and physical invariants."""
    errors: list[str] = []
    if list(daily_df.columns) != list(DAILY_CONTRACT_COLUMNS):
        missing = [c for c in DAILY_CONTRACT_COLUMNS if c not in daily_df.columns]
        extra = [c for c in daily_df.columns if c not in DAILY_CONTRACT_COLUMNS]
        if missing or extra:
            errors.append(
                f"Sai schema 22 cột weather_daily: thiếu={missing}, thừa={extra}"
            )
        else:
            errors.append(
                "Sai thứ tự 22 cột weather_daily so với hợp đồng DAILY_CONTRACT_COLUMNS"
            )
        return errors

    if len(daily_df) == 0:
        errors.append("weather_daily.parquet rỗng (0 dòng)")
        return errors

    if daily_df[list(DAILY_CONTRACT_COLUMNS)].isna().any().any():
        null_cols = [
            c for c in DAILY_CONTRACT_COLUMNS if bool(daily_df[c].isna().any())
        ]
        errors.append(f"weather_daily chứa giá trị Null ở các cột bắt buộc: {null_cols}")

    versions = set(daily_df["dataset_version"].dropna().astype(str).unique().tolist())
    if versions != {expected_dataset_version}:
        errors.append(
            f"Sai dataset_version trong weather_daily: kỳ vọng {expected_dataset_version!r}, "
            f"nhận được {sorted(versions)!r}"
        )

    found_cities = set(daily_df["city_id"].dropna().astype(str).unique().tolist())
    if found_cities != canonical_cities:
        missing_c = sorted(canonical_cities - found_cities)
        extra_c = sorted(found_cities - canonical_cities)
        errors.append(
            f"Danh sách city_id không khớp 63 tỉnh chuẩn: thiếu={missing_c[:5]}, thừa={extra_c[:5]}"
        )

    if bool(daily_df.duplicated(subset=["city_id", "date"]).any()):
        dup_count = int(daily_df.duplicated(subset=["city_id", "date"]).sum())
        errors.append(f"Phát hiện {dup_count} dòng trùng khóa (city_id, date)")

    if require_full_calendar and len(daily_df) != EXPECTED_DAILY_ROWS:
        errors.append(
            f"Số dòng weather_daily không đủ chuẩn 2010–2024: kỳ vọng {EXPECTED_DAILY_ROWS}, "
            f"thực tế {len(daily_df)}"
        )

    # Physical bounds per task.md section 5.2
    bad_temp = (daily_df["temperature_min"] > daily_df["temperature_mean"]) | (
        daily_df["temperature_mean"] > daily_df["temperature_max"]
    )
    if bool(bad_temp.any()):
        errors.append(
            f"Vi phạm bất biến T_min <= T_mean <= T_max tại {int(bad_temp.sum())} dòng"
        )

    for non_neg_col in ("precipitation_sum", "precipitation_hours", "wind_speed_max"):
        if bool((daily_df[non_neg_col] < 0).any()):
            errors.append(f"Cột {non_neg_col} có giá trị âm không hợp lệ")

    for pct_col in ("relative_humidity_mean", "cloud_cover_mean"):
        out_pct = (daily_df[pct_col] < 0) | (daily_df[pct_col] > 100)
        if bool(out_pct.any()):
            errors.append(f"Cột {pct_col} nằm ngoài đoạn [0, 100]% tại {int(out_pct.sum())} dòng")

    out_wdir = (daily_df["wind_direction"] < 0) | (daily_df["wind_direction"] >= 360)
    if bool(out_wdir.any()):
        errors.append(
            f"Cột wind_direction nằm ngoài nửa đoạn [0, 360) tại {int(out_wdir.sum())} dòng"
        )

    return errors


def validate_and_load_h04(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
    require_full_calendar: bool = True,
) -> H04Package:
    """Validate and load H04 (TV2 -> TV5) daily Parquet, quality reports, and EDA assets."""
    canonical_cities = set(locations_df["city_id"].astype(str).tolist())
    errors: list[str] = []
    warnings: list[str] = []
    checked_paths = {
        "weather_daily": str(paths.weather_daily_path),
        "quality_report": str(paths.quality_report_path),
        "location_coverage": str(paths.location_coverage_path),
        "climate_profiles": str(paths.climate_profiles_path),
    }

    quality_report: dict[str, Any] | None = None
    if paths.quality_report_path.is_file():
        try:
            quality_report = json.loads(
                paths.quality_report_path.read_text(encoding="utf-8")
            )
            qr_ver = quality_report.get("dataset_version")
            if qr_ver != expected_dataset_version:
                errors.append(
                    f"quality_report.json sai dataset_version: {qr_ver!r} != {expected_dataset_version!r}"
                )
        except Exception as exc:
            errors.append(f"Không đọc được quality_report.json: {exc}")
    else:
        warnings.append(f"Chưa tìm thấy quality_report.json tại {paths.quality_report_path}")

    coverage_df: pd.DataFrame | None = None
    if paths.location_coverage_path.is_file():
        try:
            coverage_df = pd.read_csv(paths.location_coverage_path)
            if "city_id" not in coverage_df.columns or set(
                coverage_df["city_id"].astype(str)
            ) != canonical_cities:
                errors.append("location_coverage.csv không khớp đủ 63 city_id chuẩn")
        except Exception as exc:
            errors.append(f"Không đọc được location_coverage.csv: {exc}")
    else:
        warnings.append(
            f"Chưa tìm thấy location_coverage.csv tại {paths.location_coverage_path}"
        )

    climate_profiles_df: pd.DataFrame | None = None
    if paths.climate_profiles_path.is_file():
        try:
            if paths.climate_profiles_path.suffix.lower() == ".parquet":
                climate_profiles_df = pd.read_parquet(paths.climate_profiles_path)
            else:
                climate_profiles_df = pd.read_csv(paths.climate_profiles_path)
            if "dataset_version" in climate_profiles_df.columns:
                cp_vers = set(
                    climate_profiles_df["dataset_version"].dropna().astype(str).unique()
                )
                if cp_vers != {expected_dataset_version}:
                    errors.append(
                        f"city_climate_profiles sai dataset_version: {sorted(cp_vers)!r}"
                    )
                    climate_profiles_df = None
            if (
                climate_profiles_df is not None
                and set(climate_profiles_df["city_id"].astype(str)) != canonical_cities
            ):
                errors.append("city_climate_profiles không khớp đúng 63 city_id chuẩn")
                climate_profiles_df = None
        except Exception as exc:
            errors.append(f"Không đọc được city_climate_profiles: {exc}")

    split_summary_df: pd.DataFrame | None = None
    if paths.split_summary_path.is_file():
        try:
            split_summary_df = pd.read_csv(paths.split_summary_path)
        except Exception as exc:
            warnings.append(f"Không đọc được split_summary.csv: {exc}")

    dq_figures = (
        sorted(paths.figures_dq_dir.glob("*.png"))
        if paths.figures_dq_dir.is_dir()
        else []
    )
    eda_figures = (
        sorted(paths.figures_eda_dir.glob("*.png"))
        if paths.figures_eda_dir.is_dir()
        else []
    )
    interactive_html = paths.figures_eda_dir / "vietnam_interactive_weather_map.html"
    interactive_map_path = interactive_html if interactive_html.is_file() else None

    daily_df: pd.DataFrame | None = None
    if not paths.weather_daily_path.is_file():
        errors.append(
            f"BLOCKED (H04 — TV2): Thiếu tệp chuỗi ngày chuẩn tại {paths.weather_daily_path}. "
            "Yêu cầu TV2 bàn giao gói H04 (weather_daily.parquet, 345.177 dòng × 22 cột)."
        )
    else:
        try:
            loaded_daily = pd.read_parquet(paths.weather_daily_path)
            contract_errs = validate_daily_dataframe_contract(
                loaded_daily,
                canonical_cities=canonical_cities,
                expected_dataset_version=expected_dataset_version,
                require_full_calendar=require_full_calendar,
            )
            if contract_errs:
                errors.extend([f"BLOCKED (H04 — TV2): {msg}" for msg in contract_errs])
            else:
                loaded_daily = loaded_daily.copy()
                loaded_daily["date"] = pd.to_datetime(loaded_daily["date"]).dt.date
                daily_df = loaded_daily
        except Exception as exc:
            errors.append(
                f"BLOCKED (H04 — TV2): Lỗi đọc tệp {paths.weather_daily_path}: {exc}"
            )

    if daily_df is not None and not errors:
        status: PackageStatus = "READY"
        summary = (
            f"H04 HỢP LỆ — Đã nạp {len(daily_df):,} dòng × {len(daily_df.columns)} cột "
            f"({expected_dataset_version}), {len(eda_figures)} hình EDA & {len(dq_figures)} hình DQ."
        )
    else:
        status = "BLOCKED"
        has_repo_eda = quality_report is not None and climate_profiles_df is not None
        extra_note = (
            " (Các báo cáo quality_report.json, hồ sơ 63 tỉnh CSV và 14 hình DQ/EDA có sẵn trong Git vẫn hiển thị bình thường; "
            "bộ lọc chuỗi thời gian ngày đang BLOCKED chờ weather_daily.parquet từ TV2)."
            if has_repo_eda
            else ""
        )
        summary = (
            f"BLOCKED — Gói H04 (Chủ gói: TV2) chưa đủ hoặc sai hợp đồng.{extra_note}"
        )

    check = ContractCheckResult(
        package_id="H04",
        owner="TV2",
        status=status,
        summary=summary,
        dataset_version=expected_dataset_version if status == "READY" else (
            quality_report.get("dataset_version") if isinstance(quality_report, dict) else None
        ),
        errors=errors,
        warnings=warnings,
        checked_paths=checked_paths,
        details={
            "daily_rows": len(daily_df) if daily_df is not None else 0,
            "dq_figure_count": len(dq_figures),
            "eda_figure_count": len(eda_figures),
            "has_quality_report": quality_report is not None,
            "has_climate_profiles": climate_profiles_df is not None,
        },
    )
    return H04Package(
        check=check,
        daily_df=daily_df,
        climate_profiles_df=climate_profiles_df,
        quality_report=quality_report,
        location_coverage_df=coverage_df,
        split_summary_df=split_summary_df,
        dq_figures=dq_figures,
        eda_figures=eda_figures,
        interactive_map_html=interactive_map_path,
    )


def _extract_clustering_metrics_summary(metrics: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Extract and verify Silhouette, Davies-Bouldin, and Calinski-Harabasz from metrics.json."""
    errors: list[str] = []
    # Support nested `metrics` dict or flat top-level keys
    source = metrics.get("metrics") if isinstance(metrics.get("metrics"), dict) else metrics

    key_aliases: dict[str, tuple[str, ...]] = {
        "silhouette": ("silhouette", "silhouette_score"),
        "davies_bouldin": ("davies_bouldin", "davies_bouldin_index", "davies_bouldin_score"),
        "calinski_harabasz": (
            "calinski_harabasz",
            "calinski_harabasz_index",
            "calinski_harabasz_score",
        ),
    }
    extracted: dict[str, float] = {}
    for canonical_name, aliases in key_aliases.items():
        val: Any = None
        for alias in aliases:
            if alias in source:
                val = source[alias]
                break
            if alias in metrics:
                val = metrics[alias]
                break
        if val is None:
            errors.append(
                f"metrics.json của TV3 thiếu chỉ số bắt buộc '{canonical_name}' (các khóa hỗ trợ: {aliases})"
            )
            continue
        try:
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError("non-finite")
            extracted[canonical_name] = fval
        except Exception:
            errors.append(f"Chỉ số '{canonical_name}' trong metrics.json không phải số hữu hạn: {val!r}")
    return extracted, errors


def validate_and_load_h05(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> H05Package:
    """Strictly read and validate H05 (TV3 -> TV5) clustering artifacts without ever fitting clustering."""
    canonical_cities = set(locations_df["city_id"].astype(str).tolist())
    assign_path = paths.clustering_dir / "cluster_assignments.csv"
    profiles_path = paths.clustering_dir / "cluster_profiles.csv"
    metrics_path = paths.clustering_dir / "metrics.json"

    checked_paths = {
        "cluster_assignments": str(assign_path),
        "cluster_profiles": str(profiles_path),
        "metrics": str(metrics_path),
        "figures_dir": str(paths.figures_clustering_dir),
    }
    errors: list[str] = []
    warnings: list[str] = []

    missing_files = [
        name
        for name, p in (
            ("cluster_assignments.csv", assign_path),
            ("cluster_profiles.csv", profiles_path),
            ("metrics.json", metrics_path),
        )
        if not p.is_file()
    ]
    if missing_files:
        errors.append(
            f"BLOCKED (H05 — TV3): Thiếu tệp bắt buộc tại {paths.clustering_dir}: {missing_files}. "
            "Dashboard tuyệt đối không tự fit lại clustering; yêu cầu TV3 bàn giao gói H05 đã qua TV4 review."
        )
        return H05Package(
            check=ContractCheckResult(
                package_id="H05",
                owner="TV3",
                status="BLOCKED",
                summary=f"BLOCKED — Chưa nhận đủ gói H05 từ TV3 (thiếu {', '.join(missing_files)}).",
                errors=errors,
                warnings=warnings,
                checked_paths=checked_paths,
            )
        )

    assignments_df: pd.DataFrame | None = None
    profiles_df: pd.DataFrame | None = None
    metrics_obj: dict[str, Any] | None = None
    ds_ver_found: str | None = None
    model_ver_found: str | None = None

    try:
        raw_assign = pd.read_csv(assign_path)
        missing_cols = [
            c for c in CLUSTERING_ASSIGNMENTS_REQUIRED_COLUMNS if c not in raw_assign.columns
        ]
        if missing_cols:
            errors.append(
                f"BLOCKED (H05 — TV3): cluster_assignments.csv thiếu cột bắt buộc Mục 5.3: {missing_cols}"
            )
        else:
            for non_null_col in ("dataset_version", "model_version", "city_id", "cluster_id"):
                if bool(raw_assign[non_null_col].isna().any()):
                    errors.append(
                        f"BLOCKED (H05 — TV3): cluster_assignments.csv có giá trị Null tại cột '{non_null_col}'"
                    )

            if bool(raw_assign["city_id"].duplicated().any()):
                errors.append("BLOCKED (H05 — TV3): cluster_assignments.csv bị trùng khóa city_id")

            found_cities = set(raw_assign["city_id"].dropna().astype(str).tolist())
            if found_cities != canonical_cities or len(raw_assign) != EXPECTED_CITY_COUNT:
                missing_c = sorted(canonical_cities - found_cities)
                extra_c = sorted(found_cities - canonical_cities)
                errors.append(
                    f"BLOCKED (H05 — TV3): cluster_assignments.csv phải khớp đúng 63 city_id "
                    f"(hiện có {len(raw_assign)} dòng; thiếu={missing_c[:5]}, thừa={extra_c[:5]})"
                )

            ds_vers = set(raw_assign["dataset_version"].dropna().astype(str).unique().tolist())
            if ds_vers != {expected_dataset_version}:
                errors.append(
                    f"BLOCKED (H05 — TV3): Sai dataset_version trong cluster_assignments.csv: "
                    f"kỳ vọng {expected_dataset_version!r}, nhận được {sorted(ds_vers)!r}"
                )
            else:
                ds_ver_found = expected_dataset_version

            m_vers = set(raw_assign["model_version"].dropna().astype(str).unique().tolist())
            if len(m_vers) != 1:
                errors.append(
                    f"BLOCKED (H05 — TV3): cluster_assignments.csv phải có duy nhất 1 model_version, nhận được {sorted(m_vers)!r}"
                )
            else:
                model_ver_found = next(iter(m_vers))

            # distance_to_centroid may legitimately be NA if algorithm has no centroid (task.md 5.3)
            dist_series = pd.to_numeric(raw_assign["distance_to_centroid"], errors="coerce")
            if bool((dist_series.dropna() < 0).any()):
                errors.append("BLOCKED (H05 — TV3): distance_to_centroid không được âm")
            if bool(raw_assign["distance_to_centroid"].isna().all()):
                warnings.append(
                    "Thuật toán phân cụm không sử dụng centroid (distance_to_centroid = NA theo đúng quy ước Mục 5.3)."
                )
            raw_assign = raw_assign.copy()
            raw_assign["distance_to_centroid_num"] = dist_series
            assignments_df = raw_assign
    except Exception as exc:
        errors.append(f"BLOCKED (H05 — TV3): Không đọc được cluster_assignments.csv: {exc}")

    try:
        raw_profiles = pd.read_csv(profiles_path)
        if len(raw_profiles) == 0 or "cluster_id" not in raw_profiles.columns:
            errors.append(
                "BLOCKED (H05 — TV3): cluster_profiles.csv phải không rỗng và có cột 'cluster_id'"
            )
        else:
            profiles_df = raw_profiles
    except Exception as exc:
        errors.append(f"BLOCKED (H05 — TV3): Không đọc được cluster_profiles.csv: {exc}")

    try:
        parsed_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not isinstance(parsed_metrics, dict):
            errors.append("BLOCKED (H05 — TV3): metrics.json phải là đối tượng JSON")
        else:
            m_ds = parsed_metrics.get("dataset_version")
            if m_ds != expected_dataset_version:
                errors.append(
                    f"BLOCKED (H05 — TV3): metrics.json sai dataset_version ({m_ds!r} != {expected_dataset_version!r})"
                )
            m_mv = parsed_metrics.get("model_version")
            if not isinstance(m_mv, str) or not m_mv.strip():
                errors.append("BLOCKED (H05 — TV3): metrics.json thiếu trường 'model_version'")
            elif model_ver_found is not None and m_mv != model_ver_found:
                errors.append(
                    f"BLOCKED (H05 — TV3): Lệch model_version giữa cluster_assignments.csv ({model_ver_found!r}) "
                    f"và metrics.json ({m_mv!r})"
                )
            extracted_scores, metric_errs = _extract_clustering_metrics_summary(parsed_metrics)
            errors.extend([f"BLOCKED (H05 — TV3): {e}" for e in metric_errs])
            parsed_metrics = dict(parsed_metrics)
            parsed_metrics["_normalized_scores"] = extracted_scores
            metrics_obj = parsed_metrics
    except Exception as exc:
        errors.append(f"BLOCKED (H05 — TV3): Không đọc được metrics.json: {exc}")

    if assignments_df is not None and profiles_df is not None and not errors:
        assign_clusters = set(assignments_df["cluster_id"].astype(str).unique())
        prof_clusters = set(profiles_df["cluster_id"].astype(str).unique())
        if not assign_clusters.issubset(prof_clusters):
            missing_cl = sorted(assign_clusters - prof_clusters)
            errors.append(
                f"BLOCKED (H05 — TV3): cluster_profiles.csv thiếu thông tin cho cluster_id: {missing_cl}"
            )

    figures = (
        sorted(paths.figures_clustering_dir.glob("*.png"))
        if paths.figures_clustering_dir.is_dir()
        else []
    )

    if errors or assignments_df is None or profiles_df is None or metrics_obj is None:
        return H05Package(
            check=ContractCheckResult(
                package_id="H05",
                owner="TV3",
                status="BLOCKED",
                summary="BLOCKED — Gói H05 (Chủ gói: TV3) không hợp lệ; đã từ chối tích hợp để bảo toàn hợp đồng.",
                errors=errors,
                warnings=warnings,
                checked_paths=checked_paths,
            ),
            figures=figures,
        )

    # Check shared ERA5 grid consistency across the 3 duplicate grid pairs
    city_to_cluster = dict(
        zip(assignments_df["city_id"].astype(str), assignments_df["cluster_id"].astype(str))
    )
    for city_a, info in DUPLICATE_GRID_MAP.items():
        city_b = info["partner_city_id"]
        if city_a < city_b and city_to_cluster.get(city_a) != city_to_cluster.get(city_b):
            warnings.append(
                f"Cảnh báo 60 ô lưới: Cặp tỉnh dùng chung ô lưới ERA5 ({city_a}, {city_b}) "
                f"đang có cluster_id khác nhau ({city_to_cluster.get(city_a)} vs {city_to_cluster.get(city_b)}). "
                "Cần kiểm tra lại xem TV3 có vô tình đưa biến địa lý/hành chính vào feature phân cụm không."
            )

    joined_df = locations_df.merge(
        assignments_df, on="city_id", how="inner", validate="one_to_one"
    )
    n_clusters = int(assignments_df["cluster_id"].nunique())
    check = ContractCheckResult(
        package_id="H05",
        owner="TV3",
        status="READY",
        summary=(
            f"H05 HỢP LỆ — Đã join 63/63 tỉnh ({n_clusters} cụm khí hậu, "
            f"model_version={model_ver_found}), không fit lại mô hình."
        ),
        dataset_version=ds_ver_found,
        model_version=model_ver_found,
        warnings=warnings,
        checked_paths=checked_paths,
        details={
            "n_clusters": n_clusters,
            "figure_count": len(figures),
            "scores": metrics_obj.get("_normalized_scores", {}),
        },
    )
    return H05Package(
        check=check,
        assignments_df=assignments_df,
        joined_cities_df=joined_df,
        profiles_df=profiles_df,
        metrics=metrics_obj,
        figures=figures,
    )


def validate_and_load_h06(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> H06Package:
    """Validate and load H06 (TV4 -> TV5) model bundle & sealed metrics using official TV4 APIs."""
    canonical_cities = set(locations_df["city_id"].astype(str).tolist())
    pred_dir = paths.prediction_dir

    # Discover figures in configured repo prediction figures dir and external work_data dir
    figures: list[Path] = []
    if paths.figures_prediction_dir.is_dir():
        figures.extend(sorted(paths.figures_prediction_dir.glob("*.png")))
    if (
        paths.external_figures_prediction_dir.is_dir()
        and paths.external_figures_prediction_dir.resolve()
        != paths.figures_prediction_dir.resolve()
    ):
        existing_names = {p.name for p in figures}
        for ext_fig in sorted(paths.external_figures_prediction_dir.glob("*.png")):
            if ext_fig.name not in existing_names:
                figures.append(ext_fig)

    checked_paths = {
        "prediction_dir": str(pred_dir),
        "bundle": str(pred_dir / "rain_model_bundle.joblib"),
        "metrics": str(pred_dir / "metrics.json"),
        "figures_dir": str(paths.figures_prediction_dir),
    }
    errors: list[str] = []
    warnings: list[str] = []

    missing_required = [
        fname for fname in H06_REQUIRED_SEALED_FILES if not (pred_dir / fname).is_file()
    ]
    if missing_required:
        errors.append(
            f"BLOCKED (H06 — TV4): Thiếu tệp artifact bắt buộc tại {pred_dir}: {missing_required}. "
            "Yêu cầu TV4 bàn giao đủ bộ 12 tệp H06 đã niêm phong (không tự huấn luyện hay chấm lại Test 2024)."
        )
        return H06Package(
            check=ContractCheckResult(
                package_id="H06",
                owner="TV4",
                status="BLOCKED",
                summary=(
                    f"BLOCKED — Chưa nhận gói artifact H06 từ TV4 tại {pred_dir} "
                    f"(đang có {len(figures)} biểu đồ báo cáo tĩnh trong repo)."
                ),
                errors=errors,
                warnings=warnings,
                checked_paths=checked_paths,
                details={"figure_count": len(figures)},
            ),
            figures=figures,
        )

    missing_optional_12 = [
        fname for fname in H06_FULL_12_FILES if not (pred_dir / fname).is_file()
    ]
    if missing_optional_12:
        warnings.append(
            f"Thư mục H06 chưa đủ trọn bộ 12 tệp mục 7.1 (thiếu tệp phụ trợ: {missing_optional_12})."
        )

    bundle: dict[str, Any] | None = None
    metrics_obj: dict[str, Any] | None = None
    try:
        bundle = load_model_bundle(
            pred_dir / "rain_model_bundle.joblib",
            expected_dataset_version=expected_dataset_version,
        )
        metrics_obj = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
        verify_bundle_matches_metrics(bundle, metrics_obj)
    except Exception as exc:
        errors.append(
            f"BLOCKED (H06 — TV4): Lỗi xác thực bundle/metrics qua API TV4: {exc}"
        )
        return H06Package(
            check=ContractCheckResult(
                package_id="H06",
                owner="TV4",
                status="BLOCKED",
                summary="BLOCKED — Gói H06 không vượt qua kiểm tra phiên bản/parity của API TV4.",
                errors=errors,
                warnings=warnings,
                checked_paths=checked_paths,
            ),
            figures=figures,
        )

    model_ver = str(bundle["model_version"])

    def _load_checked_csv(fname: str, check_cities: bool = False) -> pd.DataFrame | None:
        fpath = pred_dir / fname
        if not fpath.is_file():
            return None
        try:
            df_csv = pd.read_csv(fpath)
            if "dataset_version" in df_csv.columns:
                vers = set(df_csv["dataset_version"].dropna().astype(str).unique())
                if vers and vers != {expected_dataset_version}:
                    errors.append(
                        f"BLOCKED (H06 — TV4): {fname} sai dataset_version ({sorted(vers)!r})"
                    )
                    return None
            if "model_version" in df_csv.columns:
                mvers = set(df_csv["model_version"].dropna().astype(str).unique())
                if mvers and mvers != {model_ver}:
                    errors.append(
                        f"BLOCKED (H06 — TV4): Không được gộp metrics khác model_version trong {fname} "
                        f"({sorted(mvers)!r} != {model_ver!r})"
                    )
                    return None
            if check_cities:
                if "city_id" not in df_csv.columns or set(
                    df_csv["city_id"].dropna().astype(str)
                ) != canonical_cities:
                    errors.append(
                        f"BLOCKED (H06 — TV4): {fname} không khớp đúng 63 city_id chuẩn"
                    )
                    return None
            return df_csv
        except Exception as exc:
            errors.append(f"BLOCKED (H06 — TV4): Không đọc được {fname}: {exc}")
            return None

    by_city_df = _load_checked_csv("metrics_by_city.csv", check_cities=True)
    by_season_df = _load_checked_csv("metrics_by_season.csv")
    by_region_df = _load_checked_csv("metrics_by_region.csv")
    grid60_df = _load_checked_csv("metrics_60_grids.csv")

    val_comp_df: pd.DataFrame | None = None
    if (pred_dir / "validation_comparison.csv").is_file():
        try:
            val_comp_df = pd.read_csv(pred_dir / "validation_comparison.csv")
        except Exception as exc:
            warnings.append(f"Không đọc được validation_comparison.csv: {exc}")

    thr_sweep_df: pd.DataFrame | None = None
    if (pred_dir / "threshold_sweep_val.csv").is_file():
        try:
            thr_sweep_df = pd.read_csv(pred_dir / "threshold_sweep_val.csv")
        except Exception as exc:
            warnings.append(f"Không đọc được threshold_sweep_val.csv: {exc}")

    inf_last_day_df: pd.DataFrame | None = None
    if (pred_dir / "inference_2024_12_31_features.parquet").is_file():
        try:
            inf_last_day_df = pd.read_parquet(
                pred_dir / "inference_2024_12_31_features.parquet"
            )
        except Exception as exc:
            warnings.append(f"Không đọc được inference_2024_12_31_features.parquet: {exc}")

    locked_sel: dict[str, Any] | None = None
    if (pred_dir / "locked_selection.json").is_file():
        try:
            locked_sel = json.loads(
                (pred_dir / "locked_selection.json").read_text(encoding="utf-8")
            )
        except Exception as exc:
            warnings.append(f"Không đọc được locked_selection.json: {exc}")

    if errors:
        return H06Package(
            check=ContractCheckResult(
                package_id="H06",
                owner="TV4",
                status="BLOCKED",
                summary="BLOCKED — Phát hiện xung đột phiên bản/khóa tỉnh trong các bảng metrics của H06.",
                errors=errors,
                warnings=warnings,
                checked_paths=checked_paths,
            ),
            figures=figures,
        )

    check = ContractCheckResult(
        package_id="H06",
        owner="TV4",
        status="READY",
        summary=(
            f"H06 HỢP LỆ — Đã xác thực bundle & metrics ({model_ver}, "
            f"threshold={float(bundle['threshold']):.2f}, {len(bundle['feature_names'])} đặc trưng)."
        ),
        dataset_version=expected_dataset_version,
        model_version=model_ver,
        warnings=warnings,
        checked_paths=checked_paths,
        details={
            "threshold": float(bundle["threshold"]),
            "feature_count": len(bundle["feature_names"]),
            "present_files_of_12": 12 - len(missing_optional_12),
            "figure_count": len(figures),
        },
    )
    return H06Package(
        check=check,
        bundle=bundle,
        metrics=metrics_obj,
        metrics_by_city_df=by_city_df,
        metrics_by_season_df=by_season_df,
        metrics_by_region_df=by_region_df,
        metrics_60_grids_df=grid60_df,
        validation_comparison_df=val_comp_df,
        threshold_sweep_df=thr_sweep_df,
        inference_last_day_df=inf_last_day_df,
        locked_selection=locked_sel,
        figures=figures,
    )


def load_prediction_daily_input(
    dataset_path: Path,
    canonical_cities: set[str],
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> pd.DataFrame:
    """Load TV2's 35-column daily_prediction_dataset.parquet for 8-day window slicing."""
    target = Path(dataset_path)
    if not target.is_file():
        raise FileNotFoundError(
            f"BLOCKED (H03/H06): Thiếu tệp dữ liệu lịch sử ngày để tạo cửa sổ 8 ngày suy luận tại {target}"
        )
    df = pd.read_parquet(target)
    missing = [c for c in TV2_PREDICTION_DATASET_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"BLOCKED (H03): daily_prediction_dataset.parquet thiếu cột theo hợp đồng 35 cột: {missing}"
        )
    vers = set(df["dataset_version"].dropna().astype(str).unique())
    if vers != {expected_dataset_version}:
        raise ValueError(
            f"BLOCKED (H03): daily_prediction_dataset.parquet sai dataset_version: {sorted(vers)!r}"
        )
    cities = set(df["city_id"].dropna().astype(str).unique())
    if not cities.issubset(canonical_cities):
        raise ValueError("BLOCKED (H03): daily_prediction_dataset.parquet chứa city_id lạ")
    out = df.copy()
    date_col = "obs_date" if "obs_date" in out.columns else "date"
    out["date_norm"] = pd.to_datetime(out[date_col]).dt.date
    return out


def run_single_city_offline_inference(
    bundle: dict[str, Any],
    df_prediction_daily: pd.DataFrame,
    city_id: str,
    obs_date: date,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> SingleCityInferenceResult:
    """Slice exact 8-day single-city history and invoke official TV4 inference APIs."""
    if type(obs_date) is not date:
        raise ValueError(f"obs_date phải là kiểu datetime.date, nhận được {type(obs_date).__name__}")

    feat_names = list(bundle["feature_names"])
    feature_set: Literal["core", "extended"] = (
        "extended" if len(feat_names) > 50 else "core"
    )

    work = df_prediction_daily
    date_col = "date_norm" if "date_norm" in work.columns else (
        "obs_date" if "obs_date" in work.columns else "date"
    )
    city_rows = work.loc[work["city_id"] == city_id].copy()
    if len(city_rows) == 0:
        raise ValueError(f"Không tìm thấy dữ liệu lịch sử cho tỉnh city_id={city_id!r}")

    city_rows["_obs_d"] = pd.to_datetime(city_rows[date_col]).dt.date
    start_date = obs_date - timedelta(days=HISTORY_WINDOW_DAYS)
    window_df = (
        city_rows.loc[(city_rows["_obs_d"] >= start_date) & (city_rows["_obs_d"] <= obs_date)]
        .drop(columns=[c for c in ("date_norm", "_obs_d") if c in city_rows.columns or c == "_obs_d"])
        .sort_values("date" if "date" in city_rows.columns else "obs_date")
        .reset_index(drop=True)
    )

    # Strip label/split columns before calling feature builder so no label ever touches inference path
    drop_forbidden = [
        c
        for c in ("rain_tomorrow", "rain_tomorrow_precip_mm", "split")
        if c in window_df.columns
    ]
    clean_history = window_df.drop(columns=drop_forbidden)

    feature_row = build_single_city_inference_row(
        clean_history,
        city_id=city_id,
        obs_date=obs_date,
        expected_dataset_version=expected_dataset_version,
        feature_set=feature_set,
        feature_names=feat_names,
        require_full_24h=True,
    )
    pred_df = predict_rain(
        bundle,
        feature_row,
        expected_dataset_version=expected_dataset_version,
        reject_forbidden_cols=True,
        allow_extra_cols=False,
    )

    prob_rain = float(pred_df.loc[0, "prob_rain"])
    pred_rain = int(pred_df.loc[0, "pred_rain"])
    threshold = float(pred_df.loc[0, "threshold"])
    target_d = obs_date + timedelta(days=1)

    low_u, high_u = UNCERTAINTY_BAND
    in_uncertainty = low_u <= prob_rain <= high_u
    is_oos = obs_date >= OUT_OF_SAMPLE_OBS_DATE
    shared_info = DUPLICATE_GRID_MAP.get(city_id)

    warn_list: list[str] = []
    if is_oos:
        warn_list.append(
            f"CẢNH BÁO NGOẠI MẪU (Out-of-sample): Ngày quan sát {obs_date.isoformat()} dự báo cho "
            f"ngày mục tiêu {target_d.isoformat()} nằm ngoài phạm vi snapshot 2010–2024 (không có nhãn thực tế). "
            "Kết quả chỉ dùng để minh họa suy luận, tuyệt đối không dùng để tuyên bố độ chính xác."
        )
    if in_uncertainty:
        warn_list.append(
            f"CẢNH BÁO BẤT ĐỊNH CẬN NGƯỠNG: Xác suất mưa {prob_rain:.1%} nằm trong dải [{low_u:.0%}, {high_u:.0%}] "
            f"quanh ngưỡng quyết định {threshold:.0%} (vùng tập trung 32,48% tổng lỗi trên Test 2024)."
        )
    if shared_info is not None:
        warn_list.append(
            f"LƯU Ý LƯỚI ERA5 (60 ô lưới / 63 tỉnh): Địa điểm '{city_id}' dùng chung ô lưới ERA5 "
            f"({shared_info['grid_coord']}) với '{shared_info['partner_city_id']}', nên chuỗi khí tượng đầu vào trùng nhau."
        )

    return SingleCityInferenceResult(
        prediction_df=pred_df,
        history_8d_df=window_df,
        feature_row_df=feature_row,
        city_id=city_id,
        obs_date=obs_date,
        target_date=target_d,
        prob_rain=prob_rain,
        pred_rain=pred_rain,
        threshold=threshold,
        dataset_version=str(pred_df.loc[0, "dataset_version"]),
        model_version=str(pred_df.loc[0, "model_version"]),
        is_within_uncertainty_band=in_uncertainty,
        is_out_of_sample=is_oos,
        shared_grid_info=shared_info,
        warnings=warn_list,
    )


def run_batch_feature_offline_inference(
    bundle: dict[str, Any],
    df_features: pd.DataFrame,
    locations_df: pd.DataFrame,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> pd.DataFrame:
    """Run offline batch inference on precomputed feature rows (e.g. inference_2024_12_31_features.parquet)."""
    work = df_features.copy()
    # Keep only bundle features + allowed passthrough keys (`dataset_version`, `city_id`, `obs_date`, `target_date`)
    keep_cols = [
        c
        for c in ("dataset_version", "city_id", "obs_date", "target_date")
        if c in work.columns
    ] + list(bundle["feature_names"])
    missing = [c for c in bundle["feature_names"] if c not in work.columns]
    if missing:
        raise ValueError(f"Bảng đặc trưng suy luận thiếu cột bắt buộc: {missing[:5]}")

    preds = predict_rain(
        bundle,
        work[keep_cols],
        expected_dataset_version=expected_dataset_version,
        reject_forbidden_cols=True,
        allow_extra_cols=False,
    )
    low_u, high_u = UNCERTAINTY_BAND
    enriched = preds.merge(
        locations_df[
            [
                "city_id",
                "display_name",
                "province_name",
                "region",
                "latitude",
                "longitude",
                "geojson_name",
                "shares_era5_grid",
                "shared_grid_partner",
            ]
        ],
        on="city_id",
        how="left",
    )
    enriched["in_uncertainty_band"] = (enriched["prob_rain"] >= low_u) & (
        enriched["prob_rain"] <= high_u
    )
    if "obs_date" in enriched.columns:
        obs_d = pd.to_datetime(enriched["obs_date"]).dt.date
        enriched["is_out_of_sample"] = obs_d >= OUT_OF_SAMPLE_OBS_DATE
    else:
        enriched["is_out_of_sample"] = False
    return enriched.sort_values("prob_rain", ascending=False).reset_index(drop=True)
