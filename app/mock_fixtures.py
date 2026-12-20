"""Deterministic schema-compliant mock fixtures for TV5 UI skeleton mode & tests.

Per task.md section 10.3 (UI-01..02) & 10.4:
- NEVER activated automatically when real handoff packages are missing.
- Only used when the user explicitly toggles Mock Demo Mode in the UI or in unit tests.
- Every mock package carries `status="MOCK"`, `is_mock=True`, and `MOCK_BANNER_TEXT`.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from app.config import (
    EXPECTED_DATASET_VERSION,
    MOCK_BANNER_TEXT,
    DashboardPaths,
)
from app.contracts import (
    ContractCheckResult,
    H04Package,
    H05Package,
    H06Package,
    verify_bundle_matches_metrics,
)
from src.prediction.config import FEATURE_SET_COLUMNS
from src.prediction.features import build_prediction_features
from src.prediction.labeling import build_strict_next_day_label

MOCK_MODEL_VERSION: str = "MOCK_DEMO_ONLY__dt_synthetic_v0_DO_NOT_REPORT"
MOCK_CLUSTER_MODEL_VERSION: str = "MOCK_DEMO_ONLY__kmeans_k5_synthetic_v0_DO_NOT_REPORT"


def build_mock_daily_and_prediction_frames(
    locations_df: pd.DataFrame,
    num_days: int = 45,
    end_date: date = date(2024, 12, 31),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 22-col weather_daily and 35-col daily_prediction_dataset for all 63 provinces."""
    rng = np.random.default_rng(seed)
    dates = [end_date - timedelta(days=offset) for offset in range(num_days - 1, -1, -1)]

    # Respect 3 duplicate ERA5 grid pairs by generating per (latitude, longitude) grid cell
    loc_sorted = locations_df.sort_values("city_id").reset_index(drop=True)
    grid_cache: dict[tuple[float, float], dict[str, np.ndarray]] = {}

    rows_22: list[pd.DataFrame] = []
    rows_35: list[pd.DataFrame] = []

    doy_arr = np.array([d.timetuple().tm_yday for d in dates], dtype=np.int32)
    month_arr = np.array([d.month for d in dates], dtype=np.int32)
    quarter_arr = np.array([((m - 1) // 3) + 1 for m in month_arr], dtype=np.int32)
    year_arr = np.array([d.year for d in dates], dtype=np.int32)

    for row in loc_sorted.itertuples(index=False):
        grid_key = (float(row.latitude), float(row.longitude))
        if grid_key not in grid_cache:
            base_temp = 29.0 - 0.35 * (float(row.latitude) - 10.0) - 0.005 * float(row.elevation)
            t_mean = base_temp + 2.0 * np.sin(2.0 * np.pi * doy_arr / 365.0) + rng.normal(0.0, 0.8, num_days)
            dtr = np.clip(5.5 + rng.normal(0.0, 0.9, num_days), 1.5, 12.0)
            t_min = t_mean - 0.5 * dtr
            t_max = t_mean + 0.5 * dtr
            rh = np.clip(78.0 + rng.normal(0.0, 7.0, num_days), 35.0, 100.0)
            precip = np.where(
                rng.uniform(0.0, 1.0, num_days) < 0.52,
                np.round(rng.gamma(2.0, 5.5, num_days), 2),
                0.0,
            )
            p_hours = np.where(precip >= 0.1, np.clip(np.round(precip / 2.2), 1, 24), 0.0)
            w_max = np.clip(14.0 + rng.normal(0.0, 4.0, num_days), 2.0, 55.0)
            w_dir = np.mod(65.0 + rng.normal(0.0, 35.0, num_days), 360.0)
            rad = np.deg2rad(w_dir)
            p_surf = np.clip(1012.0 - 0.11 * float(row.elevation) + rng.normal(0.0, 2.0, num_days), 850.0, 1035.0)
            cloud = np.clip(55.0 + 0.35 * (rh - 70.0) + rng.normal(0.0, 10.0, num_days), 0.0, 100.0)
            dew_dep = np.clip((100.0 - rh) * 0.18, 0.1, 15.0)
            grid_cache[grid_key] = {
                "t_mean": t_mean,
                "t_min": t_min,
                "t_max": t_max,
                "rh": rh,
                "precip": precip,
                "p_hours": p_hours,
                "w_max": w_max,
                "w_dir": w_dir,
                "w_sin": np.sin(rad),
                "w_cos": np.cos(rad),
                "p_surf": p_surf,
                "cloud": cloud,
                "dew": t_mean - dew_dep,
                "dew_dep": dew_dep,
                "p_msl": np.clip(1013.0 + rng.normal(0.0, 2.2, num_days), 995.0, 1030.0),
                "w_mean": np.clip(w_max * 0.62, 1.0, 45.0),
                "cape": np.clip(450.0 + 25.0 * precip + rng.normal(0.0, 80.0, num_days), 0.0, 4500.0),
                "tcwv": np.clip(42.0 + 0.3 * rh - 20.0 + rng.normal(0.0, 3.0, num_days), 12.0, 75.0),
                "ssrd": np.clip(18.5 - 0.08 * cloud + rng.normal(0.0, 1.5, num_days), 2.0, 28.0),
            }

        g = grid_cache[grid_key]
        df22 = pd.DataFrame(
            {
                "dataset_version": EXPECTED_DATASET_VERSION,
                "city_id": str(row.city_id),
                "date": dates,
                "latitude": float(row.latitude),
                "longitude": float(row.longitude),
                "elevation": float(row.elevation),
                "region": str(row.region),
                "temperature_mean": g["t_mean"],
                "temperature_min": g["t_min"],
                "temperature_max": g["t_max"],
                "relative_humidity_mean": g["rh"],
                "precipitation_sum": g["precip"],
                "precipitation_hours": g["p_hours"],
                "wind_speed_max": g["w_max"],
                "wind_direction": g["w_dir"],
                "wind_sin": g["w_sin"],
                "wind_cos": g["w_cos"],
                "pressure_mean": g["p_surf"],
                "cloud_cover_mean": g["cloud"],
                "month": month_arr,
                "quarter": quarter_arr,
                "day_of_year": doy_arr,
            }
        )
        rows_22.append(df22)

        next_precip = np.append(g["precip"][1:], np.nan)
        rain_tom = pd.array(
            [pd.NA if np.isnan(v) else int(v >= 1.0) for v in next_precip],
            dtype="Int8",
        )
        df35 = df22.assign(
            year=year_arr,
            dewpoint_mean=g["dew"],
            dewpoint_depression=g["dew_dep"],
            pressure_msl_mean=g["p_msl"],
            wind_speed_mean_kmh=g["w_mean"],
            cape_max=g["cape"],
            tcwv_mean=g["tcwv"],
            solar_radiation_sum_mj=g["ssrd"],
            hours_in_day=24,
            rain_today=(g["precip"] >= 1.0).astype(np.int8),
            rain_tomorrow_precip_mm=next_precip,
            rain_tomorrow=rain_tom,
            split=["test" if d.year == 2024 else "validation" for d in dates],
        )
        rows_35.append(df35)

    return (
        pd.concat(rows_22, ignore_index=True),
        pd.concat(rows_35, ignore_index=True),
    )


def build_mock_h04_package(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    real_h04: H04Package | None = None,
) -> tuple[H04Package, pd.DataFrame]:
    """Create schema-compliant MOCK H04 package + 35-col daily prediction history."""
    daily_22, daily_35 = build_mock_daily_and_prediction_frames(locations_df)
    check = ContractCheckResult(
        package_id="H04",
        owner="TV2",
        status="MOCK",
        is_mock=True,
        dataset_version=EXPECTED_DATASET_VERSION,
        summary=MOCK_BANNER_TEXT,
        warnings=[MOCK_BANNER_TEXT],
        details={"daily_rows": len(daily_22), "is_mock": True},
    )
    pkg = H04Package(
        check=check,
        daily_df=daily_22,
        climate_profiles_df=real_h04.climate_profiles_df if real_h04 else None,
        quality_report=real_h04.quality_report if real_h04 else None,
        location_coverage_df=real_h04.location_coverage_df if real_h04 else None,
        split_summary_df=real_h04.split_summary_df if real_h04 else None,
        dq_figures=real_h04.dq_figures if real_h04 else [],
        eda_figures=real_h04.eda_figures if real_h04 else [],
        interactive_map_html=real_h04.interactive_map_html if real_h04 else None,
    )
    return pkg, daily_35


def build_mock_h05_package(locations_df: pd.DataFrame) -> H05Package:
    """Create schema-compliant MOCK H05 clustering package (strictly read-only table structure)."""
    loc = locations_df.sort_values("city_id").reset_index(drop=True)
    # Assign deterministic synthetic cluster IDs purely from latitude/elevation buckets (respecting 60 grids)
    cluster_ids: list[int] = []
    dists: list[float] = []
    for row in loc.itertuples(index=False):
        if float(row.elevation) >= 500.0:
            cid = 0
            dist = 1.42
        elif float(row.latitude) >= 20.0:
            cid = 1
            dist = 1.18
        elif float(row.latitude) >= 15.0:
            cid = 2
            dist = 1.65
        elif float(row.latitude) >= 11.5:
            cid = 3
            dist = 1.31
        else:
            cid = 4
            dist = 0.94
        cluster_ids.append(cid)
        dists.append(dist)

    assignments_df = pd.DataFrame(
        {
            "dataset_version": EXPECTED_DATASET_VERSION,
            "model_version": MOCK_CLUSTER_MODEL_VERSION,
            "city_id": loc["city_id"].astype(str),
            "cluster_id": cluster_ids,
            "distance_to_centroid": dists,
            "distance_to_centroid_num": dists,
        }
    )
    profiles_df = pd.DataFrame(
        [
            {
                "cluster_id": 0,
                "cluster_label": "[MOCK] Cụm Mẫu 0 — Cao nguyên & Vùng núi cao",
                "city_count": int((assignments_df["cluster_id"] == 0).sum()),
                "temp_mean_annual": 21.1,
                "precip_annual_mean_mm": 2150.0,
                "humidity_mean_annual": 83.2,
                "temp_annual_range": 10.4,
                "description": "Dữ liệu giả lập kiểm thử UI skeleton — chờ gói H05 thật từ TV3.",
            },
            {
                "cluster_id": 1,
                "cluster_label": "[MOCK] Cụm Mẫu 1 — Gió mùa Đông Bắc có mùa Đông lạnh",
                "city_count": int((assignments_df["cluster_id"] == 1).sum()),
                "temp_mean_annual": 24.2,
                "precip_annual_mean_mm": 1920.0,
                "humidity_mean_annual": 80.5,
                "temp_annual_range": 13.1,
                "description": "Dữ liệu giả lập kiểm thử UI skeleton — chờ gói H05 thật từ TV3.",
            },
            {
                "cluster_id": 2,
                "cluster_label": "[MOCK] Cụm Mẫu 2 — Duyên hải mưa Thu–Đông",
                "city_count": int((assignments_df["cluster_id"] == 2).sum()),
                "temp_mean_annual": 25.4,
                "precip_annual_mean_mm": 2580.0,
                "humidity_mean_annual": 82.1,
                "temp_annual_range": 8.9,
                "description": "Dữ liệu giả lập kiểm thử UI skeleton — chờ gói H05 thật từ TV3.",
            },
            {
                "cluster_id": 3,
                "cluster_label": "[MOCK] Cụm Mẫu 3 — Duyên hải Nam Trung Bộ ít mưa",
                "city_count": int((assignments_df["cluster_id"] == 3).sum()),
                "temp_mean_annual": 26.7,
                "precip_annual_mean_mm": 1580.0,
                "humidity_mean_annual": 78.4,
                "temp_annual_range": 5.2,
                "description": "Dữ liệu giả lập kiểm thử UI skeleton — chờ gói H05 thật từ TV3.",
            },
            {
                "cluster_id": 4,
                "cluster_label": "[MOCK] Cụm Mẫu 4 — Nhiệt đới gió mùa Nam Bộ",
                "city_count": int((assignments_df["cluster_id"] == 4).sum()),
                "temp_mean_annual": 27.8,
                "precip_annual_mean_mm": 1980.0,
                "humidity_mean_annual": 80.9,
                "temp_annual_range": 2.9,
                "description": "Dữ liệu giả lập kiểm thử UI skeleton — chờ gói H05 thật từ TV3.",
            },
        ]
    )
    metrics_dict: dict[str, Any] = {
        "dataset_version": EXPECTED_DATASET_VERSION,
        "model_version": MOCK_CLUSTER_MODEL_VERSION,
        "algorithm": "KMeans (MOCK SKELETON)",
        "n_clusters": 5,
        "random_seed": 42,
        "scaler": "StandardScaler (MOCK)",
        "silhouette": 0.412,
        "davies_bouldin": 0.945,
        "calinski_harabasz": 46.8,
        "_normalized_scores": {
            "silhouette": 0.412,
            "davies_bouldin": 0.945,
            "calinski_harabasz": 46.8,
        },
        "note": MOCK_BANNER_TEXT,
    }
    joined_df = loc.merge(assignments_df, on="city_id", how="inner", validate="one_to_one")
    return H05Package(
        check=ContractCheckResult(
            package_id="H05",
            owner="TV3",
            status="MOCK",
            is_mock=True,
            dataset_version=EXPECTED_DATASET_VERSION,
            model_version=MOCK_CLUSTER_MODEL_VERSION,
            summary=MOCK_BANNER_TEXT,
            warnings=[MOCK_BANNER_TEXT],
            details={"n_clusters": 5, "is_mock": True},
        ),
        assignments_df=assignments_df,
        joined_cities_df=joined_df,
        profiles_df=profiles_df,
        metrics=metrics_dict,
        figures=[],
    )


def build_mock_h06_package(
    locations_df: pd.DataFrame,
    daily_35_df: pd.DataFrame,
    existing_figures: list[Path] | None = None,
) -> H06Package:
    """Create a lightweight schema-compliant MOCK H06 bundle that exercises official TV4 APIs."""
    feat_names = list(FEATURE_SET_COLUMNS["extended"])
    labeled_35 = build_strict_next_day_label(daily_35_df)
    feat_df = build_prediction_features(
        labeled_35, feature_set="extended", include_label_cols=True
    )
    trainable = feat_df.loc[
        feat_df["history_complete"]
        & feat_df["features_all_finite"]
        & feat_df["rain_tomorrow"].notna()
    ].reset_index(drop=True)

    x_frame = trainable[feat_names].astype(np.float64)
    y_vec = trainable["rain_tomorrow"].astype(int).to_numpy()
    if len(np.unique(y_vec)) < 2:
        y_vec[0] = 0
        y_vec[-1] = 1

    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
    clf.fit(x_frame, y_vec)
    preproc = FunctionTransformer(validate=False)
    preproc.fit(x_frame)

    bundle: dict[str, Any] = {
        "schema_version": "1.0",
        "model": clf,
        "preprocessor": preproc,
        "feature_set_name": "extended",
        "feature_names": feat_names,
        "threshold": 0.46,
        "dataset_version": EXPECTED_DATASET_VERSION,
        "model_version": MOCK_MODEL_VERSION,
        "created_at": "2026-12-19T00:00:00+00:00",
    }
    metrics_obj: dict[str, Any] = {
        "dataset_version": EXPECTED_DATASET_VERSION,
        "model_version": MOCK_MODEL_VERSION,
        "threshold": 0.46,
        "precision": 0.7500,
        "recall": 0.8000,
        "f1": 0.7742,
        "pr_auc": 0.8100,
        "roc_auc": 0.7900,
        "accuracy": 0.7600,
        "brier_score": 0.1750,
        "confusion_matrix": {"tn": 120, "fp": 40, "fn": 30, "tp": 150},
        "note": MOCK_BANNER_TEXT,
    }
    verify_bundle_matches_metrics(bundle, metrics_obj)

    last_day_rows = feat_df.loc[feat_df["obs_date"] == date(2024, 12, 31)].copy()
    inf_cols = ["dataset_version", "city_id", "obs_date", "target_date"] + feat_names
    inf_last_day = last_day_rows[inf_cols].reset_index(drop=True)

    loc_sorted = locations_df.sort_values("city_id").reset_index(drop=True)
    by_city_df = pd.DataFrame(
        {
            "dataset_version": EXPECTED_DATASET_VERSION,
            "model_version": MOCK_MODEL_VERSION,
            "city_id": loc_sorted["city_id"],
            "region": loc_sorted["region"],
            "f1": 0.77,
            "pr_auc": 0.81,
            "roc_auc": 0.79,
            "precision": 0.75,
            "recall": 0.80,
            "brier_score": 0.175,
        }
    )
    by_season_df = pd.DataFrame(
        [
            {"season": s, "f1": 0.77, "pr_auc": 0.81, "roc_auc": 0.79, "precision": 0.75, "recall": 0.80}
            for s in ("DJF", "MAM", "JJA", "SON")
        ]
    )
    by_region_df = (
        loc_sorted[["region"]]
        .drop_duplicates()
        .assign(f1=0.77, pr_auc=0.81, roc_auc=0.79, precision=0.75, recall=0.80)
        .reset_index(drop=True)
    )
    grid60_df = pd.DataFrame(
        [
            {"scheme": "all_63_provinces_mock", "pr_auc": 0.81, "roc_auc": 0.79, "f1": 0.7742},
            {"scheme": "sample_weight_60_grids_mock", "pr_auc": 0.81, "roc_auc": 0.79, "f1": 0.7745},
        ]
    )

    return H06Package(
        check=ContractCheckResult(
            package_id="H06",
            owner="TV4",
            status="MOCK",
            is_mock=True,
            dataset_version=EXPECTED_DATASET_VERSION,
            model_version=MOCK_MODEL_VERSION,
            summary=MOCK_BANNER_TEXT,
            warnings=[MOCK_BANNER_TEXT],
            details={"threshold": 0.46, "feature_count": len(feat_names), "is_mock": True},
        ),
        bundle=bundle,
        metrics=metrics_obj,
        metrics_by_city_df=by_city_df,
        metrics_by_season_df=by_season_df,
        metrics_by_region_df=by_region_df,
        metrics_60_grids_df=grid60_df,
        inference_last_day_df=inf_last_day,
        figures=list(existing_figures or []),
    )
