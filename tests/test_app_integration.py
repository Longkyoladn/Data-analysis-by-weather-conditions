"""Unit and integration tests for TV5 Dashboard contracts, mock mode, and handoff CLI.

Covers:
1. Configuration & file/directory cache fingerprints (`app.config`)
2. Canonical 63-province locations & GeoJSON catalog (`load_locations_catalog`)
3. Explicit BLOCKED policy when artifacts are missing (no silent mock fallback)
4. H04 daily 22-column contract & physical invariants (`validate_and_load_h04`)
5. H05 clustering contract, centroid-free NA support, & 60-grid warning (`validate_and_load_h05`)
6. H06 sealed model bundle contract & offline inference wrappers (`validate_and_load_h06`,
   `run_single_city_offline_inference`, `run_batch_feature_offline_inference`)
7. Mock Demo Mode labeling (`app.mock_fixtures`) & TV5 handoff CLI (`scripts.verify_tv5_handoffs`)

Never touches `../_work_data/holdout_receipt_registry` or runs real holdout evaluation.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (  # noqa: E402
    DAILY_CONTRACT_COLUMNS,
    EXPECTED_CITY_COUNT,
    EXPECTED_DATASET_VERSION,
    MOCK_BANNER_TEXT,
    DashboardPaths,
    dir_fingerprint,
    file_fingerprint,
)
from app.contracts import (  # noqa: E402
    compute_sha256,
    load_locations_catalog,
    run_batch_feature_offline_inference,
    run_single_city_offline_inference,
    validate_and_load_h04,
    validate_and_load_h05,
    validate_and_load_h06,
)
from app.mock_fixtures import (  # noqa: E402
    build_mock_daily_and_prediction_frames,
    build_mock_h04_package,
    build_mock_h05_package,
    build_mock_h06_package,
)
import scripts.verify_tv5_handoffs as handoff_cli  # noqa: E402
from src.prediction.artifacts import predict_rain, save_model_bundle  # noqa: E402

EXPECTED_SHARED_GRID_CITIES: set[str] = {
    "binh_duong",
    "dong_nai",
    "nam_dinh",
    "thai_binh",
    "phu_tho",
    "vinh_phuc",
}


# ---------------------------------------------------------------------------
# Shared lightweight synthetic fixtures (module-scoped for fast execution)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def locations_and_geojson() -> tuple[pd.DataFrame, dict[str, Any]]:
    defaults = DashboardPaths()
    loc_df, gj = load_locations_catalog(defaults.locations_path, defaults.geojson_path)
    assert gj is not None
    return loc_df, gj


@pytest.fixture(scope="module")
def synthetic_30d_frames(
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """30-day multi-city 22-col weather_daily and 35-col daily_prediction_dataset ending 2024-12-31."""
    loc_df, _ = locations_and_geojson
    return build_mock_daily_and_prediction_frames(
        loc_df,
        num_days=30,
        end_date=date(2024, 12, 31),
        seed=123,
    )


@pytest.fixture(scope="module")
def synthetic_h06_template(
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> dict[str, Any]:
    """Build a valid schema-compliant synthetic model bundle and breakdown tables in memory."""
    loc_df, _ = locations_and_geojson
    _, daily_35 = synthetic_30d_frames
    mock_h06 = build_mock_h06_package(loc_df, daily_35)
    assert mock_h06.bundle is not None
    assert mock_h06.metrics is not None
    assert mock_h06.metrics_by_city_df is not None
    assert mock_h06.metrics_by_season_df is not None
    assert mock_h06.metrics_by_region_df is not None
    assert mock_h06.metrics_60_grids_df is not None
    assert mock_h06.inference_last_day_df is not None

    model_version = "rf_extended_test_fixture_v1"
    bundle = dict(mock_h06.bundle)
    bundle["model_version"] = model_version

    metrics = dict(mock_h06.metrics)
    metrics["model_version"] = model_version
    metrics.pop("note", None)

    by_city = mock_h06.metrics_by_city_df.copy()
    by_city["model_version"] = model_version

    return {
        "bundle": bundle,
        "metrics": metrics,
        "metrics_by_city": by_city,
        "metrics_by_season": mock_h06.metrics_by_season_df.copy(),
        "metrics_by_region": mock_h06.metrics_by_region_df.copy(),
        "metrics_60_grids": mock_h06.metrics_60_grids_df.copy(),
        "inference_last_day": mock_h06.inference_last_day_df.copy(),
    }


def _make_isolated_paths(tmp_path: Path) -> DashboardPaths:
    """Create isolated DashboardPaths rooted under tmp_path while pointing to real configs."""
    defaults = DashboardPaths()
    repo_meta = tmp_path / "repo_meta"
    processed = tmp_path / "processed"
    clustering = tmp_path / "clustering"
    prediction = tmp_path / "prediction"
    figs_dq = tmp_path / "figures_dq"
    figs_eda = tmp_path / "figures_eda"
    figs_clu = tmp_path / "figures_clu"
    figs_pred = tmp_path / "figures_pred"
    for d in (
        repo_meta,
        processed,
        clustering,
        prediction,
        figs_dq,
        figs_eda,
        figs_clu,
        figs_pred,
    ):
        d.mkdir(parents=True, exist_ok=True)
    return DashboardPaths(
        locations_path=defaults.locations_path,
        geojson_path=defaults.geojson_path,
        repo_meta_dir=repo_meta,
        processed_dir=processed,
        clustering_dir=clustering,
        prediction_dir=prediction,
        figures_dq_dir=figs_dq,
        figures_eda_dir=figs_eda,
        figures_clustering_dir=figs_clu,
        figures_prediction_dir=figs_pred,
        external_figures_prediction_dir=figs_pred,
    )


def _write_valid_h04(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    daily_22_df: pd.DataFrame,
) -> None:
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    daily_22_df.to_parquet(paths.weather_daily_path, index=False)
    (paths.processed_dir / "quality_report.json").write_text(
        json.dumps(
            {
                "dataset_version": EXPECTED_DATASET_VERSION,
                "daily_contract_validation": {"status": "PASSED"},
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "city_id": locations_df["city_id"],
            "days_covered": 30,
        }
    ).to_csv(paths.processed_dir / "location_coverage.csv", index=False)
    tv3_dir = paths.processed_dir / "tv3_clustering"
    tv3_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "dataset_version": EXPECTED_DATASET_VERSION,
            "city_id": locations_df["city_id"],
            "temp_mean_annual": 25.0,
            "precip_annual_mean_mm": 1800.0,
        }
    ).to_csv(tv3_dir / "city_climate_profiles.csv", index=False)


def _write_valid_h05(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    *,
    model_version: str = "kmeans_k4_fixture_v1",
    na_distances: bool = False,
    split_duplicate_grid: bool = False,
) -> None:
    paths.clustering_dir.mkdir(parents=True, exist_ok=True)
    loc = locations_df.sort_values("city_id").reset_index(drop=True)
    # Assign deterministic clusters by latitude so shared-grid pairs share cluster_id by default
    clusters = [int(float(lat) >= 18.0) for lat in loc["latitude"]]
    if split_duplicate_grid:
        bd_idx = int(loc.index[loc["city_id"] == "binh_duong"][0])
        dn_idx = int(loc.index[loc["city_id"] == "dong_nai"][0])
        clusters[bd_idx] = 0
        clusters[dn_idx] = 1

    distances: list[Any] = [np.nan if na_distances else 1.25 for _ in range(len(loc))]
    assign_df = pd.DataFrame(
        {
            "dataset_version": EXPECTED_DATASET_VERSION,
            "model_version": model_version,
            "city_id": loc["city_id"],
            "cluster_id": clusters,
            "distance_to_centroid": distances,
        }
    )
    assign_df.to_csv(paths.clustering_dir / "cluster_assignments.csv", index=False)

    profiles_df = pd.DataFrame(
        [
            {"cluster_id": 0, "cluster_label": "Nam khí hậu nhiệt đới", "temp_mean_annual": 27.2},
            {"cluster_id": 1, "cluster_label": "Bắc khí hậu có mùa đông", "temp_mean_annual": 23.8},
        ]
    )
    profiles_df.to_csv(paths.clustering_dir / "cluster_profiles.csv", index=False)

    metrics = {
        "dataset_version": EXPECTED_DATASET_VERSION,
        "model_version": model_version,
        "algorithm": "Agglomerative" if na_distances else "KMeans",
        "n_clusters": 2,
        "silhouette": 0.44,
        "davies_bouldin": 0.89,
        "calinski_harabasz": 52.3,
    }
    (paths.clustering_dir / "metrics.json").write_text(
        json.dumps(metrics), encoding="utf-8"
    )


def _write_valid_h06(
    paths: DashboardPaths,
    h06_template: dict[str, Any],
    *,
    include_inference_features: bool = True,
) -> dict[str, Any]:
    pred_dir = paths.prediction_dir
    pred_dir.mkdir(parents=True, exist_ok=True)
    save_info = save_model_bundle(h06_template["bundle"], pred_dir / "rain_model_bundle.joblib")
    (pred_dir / "metrics.json").write_text(
        json.dumps(h06_template["metrics"], indent=2), encoding="utf-8"
    )
    h06_template["metrics_by_city"].to_csv(pred_dir / "metrics_by_city.csv", index=False)
    h06_template["metrics_by_season"].to_csv(pred_dir / "metrics_by_season.csv", index=False)
    h06_template["metrics_by_region"].to_csv(pred_dir / "metrics_by_region.csv", index=False)
    h06_template["metrics_60_grids"].to_csv(pred_dir / "metrics_60_grids.csv", index=False)
    if include_inference_features:
        h06_template["inference_last_day"].to_parquet(
            pred_dir / "inference_2024_12_31_features.parquet", index=False
        )
    return save_info


# ---------------------------------------------------------------------------
# 1. Configuration & Cache Fingerprints
# ---------------------------------------------------------------------------


def test_dashboard_paths_env_and_cli_resolution(tmp_path: Path) -> None:
    baseline_defaults = DashboardPaths()
    env_proc = tmp_path / "env_processed"
    env_clu = tmp_path / "env_clustering"
    env_pred = tmp_path / "env_prediction"
    env_ds = tmp_path / "env_daily_pred.parquet"

    env_map = {
        "TV5_PROCESSED_DIR": str(env_proc),
        "TV5_CLUSTERING_DIR": str(env_clu),
        "TV5_PREDICTION_DIR": str(env_pred),
        "TV5_PREDICTION_DATASET_PATH": str(env_ds),
    }
    from_env = DashboardPaths.from_env_and_args(argv=[], environ=env_map)
    assert from_env.processed_dir == env_proc
    assert from_env.clustering_dir == env_clu
    assert from_env.prediction_dir == env_pred
    assert from_env.prediction_dataset_path == env_ds
    assert from_env.weather_daily_path == env_proc / "weather_daily.parquet"

    cli_proc = tmp_path / "cli_processed"
    cli_pred = tmp_path / "cli_prediction"
    cli_ds = tmp_path / "cli_daily_pred.parquet"
    from_cli = DashboardPaths.from_env_and_args(
        argv=[
            "--processed-dir",
            str(cli_proc),
            "--prediction-dir",
            str(cli_pred),
            "--prediction-dataset-path",
            str(cli_ds),
        ],
        environ=env_map,
    )
    assert from_cli.processed_dir == cli_proc
    assert from_cli.clustering_dir == env_clu  # Preserved from env when flag omitted
    assert from_cli.prediction_dir == cli_pred
    assert from_cli.prediction_dataset_path == cli_ds

    # Defaults must never be mutated
    assert DashboardPaths() == baseline_defaults


def test_file_and_dir_fingerprints_detect_mutations(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.json"
    missing_dir = tmp_path / "missing_subdir"
    assert file_fingerprint(missing_file) is None
    assert file_fingerprint(tmp_path) is None
    assert dir_fingerprint(missing_dir) == ()

    sub = tmp_path / "artifacts"
    sub.mkdir()
    target = sub / "metrics.json"
    target.write_text('{"f1": 0.70}', encoding="utf-8")

    fp1 = file_fingerprint(target)
    dir_fp1 = dir_fingerprint(sub, filenames=("metrics.json", "missing.csv"))
    assert fp1 is not None
    assert len(dir_fp1) == 1
    assert dir_fp1[0] == fp1

    # Change content and size
    target.write_text('{"f1": 0.7742, "threshold": 0.46}', encoding="utf-8")
    fp2 = file_fingerprint(target)
    assert fp2 is not None
    assert fp2 != fp1
    assert fp2[2] > fp1[2]
    assert dir_fingerprint(sub) != dir_fp1

    # Change mtime only (same content and size)
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    fp3 = file_fingerprint(target)
    assert fp3 is not None
    assert fp3[2] == fp2[2]
    assert fp3[1] != fp2[1]
    assert fp3 != fp2


# ---------------------------------------------------------------------------
# 2. Locations & GeoJSON Catalog
# ---------------------------------------------------------------------------


def test_load_locations_catalog_real_configs_63_cities_and_60_grids(
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, geojson_obj = locations_and_geojson
    assert len(loc_df) == EXPECTED_CITY_COUNT == 63
    assert loc_df["city_id"].nunique() == 63
    assert isinstance(geojson_obj, dict)
    assert len(geojson_obj.get("features", [])) > 0

    shared_cities = set(loc_df.loc[loc_df["shares_era5_grid"], "city_id"].tolist())
    assert shared_cities == EXPECTED_SHARED_GRID_CITIES
    assert len(shared_cities) == 6

    bd_row = loc_df.loc[loc_df["city_id"] == "binh_duong"].iloc[0]
    assert bd_row["shared_grid_partner"] == "dong_nai"
    assert "11.00°N" in bd_row["shared_grid_coord"]


def test_load_locations_catalog_rejects_duplicate_city_id(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    dup_df = loc_df.iloc[:, :8].copy()
    dup_df.loc[1, "city_id"] = dup_df.loc[0, "city_id"]
    bad_csv = tmp_path / "dup_locations.csv"
    dup_df.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="trùng city_id"):
        load_locations_catalog(bad_csv)


def test_load_locations_catalog_rejects_missing_columns_or_wrong_count(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    base_df = loc_df.iloc[:, :8].copy()

    no_col_csv = tmp_path / "missing_col.csv"
    base_df.drop(columns=["geojson_name"]).to_csv(no_col_csv, index=False)
    with pytest.raises(ValueError, match="thiếu cột bắt buộc"):
        load_locations_catalog(no_col_csv)

    short_csv = tmp_path / "short_62.csv"
    base_df.iloc[:62].to_csv(short_csv, index=False)
    with pytest.raises(ValueError, match="đúng 63"):
        load_locations_catalog(short_csv)

    with pytest.raises(FileNotFoundError, match="BLOCKED \\(TV1\\)"):
        load_locations_catalog(tmp_path / "nonexistent_locations.csv")


# ---------------------------------------------------------------------------
# 3. Default Missing Artifacts (BLOCKED Policy — No Silent Fallback)
# ---------------------------------------------------------------------------


def test_missing_artifacts_report_blocked_without_silent_fallback(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    empty_paths = _make_isolated_paths(tmp_path)

    h04 = validate_and_load_h04(empty_paths, loc_df)
    h05 = validate_and_load_h05(empty_paths, loc_df)
    h06 = validate_and_load_h06(empty_paths, loc_df)

    for pkg, exp_id, exp_owner in (
        (h04, "H04", "TV2"),
        (h05, "H05", "TV3"),
        (h06, "H06", "TV4"),
    ):
        assert pkg.check.package_id == exp_id
        assert pkg.check.owner == exp_owner
        assert pkg.check.status == "BLOCKED"
        assert pkg.check.is_mock is False
        assert pkg.check.is_usable is False
        assert len(pkg.check.errors) >= 1
        assert exp_owner in " ".join(pkg.check.errors)

    assert h04.daily_df is None
    assert h05.assignments_df is None
    assert h06.bundle is None


# ---------------------------------------------------------------------------
# 4. H04 Contract Validation
# ---------------------------------------------------------------------------


def test_h04_valid_22col_passes_partial_and_enforces_full_calendar(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    loc_df, _ = locations_and_geojson
    daily_22, _ = synthetic_30d_frames
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h04(paths, loc_df, daily_22)

    partial_ok = validate_and_load_h04(paths, loc_df, require_full_calendar=False)
    assert partial_ok.check.status == "READY"
    assert partial_ok.check.is_mock is False
    assert partial_ok.daily_df is not None
    assert list(partial_ok.daily_df.columns) == list(DAILY_CONTRACT_COLUMNS)
    assert len(partial_ok.daily_df) == len(daily_22)

    full_blocked = validate_and_load_h04(paths, loc_df, require_full_calendar=True)
    assert full_blocked.check.status == "BLOCKED"
    assert full_blocked.daily_df is None
    assert any("345177" in err for err in full_blocked.check.errors)


@pytest.mark.parametrize(
    ("defect", "expected_snippet"),
    [
        ("wrong_dataset_version", "Sai dataset_version"),
        ("wrong_column_order", "Sai thứ tự 22 cột"),
        ("duplicate_city_date", "trùng khóa (city_id, date)"),
        ("missing_province", "không khớp 63 tỉnh chuẩn"),
    ],
)
def test_h04_rejects_schema_version_duplicates_and_missing_province(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    defect: str,
    expected_snippet: str,
) -> None:
    loc_df, _ = locations_and_geojson
    daily_22, _ = synthetic_30d_frames
    bad_df = daily_22.copy()

    if defect == "wrong_dataset_version":
        bad_df["dataset_version"] = "era5_vn_2010_2024_WRONG_v0"
    elif defect == "wrong_column_order":
        cols = list(bad_df.columns)
        cols[7], cols[8] = cols[8], cols[7]
        bad_df = bad_df[cols]
    elif defect == "duplicate_city_date":
        bad_df = pd.concat([bad_df, bad_df.iloc[[0]]], ignore_index=True)
    elif defect == "missing_province":
        bad_df = bad_df.loc[bad_df["city_id"] != "ha_noi"].reset_index(drop=True)

    paths = _make_isolated_paths(tmp_path)
    _write_valid_h04(paths, loc_df, bad_df)

    res = validate_and_load_h04(paths, loc_df, require_full_calendar=False)
    assert res.check.status == "BLOCKED"
    assert res.daily_df is None
    assert any(expected_snippet in err for err in res.check.errors)


@pytest.mark.parametrize(
    ("column", "bad_value_fn", "expected_snippet"),
    [
        ("temperature_min", lambda df: df["temperature_mean"] + 2.5, "T_min <= T_mean <= T_max"),
        ("relative_humidity_mean", lambda _: 101.2, "relative_humidity_mean"),
        ("precipitation_sum", lambda _: -0.4, "precipitation_sum"),
        ("wind_direction", lambda _: 360.0, "wind_direction"),
    ],
)
def test_h04_rejects_physical_invariant_violations(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    column: str,
    bad_value_fn: Any,
    expected_snippet: str,
) -> None:
    loc_df, _ = locations_and_geojson
    daily_22, _ = synthetic_30d_frames
    bad_df = daily_22.copy()
    val = bad_value_fn(bad_df)
    if isinstance(val, pd.Series):
        bad_df.loc[0, column] = float(val.iloc[0])
    else:
        bad_df.loc[0, column] = float(val)

    paths = _make_isolated_paths(tmp_path)
    _write_valid_h04(paths, loc_df, bad_df)

    res = validate_and_load_h04(paths, loc_df, require_full_calendar=False)
    assert res.check.status == "BLOCKED"
    assert res.daily_df is None
    assert any(expected_snippet in err for err in res.check.errors)


# ---------------------------------------------------------------------------
# 5. H05 Clustering Contract Validation
# ---------------------------------------------------------------------------


def test_h05_valid_package_ready_and_1to1_join(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h05(paths, loc_df)

    h05 = validate_and_load_h05(paths, loc_df)
    assert h05.check.status == "READY"
    assert h05.check.owner == "TV3"
    assert h05.check.is_mock is False
    assert h05.joined_cities_df is not None
    assert len(h05.joined_cities_df) == 63
    assert set(h05.joined_cities_df["city_id"]) == set(loc_df["city_id"])
    assert h05.check.warnings == []
    scores = h05.check.details["scores"]
    assert set(scores) == {"silhouette", "davies_bouldin", "calinski_harabasz"}


def test_h05_supports_centroid_free_na_distances_and_warns_on_split_duplicate_grid(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h05(
        paths,
        loc_df,
        na_distances=True,
        split_duplicate_grid=True,
    )

    h05 = validate_and_load_h05(paths, loc_df)
    assert h05.check.status == "READY"
    joined_warnings = " | ".join(h05.check.warnings)
    assert "không sử dụng centroid" in joined_warnings
    assert "Cảnh báo 60 ô lưới" in joined_warnings
    assert "binh_duong" in joined_warnings and "dong_nai" in joined_warnings


@pytest.mark.parametrize(
    ("defect", "expected_snippet"),
    [
        ("missing_city", "khớp đúng 63 city_id"),
        ("wrong_dataset_version", "Sai dataset_version"),
        ("model_version_mismatch", "Lệch model_version"),
        ("missing_profile_row", "cluster_profiles.csv thiếu thông tin"),
        ("missing_silhouette", "thiếu chỉ số bắt buộc 'silhouette'"),
    ],
)
def test_h05_rejects_contract_violations(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    defect: str,
    expected_snippet: str,
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h05(paths, loc_df)

    assign_path = paths.clustering_dir / "cluster_assignments.csv"
    prof_path = paths.clustering_dir / "cluster_profiles.csv"
    metrics_path = paths.clustering_dir / "metrics.json"

    if defect == "missing_city":
        df = pd.read_csv(assign_path).iloc[:62]
        df.to_csv(assign_path, index=False)
    elif defect == "wrong_dataset_version":
        df = pd.read_csv(assign_path)
        df["dataset_version"] = "wrong_ds_v99"
        df.to_csv(assign_path, index=False)
    elif defect == "model_version_mismatch":
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        m["model_version"] = "different_clustering_version_v2"
        metrics_path.write_text(json.dumps(m), encoding="utf-8")
    elif defect == "missing_profile_row":
        df_p = pd.read_csv(prof_path)
        df_p.loc[df_p["cluster_id"] != 1].to_csv(prof_path, index=False)
    elif defect == "missing_silhouette":
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        m.pop("silhouette", None)
        metrics_path.write_text(json.dumps(m), encoding="utf-8")

    h05 = validate_and_load_h05(paths, loc_df)
    assert h05.check.status == "BLOCKED"
    assert any(expected_snippet in err for err in h05.check.errors)


# ---------------------------------------------------------------------------
# 6. H06 Prediction Contract & Offline Inference
# ---------------------------------------------------------------------------


def test_h06_valid_serialized_bundle_and_metrics_ready(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_h06_template: dict[str, Any],
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h06(paths, synthetic_h06_template)

    h06 = validate_and_load_h06(paths, loc_df)
    assert h06.check.status == "READY"
    assert h06.check.owner == "TV4"
    assert h06.check.is_mock is False
    assert h06.check.model_version == "rf_extended_test_fixture_v1"
    assert h06.bundle is not None
    assert h06.metrics_by_city_df is not None
    assert len(h06.metrics_by_city_df) == 63


@pytest.mark.parametrize(
    ("defect", "expected_snippet"),
    [
        ("metrics_json_model_version", "model_version mismatch"),
        ("metrics_json_threshold", "Threshold mismatch"),
        ("metrics_by_city_model_version", "Không được gộp metrics khác model_version"),
    ],
)
def test_h06_rejects_version_or_threshold_mismatches(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_h06_template: dict[str, Any],
    defect: str,
    expected_snippet: str,
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)
    _write_valid_h06(paths, synthetic_h06_template)

    if defect == "metrics_json_model_version":
        m_path = paths.prediction_dir / "metrics.json"
        m = json.loads(m_path.read_text(encoding="utf-8"))
        m["model_version"] = "stale_dev_candidate_v0"
        m_path.write_text(json.dumps(m), encoding="utf-8")
    elif defect == "metrics_json_threshold":
        m_path = paths.prediction_dir / "metrics.json"
        m = json.loads(m_path.read_text(encoding="utf-8"))
        m["threshold"] = 0.55
        m_path.write_text(json.dumps(m), encoding="utf-8")
    elif defect == "metrics_by_city_model_version":
        c_path = paths.prediction_dir / "metrics_by_city.csv"
        c_df = pd.read_csv(c_path)
        c_df.loc[0, "model_version"] = "mixed_foreign_model_v9"
        c_df.to_csv(c_path, index=False)

    h06 = validate_and_load_h06(paths, loc_df)
    assert h06.check.status == "BLOCKED"
    assert any(expected_snippet in err for err in h06.check.errors)


def test_single_city_offline_inference_8day_slice_labels_stripped_and_warnings(
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    synthetic_h06_template: dict[str, Any],
) -> None:
    _, daily_35 = synthetic_30d_frames
    bundle = synthetic_h06_template["bundle"]
    assert "rain_tomorrow" in daily_35.columns
    assert "rain_tomorrow_precip_mm" in daily_35.columns

    obs_d = date(2024, 12, 31)
    res = run_single_city_offline_inference(
        bundle,
        daily_35,
        city_id="binh_duong",
        obs_date=obs_d,
    )

    assert len(res.history_8d_df) == 8
    assert set(res.history_8d_df["city_id"]) == {"binh_duong"}
    expected_window = [obs_d - timedelta(days=k) for k in range(7, -1, -1)]
    assert list(pd.to_datetime(res.history_8d_df["date"]).dt.date) == expected_window

    # Label columns must be stripped from feature_row_df
    assert "rain_tomorrow" not in res.feature_row_df.columns
    assert "rain_tomorrow_precip_mm" not in res.feature_row_df.columns

    assert list(res.prediction_df.columns) == [
        "city_id",
        "obs_date",
        "target_date",
        "prob_rain",
        "pred_rain",
        "threshold",
        "dataset_version",
        "model_version",
    ]
    assert res.city_id == "binh_duong"
    assert res.obs_date == date(2024, 12, 31)
    assert res.target_date == date(2025, 1, 1)
    assert 0.0 <= res.prob_rain <= 1.0
    assert res.pred_rain in (0, 1)
    assert res.is_out_of_sample is True
    assert res.shared_grid_info is not None
    assert res.shared_grid_info["partner_city_id"] == "dong_nai"

    joined_warnings = " | ".join(res.warnings)
    assert "NGOẠI MẪU" in joined_warnings
    assert "dong_nai" in joined_warnings


def test_single_city_offline_inference_rejects_missing_day_and_17h_day(
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    synthetic_h06_template: dict[str, Any],
) -> None:
    _, daily_35 = synthetic_30d_frames
    bundle = synthetic_h06_template["bundle"]
    obs_d = date(2024, 12, 28)

    # Drop an intermediate calendar day inside [obs_date - 7d .. obs_date]
    missing_day = date(2024, 12, 25)
    gapped_df = daily_35.loc[
        ~(
            (daily_35["city_id"] == "ha_noi")
            & (pd.to_datetime(daily_35["date"]).dt.date == missing_day)
        )
    ].copy()
    with pytest.raises(ValueError, match="exact 8-day window"):
        run_single_city_offline_inference(
            bundle,
            gapped_df,
            city_id="ha_noi",
            obs_date=obs_d,
        )

    # Set hours_in_day = 17 inside the 8-day window
    partial_hours_df = daily_35.copy()
    mask = (partial_hours_df["city_id"] == "ha_noi") & (
        pd.to_datetime(partial_hours_df["date"]).dt.date == date(2024, 12, 22)
    )
    partial_hours_df.loc[mask, "hours_in_day"] = 17
    with pytest.raises(ValueError, match="hours_in_day == 24"):
        run_single_city_offline_inference(
            bundle,
            partial_hours_df,
            city_id="ha_noi",
            obs_date=obs_d,
        )


def test_batch_feature_offline_inference_63_provinces_and_predict_rain_rejects_labels(
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_h06_template: dict[str, Any],
) -> None:
    loc_df, _ = locations_and_geojson
    bundle = synthetic_h06_template["bundle"]
    inf_features = synthetic_h06_template["inference_last_day"]

    enriched = run_batch_feature_offline_inference(bundle, inf_features, loc_df)
    assert len(enriched) == 63
    assert set(enriched["city_id"]) == set(loc_df["city_id"])
    assert int(enriched["shares_era5_grid"].sum()) == 6
    assert bool(enriched["is_out_of_sample"].all()) is True

    # Passing forbidden label columns directly to predict_rain must raise ValueError
    poisoned = inf_features.copy()
    poisoned["rain_tomorrow"] = 1
    with pytest.raises(ValueError, match="forbidden label column"):
        predict_rain(
            bundle,
            poisoned,
            expected_dataset_version=EXPECTED_DATASET_VERSION,
            reject_forbidden_cols=True,
        )


# ---------------------------------------------------------------------------
# 7. Mock Demo Mode & Handoff Verification CLI
# ---------------------------------------------------------------------------


def test_mock_demo_packages_carry_mock_status_and_banner(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
) -> None:
    loc_df, _ = locations_and_geojson
    paths = _make_isolated_paths(tmp_path)

    mock_h04, daily_35 = build_mock_h04_package(paths, loc_df)
    mock_h05 = build_mock_h05_package(loc_df)
    mock_h06 = build_mock_h06_package(loc_df, daily_35)

    for pkg in (mock_h04, mock_h05, mock_h06):
        assert pkg.check.status == "MOCK"
        assert pkg.check.is_mock is True
        assert pkg.check.is_usable is True
        assert MOCK_BANNER_TEXT in pkg.check.summary
        assert any(MOCK_BANNER_TEXT in w for w in pkg.check.warnings)


def test_verify_tv5_handoffs_cli_blocked_exit_codes_and_rejected_receipts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = _make_isolated_paths(tmp_path)
    receipts_dir = tmp_path / "receipts_blocked"
    base_args = [
        "--locations-path",
        str(paths.locations_path),
        "--geojson-path",
        str(paths.geojson_path),
        "--repo-meta-dir",
        str(paths.repo_meta_dir),
        "--processed-dir",
        str(paths.processed_dir),
        "--clustering-dir",
        str(paths.clustering_dir),
        "--prediction-dir",
        str(paths.prediction_dir),
        "--emit-receipts-dir",
        str(receipts_dir),
    ]

    # Diagnostic mode defaults to exit code 0 even when BLOCKED
    rc_diag = handoff_cli.main(base_args, environ={})
    assert rc_diag == 0
    _ = capsys.readouterr()

    # Strict mode returns exit code 1 when any package is BLOCKED
    rc_strict = handoff_cli.main([*base_args, "--strict-exit-code"], environ={})
    assert rc_strict == 1
    _ = capsys.readouterr()

    for pkg_id in ("H04", "H05", "H06"):
        receipt_file = receipts_dir / f"{pkg_id}_receipt.md"
        assert receipt_file.is_file()
        lines = receipt_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 18
        for line, expected_prefix in zip(lines, handoff_cli.RECEIPT_TEMPLATE_PREFIXES):
            assert line.startswith(expected_prefix)
        assert "REJECTED" in lines[14]
        assert "BLOCKED" in lines[14]
        assert "MISSING" in lines[11]


def test_verify_tv5_handoffs_cli_all_ready_json_sha256_receipts_and_inference_parity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    synthetic_h06_template: dict[str, Any],
) -> None:
    loc_df, _ = locations_and_geojson
    daily_22, daily_35 = synthetic_30d_frames
    paths = _make_isolated_paths(tmp_path)

    _write_valid_h04(paths, loc_df, daily_22)
    _write_valid_h05(paths, loc_df)
    _write_valid_h06(paths, synthetic_h06_template, include_inference_features=True)

    pred_ds_path = paths.processed_dir / "tv4_prediction" / "daily_prediction_dataset.parquet"
    pred_ds_path.parent.mkdir(parents=True, exist_ok=True)
    daily_35.to_parquet(pred_ds_path, index=False)

    receipts_dir = tmp_path / "receipts_ready"
    rc = handoff_cli.main(
        [
            "--locations-path",
            str(paths.locations_path),
            "--geojson-path",
            str(paths.geojson_path),
            "--repo-meta-dir",
            str(paths.repo_meta_dir),
            "--processed-dir",
            str(paths.processed_dir),
            "--clustering-dir",
            str(paths.clustering_dir),
            "--prediction-dir",
            str(paths.prediction_dir),
            "--prediction-dataset-path",
            str(pred_ds_path),
            "--allow-partial-calendar",
            "--strict-exit-code",
            "--json",
            "--emit-receipts-dir",
            str(receipts_dir),
        ],
        environ={},
    )
    assert rc == 0

    stdout_json = json.loads(capsys.readouterr().out)
    assert stdout_json["all_ready"] is True
    assert stdout_json["packages"]["H04"]["status"] == "READY"
    assert stdout_json["packages"]["H05"]["status"] == "READY"
    assert stdout_json["packages"]["H06"]["status"] == "READY"
    assert stdout_json["h06_inference_check"]["status"] == "PASSED"
    assert set(stdout_json["h06_inference_check"]["modes_checked"]) == {
        "batch_features",
        "single_city_8d",
        "cross_path_parity",
    }

    expected_shas = {
        "H04": compute_sha256(paths.weather_daily_path),
        "H05": compute_sha256(paths.clustering_dir / "cluster_assignments.csv"),
        "H06": compute_sha256(paths.prediction_dir / "rain_model_bundle.joblib"),
    }
    for pkg_id, exp_sha in expected_shas.items():
        receipt_text = (receipts_dir / f"{pkg_id}_receipt.md").read_text(encoding="utf-8")
        lines = receipt_text.splitlines()
        assert len(lines) == 18
        for line, expected_prefix in zip(lines, handoff_cli.RECEIPT_TEMPLATE_PREFIXES):
            assert line.startswith(expected_prefix)
        assert lines[2] == "Người nhận: TV5"
        assert exp_sha in lines[11]
        assert lines[14] == "Kết quả trên máy nhận: ACCEPTED"

    h06_receipt_lines = (receipts_dir / "H06_receipt.md").read_text(encoding="utf-8").splitlines()
    assert "cross_path_parity" in h06_receipt_lines[15]
    assert "prob_rain=" in h06_receipt_lines[15]


def test_verify_tv5_handoffs_downgrades_h06_when_sample_inference_fails(
    tmp_path: Path,
    locations_and_geojson: tuple[pd.DataFrame, dict[str, Any]],
    synthetic_30d_frames: tuple[pd.DataFrame, pd.DataFrame],
    synthetic_h06_template: dict[str, Any],
) -> None:
    loc_df, _ = locations_and_geojson
    daily_22, _ = synthetic_30d_frames
    paths = _make_isolated_paths(tmp_path)

    _write_valid_h04(paths, loc_df, daily_22)
    _write_valid_h05(paths, loc_df)
    _write_valid_h06(paths, synthetic_h06_template, include_inference_features=True)

    # Corrupt inference_2024_12_31_features.parquet by dropping required feature columns
    bad_inf = pd.DataFrame(
        {
            "dataset_version": [EXPECTED_DATASET_VERSION],
            "city_id": ["ha_noi"],
            "obs_date": [date(2024, 12, 31)],
        }
    )
    bad_inf.to_parquet(
        paths.prediction_dir / "inference_2024_12_31_features.parquet", index=False
    )

    report = handoff_cli.inspect_all_tv5_handoffs(paths, require_full_calendar=False)
    assert report.h06_inference_check.status == "FAILED"
    assert report.h06.check.status == "BLOCKED"
    assert report.all_ready is False
    h06_md = handoff_cli.format_handoff_receipt_markdown(report, "H06")
    assert "REJECTED" in h06_md


def test_streamlit_app_renders_all_5_pages_in_strict_and_mock_modes() -> None:
    """Smoke-render all 5 Dashboard pages via top horizontal nav in Strict & Mock modes."""
    import hashlib
    import re
    from streamlit.testing.v1 import AppTest

    forbidden_ui_tokens = [
        "era5_hourly_vietnam",
        "MOCK_DEMO_ONLY",
        "H04",
        "H05",
        "H06",
        "TV1",
        "TV2",
        "TV3",
        "TV4",
        "TV5",
        "cin_j_kg",
        ".parquet",
        ".joblib",
        "metrics.json",
        "_work_data",
        "Đang chờ bàn giao",
        "Trạng thái kiểm nhận",
    ]

    def _visible_text(app_test: AppTest) -> str:
        chunks: list[str] = []
        for m in app_test.markdown:
            cleaned = re.sub(r"<style[^>]*>.*?</style>", "", m.value, flags=re.DOTALL | re.IGNORECASE)
            cleaned = re.sub(r"<svg[^>]*>.*?</svg>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
            cleaned = re.sub(r"data:image/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+", "", cleaned, flags=re.IGNORECASE)
            chunks.append(cleaned)
        for el in list(app_test.title) + list(app_test.subheader) + list(app_test.caption):
            chunks.append(el.value)
        return "\n".join(chunks)

    def _assert_clean_page(app_test: AppTest, page_label: str, mode_name: str) -> None:
        assert not app_test.exception, f"{mode_name} render failed on {page_label!r}: {app_test.exception}"
        assert len(app_test.dataframe) == 0, (
            f"Raw st.dataframe found on {page_label!r} ({mode_name}); must use custom BI HTML table"
        )
        for t_el in list(app_test.title) + list(app_test.subheader):
            assert "(" not in t_el.value and ")" not in t_el.value, (
                f"Found parenthetical note in heading on {page_label!r}: {t_el.value!r}"
            )
        visible = _visible_text(app_test)
        assert "<code>" not in visible.lower(), (
            f"Found raw <code> pill in visible UI on {page_label!r} ({mode_name})"
        )
        for token in forbidden_ui_tokens:
            assert token not in visible, (
                f"Leaked internal/repo token {token!r} on {page_label!r} ({mode_name})"
            )

    at = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, f"Initial render raised exception: {at.exception}"

    # Verify navigation moved from left sidebar to top horizontal bar
    assert len(at.sidebar.radio) == 0
    nav_radio = at.radio(key="nav_page")
    pages = list(nav_radio.options)
    assert len(pages) == 5
    for p_lbl in pages:
        assert "(" not in p_lbl and ")" not in p_lbl

    # Verify embedded offline Vietnamese-native Be Vietnam Pro WOFF2 font stack and top-right logo
    all_md_initial = "\n".join(m.value for m in at.markdown)
    assert "Be Vietnam Pro" in all_md_initial
    assert "@font-face" in all_md_initial
    assert "data:font/woff2;base64," in all_md_initial
    assert "Newsreader" not in all_md_initial
    # Verify Impeccable Vietnamese typography stack (offline Be Vietnam Pro + tabular-nums) and top-right logo are present
    assert "tabular-nums" in all_md_initial
    assert "Khí hậu và Dự báo Việt Nam" in all_md_initial

    # 1) Default Mode across all 5 pages — verify each page injects its own distinct live animated background
    seen_bg_uris: set[str] = set()
    seen_fx_classes: set[str] = set()
    for page_label in pages:
        at.radio(key="nav_page").set_value(page_label).run()
        _assert_clean_page(at, page_label, "Default")
        bg_matches = [
            m.value for m in at.markdown if "data:image/jpeg;base64," in m.value
        ]
        assert bg_matches, f"Missing page-specific background image on {page_label!r}"
        uri_match = re.search(r"data:image/jpeg;base64,[A-Za-z0-9+/=]{24,}", bg_matches[-1])
        assert uri_match, f"Could not extract base64 background URI on {page_label!r}"
        seen_bg_uris.add(hashlib.sha256(uri_match.group(0).encode("ascii")).hexdigest())
        fx_match = re.search(r'data-fx="([a-z0-9_-]+)"', bg_matches[-1])
        assert fx_match, f"Missing live animated FX marker on {page_label!r}"
        seen_fx_classes.add(fx_match.group(1))
    assert len(seen_bg_uris) == 5, "Each of the 5 pages must render its own unique background"
    assert len(seen_fx_classes) == 5, "Each of the 5 pages must render its own unique live weather animation"

    # 2) Opt-in Demo Data Mode across all 5 pages
    at.toggle(key="mock_demo_mode").set_value(True).run()
    assert not at.exception, f"Toggling Demo mode failed: {at.exception}"
    for page_label in pages:
        at.radio(key="nav_page").set_value(page_label).run()
        _assert_clean_page(at, page_label, "Demo")



