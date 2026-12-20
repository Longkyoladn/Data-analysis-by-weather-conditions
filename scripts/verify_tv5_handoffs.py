"""Read-only Handoff Verification CLI & Receipt Emitter for Member 5 (TV5).

Inspects incoming H04 (from TV2), H05 (from TV3), and H06 (from TV4) packages on disk
against task.md Sections 4, 5, 10, 11, 14, 15 and docs/data_artifact_delivery.md:
- Strictly read-only: never retrains models, never refits clustering, and never runs
  holdout evaluation or touches holdout_receipt_registry.
- Emits pre-filled 18-line Vietnamese handoff receipts (H04_receipt.md, H05_receipt.md,
  H06_receipt.md) matching docs/data_artifact_delivery.md Section 6.
- Automatically runs a read-only sample inference parity check when H06 is READY and
  either inference_2024_12_31_features.parquet or daily_prediction_dataset.parquet exists.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from app.config import (  # noqa: E402
    EXPECTED_CITY_COUNT,
    EXPECTED_DAILY_ROWS,
    EXPECTED_DATASET_VERSION,
    EXPECTED_GRID_COUNT,
    REPO_ROOT,
    WORKSPACE_WORK_DIR,
    DashboardPaths,
)
from app.contracts import (  # noqa: E402
    H06_FULL_12_FILES,
    H06_REQUIRED_SEALED_FILES,
    ContractCheckResult,
    H04Package,
    H05Package,
    H06Package,
    PackageStatus,
    compute_sha256,
    load_locations_catalog,
    load_prediction_daily_input,
    run_batch_feature_offline_inference,
    run_single_city_offline_inference,
    validate_and_load_h04,
    validate_and_load_h05,
    validate_and_load_h06,
)
from src.prediction.config import HISTORY_WINDOW_DAYS  # noqa: E402

HandoffId = Literal["H04", "H05", "H06"]

RECEIPT_TEMPLATE_PREFIXES: tuple[str, ...] = (
    "Mã bàn giao / đầu việc:",
    "Người gửi:",
    "Người nhận:",
    "Reviewer chuyên môn:",
    "Ngày gửi / ngày kiểm nhận:",
    "Commit code:",
    "dataset_version:",
    "model_version:",
    "Kênh/vị trí trao đổi nội bộ:",
    "Mapping thư mục nguồn → đích:",
    "Môi trường thư viện / hướng dẫn cài:",
    "Tệp | SHA-256 | số dòng hoặc vai trò:",
    "Schema, đơn vị, phạm vi và ngoại lệ:",
    "Cách kiểm tra / input mẫu / output kỳ vọng:",
    "Kết quả trên máy nhận:",
    "Bằng chứng kiểm tra:",
    "Lỗi/giới hạn còn lại:",
    "Người xử lý lỗi / lần kiểm nhận tiếp theo:",
)


@dataclass
class FileArtifactDigest:
    """SHA-256 digest and metadata entry for a single file in an incoming handoff package."""

    name: str
    path: str
    exists: bool
    sha256: str | None
    size_bytes: int | None
    role_or_rows: str
    required: bool = True


@dataclass
class SampleInferenceCheck:
    """Result of read-only sample inference & cross-path parity verification on H06."""

    status: Literal["PASSED", "FAILED", "SKIPPED"]
    summary: str
    modes_checked: list[str] = field(default_factory=list)
    sample_city_id: str | None = None
    obs_date: str | None = None
    target_date: str | None = None
    prob_rain: float | None = None
    pred_rain: int | None = None
    threshold: float | None = None
    batch_row_count: int | None = None
    parity_max_abs_diff: float | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class HandoffInspectionReport:
    """Complete read-only verification report across TV1 metadata and H04/H05/H06."""

    paths: DashboardPaths
    require_full_calendar: bool
    inspected_at_utc: str
    git_commit: str
    environment_summary: str
    locations_status: PackageStatus
    locations_error: str | None
    city_count: int
    shared_grid_city_count: int
    h04: H04Package
    h05: H05Package
    h06: H06Package
    h06_inference_check: SampleInferenceCheck
    file_digests: dict[str, list[FileArtifactDigest]] = field(default_factory=dict)

    @property
    def all_ready(self) -> bool:
        return (
            self.locations_status == "READY"
            and self.h04.check.status == "READY"
            and self.h05.check.status == "READY"
            and self.h06.check.status == "READY"
        )

    def get_package_check(self, package_id: HandoffId) -> ContractCheckResult:
        if package_id == "H04":
            return self.h04.check
        if package_id == "H05":
            return self.h05.check
        if package_id == "H06":
            return self.h06.check
        raise ValueError(f"Unsupported package_id: {package_id!r}")

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize verification report to a clean JSON-compatible dictionary."""

        def _serialize_check(chk: ContractCheckResult) -> dict[str, Any]:
            return {
                "package_id": chk.package_id,
                "owner": chk.owner,
                "status": chk.status,
                "is_usable": chk.is_usable,
                "is_mock": chk.is_mock,
                "dataset_version": chk.dataset_version,
                "model_version": chk.model_version,
                "summary": chk.summary,
                "errors": list(chk.errors),
                "warnings": list(chk.warnings),
                "checked_paths": dict(chk.checked_paths),
                "details": dict(chk.details),
            }

        return {
            "inspected_at_utc": self.inspected_at_utc,
            "git_commit": self.git_commit,
            "environment_summary": self.environment_summary,
            "require_full_calendar": self.require_full_calendar,
            "all_ready": self.all_ready,
            "resolved_paths": {
                "locations_path": str(self.paths.locations_path),
                "geojson_path": str(self.paths.geojson_path),
                "repo_meta_dir": str(self.paths.repo_meta_dir),
                "processed_dir": str(self.paths.processed_dir),
                "clustering_dir": str(self.paths.clustering_dir),
                "prediction_dir": str(self.paths.prediction_dir),
                "prediction_dataset_path": str(self.paths.prediction_dataset_path),
            },
            "locations_catalog": {
                "owner": "TV1",
                "status": self.locations_status,
                "city_count": self.city_count,
                "shared_grid_city_count": self.shared_grid_city_count,
                "error": self.locations_error,
            },
            "packages": {
                "H04": _serialize_check(self.h04.check),
                "H05": _serialize_check(self.h05.check),
                "H06": _serialize_check(self.h06.check),
            },
            "h06_inference_check": asdict(self.h06_inference_check),
            "file_digests": {
                pkg_id: [asdict(item) for item in items]
                for pkg_id, items in self.file_digests.items()
            },
        }


def _one_line(text: Any) -> str:
    """Collapse whitespace/newlines so every receipt template field stays on one line."""
    return " ".join(str(text).split())


def _detect_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Read current Git HEAD short SHA strictly from .git files without spawning git."""
    git_entry = Path(repo_root) / ".git"
    try:
        git_dir = git_entry
        if git_entry.is_file():
            raw_ptr = git_entry.read_text(encoding="utf-8").strip()
            if raw_ptr.startswith("gitdir:"):
                rel_git = raw_ptr.split(":", 1)[1].strip()
                git_dir = (git_entry.parent / rel_git).resolve()
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return "CHƯA XÁC ĐỊNH"
        head_val = head_file.read_text(encoding="utf-8").strip()
        if head_val.startswith("ref:"):
            ref_rel = head_val.split(":", 1)[1].strip()
            ref_file = git_dir / Path(*ref_rel.split("/"))
            if ref_file.is_file():
                sha = ref_file.read_text(encoding="utf-8").strip()
                return f"{sha[:12]} ({ref_rel.removeprefix('refs/heads/')})"
            packed_refs = git_dir / "packed-refs"
            if packed_refs.is_file():
                for line in packed_refs.read_text(encoding="utf-8").splitlines():
                    clean = line.strip()
                    if not clean or clean.startswith("#") or clean.startswith("^"):
                        continue
                    parts = clean.split()
                    if len(parts) == 2 and parts[1] == ref_rel:
                        return f"{parts[0][:12]} ({ref_rel.removeprefix('refs/heads/')})"
            return f"CHƯA CÓ COMMIT ({ref_rel})"
        if len(head_val) >= 12:
            return head_val[:12]
    except OSError:
        return "CHƯA XÁC ĐỊNH"
    return "CHƯA XÁC ĐỊNH"


def _collect_environment_summary() -> str:
    """Collect active Python and core data/ML package versions for receipt provenance."""
    pkgs = ("pandas", "numpy", "pyarrow", "scikit-learn", "joblib", "streamlit")
    versions: list[str] = [f"Python {platform.python_version()}"]
    for pkg in pkgs:
        try:
            ver = importlib.metadata.version(pkg)
            versions.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return ", ".join(versions) + " (cài đặt từ requirements.txt)"


def _digest_entry(
    path: Path,
    role_if_present: str,
    *,
    required: bool = True,
    missing_note: str | None = None,
    display_name: str | None = None,
) -> FileArtifactDigest:
    """Compute SHA-256 digest via app.contracts.compute_sha256 if file exists."""
    target = Path(path)
    name = display_name or target.name
    if target.is_file():
        size_b = int(target.stat().st_size)
        digest = compute_sha256(target)
        return FileArtifactDigest(
            name=name,
            path=str(target),
            exists=True,
            sha256=digest,
            size_bytes=size_b,
            role_or_rows=role_if_present,
            required=required,
        )
    fallback_missing = (
        missing_note
        if missing_note is not None
        else ("thiếu tệp bắt buộc" if required else "chưa có tệp tùy chọn")
    )
    return FileArtifactDigest(
        name=name,
        path=str(target),
        exists=False,
        sha256=None,
        size_bytes=None,
        role_or_rows=fallback_missing,
        required=required,
    )


def _collect_h04_digests(paths: DashboardPaths, h04: H04Package) -> list[FileArtifactDigest]:
    digests: list[FileArtifactDigest] = []
    daily_role = (
        f"{len(h04.daily_df):,} dòng × {len(h04.daily_df.columns)} cột (chuỗi thời tiết ngày chuẩn)"
        if h04.daily_df is not None
        else "tệp weather_daily.parquet trên đĩa (vi phạm hợp đồng H04)"
    )
    digests.append(
        _digest_entry(
            paths.weather_daily_path,
            daily_role,
            required=True,
            missing_note=f"thiếu tệp bắt buộc (kỳ vọng {EXPECTED_DAILY_ROWS:,} dòng × 22 cột)",
        )
    )
    digests.append(
        _digest_entry(
            paths.quality_report_path,
            "báo cáo kiểm định chất lượng dữ liệu (quality_report.json)",
            required=False,
        )
    )
    cov_role = (
        f"{len(h04.location_coverage_df)} dòng độ phủ địa điểm"
        if h04.location_coverage_df is not None
        else "bảng độ phủ 63 địa điểm"
    )
    digests.append(
        _digest_entry(
            paths.location_coverage_path,
            cov_role,
            required=False,
        )
    )
    cp_role = (
        f"{len(h04.climate_profiles_df)} dòng hồ sơ khí hậu tỉnh"
        if h04.climate_profiles_df is not None
        else "hồ sơ khí hậu tổng hợp 63 tỉnh"
    )
    digests.append(
        _digest_entry(
            paths.climate_profiles_path,
            cp_role,
            required=False,
        )
    )
    for fig_path in h04.dq_figures:
        digests.append(
            _digest_entry(
                fig_path,
                "hình kiểm định chất lượng dữ liệu (DQ)",
                required=False,
                display_name=f"data_quality/{fig_path.name}",
            )
        )
    for fig_path in h04.eda_figures:
        digests.append(
            _digest_entry(
                fig_path,
                "hình phân tích khám phá (EDA)",
                required=False,
                display_name=f"eda/{fig_path.name}",
            )
        )
    if h04.interactive_map_html is not None:
        digests.append(
            _digest_entry(
                h04.interactive_map_html,
                "bản đồ thời tiết tương tác HTML",
                required=False,
                display_name=f"eda/{h04.interactive_map_html.name}",
            )
        )
    return digests


def _collect_h05_digests(paths: DashboardPaths, h05: H05Package) -> list[FileArtifactDigest]:
    digests: list[FileArtifactDigest] = []
    assign_role = (
        f"{len(h05.assignments_df)} dòng × {len(h05.assignments_df.columns)} cột (nhãn cụm 63 tỉnh)"
        if h05.assignments_df is not None
        else "bảng gán cụm tỉnh/thành"
    )
    digests.append(
        _digest_entry(
            paths.clustering_dir / "cluster_assignments.csv",
            assign_role,
            required=True,
            missing_note="thiếu tệp bắt buộc (kỳ vọng 63 dòng × 5 cột chuẩn)",
        )
    )
    prof_role = (
        f"{len(h05.profiles_df)} dòng hồ sơ đặc trưng cụm"
        if h05.profiles_df is not None
        else "bảng hồ sơ đặc trưng & diễn giải cụm"
    )
    digests.append(
        _digest_entry(
            paths.clustering_dir / "cluster_profiles.csv",
            prof_role,
            required=True,
            missing_note="thiếu tệp bắt buộc cluster_profiles.csv",
        )
    )
    digests.append(
        _digest_entry(
            paths.clustering_dir / "metrics.json",
            "chỉ số đánh giá phân cụm (Silhouette, Davies-Bouldin, Calinski-Harabasz)",
            required=True,
            missing_note="thiếu tệp bắt buộc metrics.json",
        )
    )
    if paths.clustering_dir.is_dir():
        known = {"cluster_assignments.csv", "cluster_profiles.csv", "metrics.json"}
        for extra in sorted(paths.clustering_dir.iterdir()):
            if extra.is_file() and extra.name not in known:
                digests.append(
                    _digest_entry(
                        extra,
                        "model/preprocessor hoặc metadata bổ sung của TV3",
                        required=False,
                    )
                )
    for fig_path in h05.figures:
        digests.append(
            _digest_entry(
                fig_path,
                "biểu đồ PCA / bản đồ phân vùng khí hậu",
                required=False,
                display_name=f"clustering/{fig_path.name}",
            )
        )
    return digests


def _collect_h06_digests(paths: DashboardPaths, h06: H06Package) -> list[FileArtifactDigest]:
    role_map: dict[str, str] = {
        "rain_model_bundle.joblib": "model bundle dự đoán mưa đã niêm phong",
        "metrics.json": "chỉ số đánh giá tổng hợp Test 2024",
        "metrics_by_city.csv": (
            f"{len(h06.metrics_by_city_df)} dòng breakdown theo tỉnh"
            if h06.metrics_by_city_df is not None
            else "bảng metrics theo 63 tỉnh"
        ),
        "metrics_by_season.csv": (
            f"{len(h06.metrics_by_season_df)} dòng breakdown theo mùa"
            if h06.metrics_by_season_df is not None
            else "bảng metrics theo 4 mùa khí tượng"
        ),
        "metrics_by_region.csv": (
            f"{len(h06.metrics_by_region_df)} dòng breakdown theo vùng"
            if h06.metrics_by_region_df is not None
            else "bảng metrics theo vùng địa lý"
        ),
        "metrics_60_grids.csv": "bảng đối chiếu độ nhạy 60 ô lưới ERA5 duy nhất",
        "test_predictions.parquet": "dự báo chi tiết tập Test 2024 đã niêm phong",
        "inference_2024_12_31_features.parquet": (
            f"{len(h06.inference_last_day_df)} dòng input mẫu ngày biên 2024-12-31"
            if h06.inference_last_day_df is not None
            else "bảng đặc trưng mẫu suy luận ngày cuối 2024-12-31"
        ),
        "baselines_bundle.json": "kết quả đối chiếu mô hình cơ sở (baselines)",
        "validation_comparison.csv": "bảng so sánh ứng viên trên tập Validation 2022–2023",
        "threshold_sweep_val.csv": "bảng quét ngưỡng quyết định trên Validation",
        "locked_selection.json": "hồ sơ khóa lựa chọn mô hình trước khi chấm Test",
    }
    required_set = set(H06_REQUIRED_SEALED_FILES)
    digests: list[FileArtifactDigest] = []
    for fname in H06_FULL_12_FILES:
        fpath = paths.prediction_dir / fname
        is_req = fname in required_set
        if fpath.is_file() or is_req:
            digests.append(
                _digest_entry(
                    fpath,
                    role_map.get(fname, "tệp thành phần gói H06"),
                    required=is_req,
                )
            )
    for fig_path in h06.figures:
        digests.append(
            _digest_entry(
                fig_path,
                "hình đánh giá mô hình dự đoán mưa",
                required=False,
                display_name=f"prediction/{fig_path.name}",
            )
        )
    return digests


def _find_valid_8d_window_candidate(
    daily_35_df: pd.DataFrame,
    preferred_city_id: str | None = None,
    preferred_obs_date: date | None = None,
) -> tuple[str, date] | None:
    """Locate a deterministic (city_id, obs_date) having 8 consecutive 24h days."""
    work = daily_35_df
    date_col = (
        "date_norm"
        if "date_norm" in work.columns
        else ("obs_date" if "obs_date" in work.columns else "date")
    )
    all_cities = sorted(work["city_id"].dropna().astype(str).unique().tolist())
    ordered_cities: list[str] = []
    for cand in (preferred_city_id, "ha_noi"):
        if cand and cand in all_cities and cand not in ordered_cities:
            ordered_cities.append(cand)
    for cid in all_cities:
        if cid not in ordered_cities:
            ordered_cities.append(cid)

    for cid in ordered_cities:
        sub = work.loc[work["city_id"] == cid]
        if "hours_in_day" in sub.columns:
            sub = sub.loc[pd.to_numeric(sub["hours_in_day"], errors="coerce") == 24]
        if len(sub) < HISTORY_WINDOW_DAYS + 1:
            continue
        valid_dates = sorted(set(pd.to_datetime(sub[date_col]).dt.date.tolist()), reverse=True)
        valid_set = set(valid_dates)
        if preferred_obs_date is not None and preferred_obs_date in valid_set:
            needed = {
                preferred_obs_date - timedelta(days=offset)
                for offset in range(HISTORY_WINDOW_DAYS + 1)
            }
            if needed.issubset(valid_set):
                return cid, preferred_obs_date
        for obs_d in valid_dates:
            needed = {
                obs_d - timedelta(days=offset) for offset in range(HISTORY_WINDOW_DAYS + 1)
            }
            if needed.issubset(valid_set):
                return cid, obs_d
    return None


def run_h06_sample_inference_check(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    h06: H06Package,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> SampleInferenceCheck:
    """Perform read-only sample inference & cross-path parity check when H06 is READY."""
    if h06.check.status != "READY" or h06.bundle is None:
        return SampleInferenceCheck(
            status="SKIPPED",
            summary="Bỏ qua kiểm tra suy luận mẫu vì gói H06 chưa ở trạng thái READY.",
        )

    bundle = h06.bundle
    canonical_cities = set(locations_df["city_id"].astype(str).tolist())
    modes_checked: list[str] = []
    errors: list[str] = []

    batch_df: pd.DataFrame | None = None
    sample_city_id: str | None = None
    obs_date_val: date | None = None
    target_date_str: str | None = None
    prob_val: float | None = None
    pred_val: int | None = None
    thr_val: float | None = float(bundle["threshold"])
    batch_rows: int | None = None
    parity_diff: float | None = None

    if h06.inference_last_day_df is not None:
        try:
            batch_df = run_batch_feature_offline_inference(
                bundle,
                h06.inference_last_day_df,
                locations_df,
                expected_dataset_version=expected_dataset_version,
            )
            if len(batch_df) == 0:
                errors.append("Bảng suy luận mẫu inference_2024_12_31_features.parquet trả về 0 dòng.")
            else:
                bad_probs = (
                    batch_df["prob_rain"].isna()
                    | (batch_df["prob_rain"] < 0.0)
                    | (batch_df["prob_rain"] > 1.0)
                )
                if bool(bad_probs.any()):
                    errors.append("Xác suất prob_rain nằm ngoài đoạn [0, 1] hoặc NaN khi chạy batch inference.")
                expected_preds = (batch_df["prob_rain"] >= float(bundle["threshold"])).astype(int)
                if not bool((batch_df["pred_rain"].astype(int) == expected_preds).all()):
                    errors.append("Nhãn pred_rain không khớp quy tắc prob_rain >= threshold trên batch mẫu.")
                modes_checked.append("batch_features")
                batch_rows = len(batch_df)
                if "ha_noi" in set(batch_df["city_id"].astype(str)):
                    pick_row = batch_df.loc[batch_df["city_id"] == "ha_noi"].iloc[0]
                else:
                    pick_row = batch_df.sort_values("city_id").iloc[0]
                sample_city_id = str(pick_row["city_id"])
                if "obs_date" in pick_row.index and pd.notna(pick_row["obs_date"]):
                    obs_date_val = pd.to_datetime(pick_row["obs_date"]).date()
                if "target_date" in pick_row.index and pd.notna(pick_row["target_date"]):
                    target_date_str = str(pd.to_datetime(pick_row["target_date"]).date().isoformat())
                prob_val = float(pick_row["prob_rain"])
                pred_val = int(pick_row["pred_rain"])
                thr_val = float(pick_row["threshold"])
        except Exception as exc:
            errors.append(f"Lỗi chạy predict_rain trên inference_2024_12_31_features.parquet: {exc}")

    if paths.prediction_dataset_path.is_file():
        try:
            daily_35_df = load_prediction_daily_input(
                paths.prediction_dataset_path,
                canonical_cities=canonical_cities,
                expected_dataset_version=expected_dataset_version,
            )
            candidate = _find_valid_8d_window_candidate(
                daily_35_df,
                preferred_city_id=sample_city_id,
                preferred_obs_date=obs_date_val,
            )
            if candidate is None:
                errors.append(
                    "daily_prediction_dataset.parquet không có cửa sổ 8 ngày liên tiếp đủ 24 giờ để kiểm tra suy luận."
                )
            else:
                chosen_city, chosen_obs = candidate
                single_res = run_single_city_offline_inference(
                    bundle,
                    daily_35_df,
                    city_id=chosen_city,
                    obs_date=chosen_obs,
                    expected_dataset_version=expected_dataset_version,
                )
                modes_checked.append("single_city_8d")
                sample_city_id = single_res.city_id
                obs_date_val = single_res.obs_date
                target_date_str = single_res.target_date.isoformat()
                prob_val = single_res.prob_rain
                pred_val = single_res.pred_rain
                thr_val = single_res.threshold

                if batch_df is not None and "obs_date" in batch_df.columns:
                    batch_obs = pd.to_datetime(batch_df["obs_date"]).dt.date
                    matched = batch_df.loc[
                        (batch_df["city_id"].astype(str) == chosen_city)
                        & (batch_obs == chosen_obs)
                    ]
                    if len(matched) == 1:
                        b_prob = float(matched.iloc[0]["prob_rain"])
                        b_pred = int(matched.iloc[0]["pred_rain"])
                        parity_diff = abs(b_prob - single_res.prob_rain)
                        if parity_diff > 1e-9 or b_pred != single_res.pred_rain:
                            errors.append(
                                f"Lệch parity suy luận tại ({chosen_city}, {chosen_obs.isoformat()}): "
                                f"batch=({b_prob:.9f}, {b_pred}) vs single_8d=({single_res.prob_rain:.9f}, {single_res.pred_rain})"
                            )
                        else:
                            modes_checked.append("cross_path_parity")
        except Exception as exc:
            errors.append(
                f"Lỗi kiểm tra run_single_city_offline_inference từ {paths.prediction_dataset_path}: {exc}"
            )

    if errors:
        return SampleInferenceCheck(
            status="FAILED",
            summary="Kiểm tra suy luận mẫu H06 THẤT BẠI: " + "; ".join(errors),
            modes_checked=modes_checked,
            sample_city_id=sample_city_id,
            obs_date=obs_date_val.isoformat() if obs_date_val else None,
            target_date=target_date_str,
            prob_rain=prob_val,
            pred_rain=pred_val,
            threshold=thr_val,
            batch_row_count=batch_rows,
            parity_max_abs_diff=parity_diff,
            errors=errors,
        )

    if not modes_checked:
        return SampleInferenceCheck(
            status="SKIPPED",
            summary=(
                "Chưa có inference_2024_12_31_features.parquet hoặc daily_prediction_dataset.parquet "
                "để chạy đối chiếu suy luận mẫu."
            ),
        )

    parity_clause = (
        f", khớp parity 2 luồng (|Δp|={parity_diff:.2e})"
        if parity_diff is not None
        else ""
    )
    batch_clause = f", batch={batch_rows} dòng" if batch_rows is not None else ""
    obs_str = obs_date_val.isoformat() if obs_date_val else "N/A"
    summary = (
        f"PASSED ({'+'.join(modes_checked)}{batch_clause}): mẫu city_id={sample_city_id}, "
        f"obs_date={obs_str} -> target_date={target_date_str}, "
        f"prob_rain={prob_val:.4f}, pred_rain={pred_val}, threshold={thr_val:.2f}{parity_clause}"
    )
    return SampleInferenceCheck(
        status="PASSED",
        summary=summary,
        modes_checked=modes_checked,
        sample_city_id=sample_city_id,
        obs_date=obs_str if obs_date_val else None,
        target_date=target_date_str,
        prob_rain=prob_val,
        pred_rain=pred_val,
        threshold=thr_val,
        batch_row_count=batch_rows,
        parity_max_abs_diff=parity_diff,
    )


def inspect_all_tv5_handoffs(
    paths: DashboardPaths,
    *,
    require_full_calendar: bool = True,
    expected_dataset_version: str = EXPECTED_DATASET_VERSION,
) -> HandoffInspectionReport:
    """Inspect TV1 metadata and incoming H04, H05, H06 packages strictly in read-only mode."""
    inspected_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    git_commit = _detect_git_commit(REPO_ROOT)
    env_summary = _collect_environment_summary()

    try:
        locations_df, _ = load_locations_catalog(
            paths.locations_path,
            geojson_path=paths.geojson_path,
            expected_city_count=EXPECTED_CITY_COUNT,
        )
        locations_status: PackageStatus = "READY"
        locations_error: str | None = None
        city_count = len(locations_df)
        shared_count = int(locations_df["shares_era5_grid"].sum())
    except Exception as exc:
        locations_df = None
        locations_status = "BLOCKED"
        locations_error = str(exc)
        city_count = 0
        shared_count = 0

    if locations_df is None:
        loc_err = f"Phụ thuộc danh mục địa điểm TV1 bị chặn: {locations_error}"
        h04 = H04Package(
            check=ContractCheckResult(
                package_id="H04",
                owner="TV2",
                status="BLOCKED",
                summary="BLOCKED — Không thể kiểm nhận H04 do lỗi danh mục địa điểm chuẩn TV1.",
                errors=[loc_err],
                checked_paths={"locations_path": str(paths.locations_path)},
            )
        )
        h05 = H05Package(
            check=ContractCheckResult(
                package_id="H05",
                owner="TV3",
                status="BLOCKED",
                summary="BLOCKED — Không thể kiểm nhận H05 do lỗi danh mục địa điểm chuẩn TV1.",
                errors=[loc_err],
                checked_paths={"locations_path": str(paths.locations_path)},
            )
        )
        h06 = H06Package(
            check=ContractCheckResult(
                package_id="H06",
                owner="TV4",
                status="BLOCKED",
                summary="BLOCKED — Không thể kiểm nhận H06 do lỗi danh mục địa điểm chuẩn TV1.",
                errors=[loc_err],
                checked_paths={"locations_path": str(paths.locations_path)},
            )
        )
        inf_check = SampleInferenceCheck(
            status="SKIPPED",
            summary="Bỏ qua kiểm tra suy luận mẫu do thiếu danh mục địa điểm chuẩn TV1.",
        )
    else:
        h04 = validate_and_load_h04(
            paths,
            locations_df,
            expected_dataset_version=expected_dataset_version,
            require_full_calendar=require_full_calendar,
        )
        h05 = validate_and_load_h05(
            paths,
            locations_df,
            expected_dataset_version=expected_dataset_version,
        )
        h06 = validate_and_load_h06(
            paths,
            locations_df,
            expected_dataset_version=expected_dataset_version,
        )
        inf_check = run_h06_sample_inference_check(
            paths,
            locations_df,
            h06,
            expected_dataset_version=expected_dataset_version,
        )
        if inf_check.status == "FAILED":
            h06.check.errors.extend(
                [f"BLOCKED (H06 — TV4): {msg}" for msg in inf_check.errors]
            )
            h06.check.status = "BLOCKED"
            h06.check.summary = (
                "BLOCKED — Gói H06 thất bại ở bước kiểm tra suy luận mẫu / parity API TV4."
            )

    file_digests = {
        "H04": _collect_h04_digests(paths, h04),
        "H05": _collect_h05_digests(paths, h05),
        "H06": _collect_h06_digests(paths, h06),
    }

    return HandoffInspectionReport(
        paths=paths,
        require_full_calendar=require_full_calendar,
        inspected_at_utc=inspected_at,
        git_commit=git_commit,
        environment_summary=env_summary,
        locations_status=locations_status,
        locations_error=locations_error,
        city_count=city_count,
        shared_grid_city_count=shared_count,
        h04=h04,
        h05=h05,
        h06=h06,
        h06_inference_check=inf_check,
        file_digests=file_digests,
    )


def _format_digest_list(digests: Sequence[FileArtifactDigest]) -> str:
    if not digests:
        return "Không tìm thấy tệp nào trong thư mục đích"
    rendered: list[str] = []
    for item in digests:
        sha_str = item.sha256 if item.exists and item.sha256 else "MISSING"
        rendered.append(f"{item.name} | {sha_str} | {item.role_or_rows}")
    return "; ".join(rendered)


def format_handoff_receipt_markdown(
    report: HandoffInspectionReport,
    package_id: HandoffId,
) -> str:
    """Format an exact 18-line Vietnamese handoff receipt matching docs/data_artifact_delivery.md Section 6."""
    check = report.get_package_check(package_id)
    digests = report.file_digests.get(package_id, [])
    check_date = report.inspected_at_utc[:10]

    meta_by_pkg: dict[HandoffId, dict[str, str]] = {
        "H04": {
            "title": "H04 / UI-03 (Tích hợp tổng quan chất lượng dữ liệu & EDA 2010–2024)",
            "sender": "TV2",
            "reviewer": "TV1 (review hợp đồng dữ liệu & lịch ngày)",
            "mapping": (
                f"<repo>/data/processed/ -> {report.paths.processed_dir} "
                f"(metadata dự phòng: {report.paths.repo_meta_dir}; "
                f"hình DQ/EDA: {report.paths.figures_dq_dir}, {report.paths.figures_eda_dir})"
            ),
            "schema": (
                f"weather_daily.parquet đúng 22 cột DAILY_CONTRACT_COLUMNS; {EXPECTED_CITY_COUNT} tỉnh "
                f"({EXPECTED_GRID_COUNT} ô lưới ERA5, 3 cặp trùng lưới); đơn vị °C, mm, giờ (>=0.1 mm/h), "
                f"km/h, ° [0,360), hPa, %; phạm vi 2010-01-01..2024-12-31 "
                f"({'bắt buộc đủ ' + str(EXPECTED_DAILY_ROWS) + ' dòng' if report.require_full_calendar else 'chế độ kiểm thử cho phép cửa sổ ngày rút gọn'}), "
                "ngoại lệ biên 2010-01-01 có 17 giờ."
            ),
            "how_to_check": (
                "Chạy `python scripts/verify_tv5_handoffs.py` gọi `validate_and_load_h04` "
                "(kiểm tra 22 cột, dataset_version, 63 khóa city_id, không trùng (city_id, date), "
                "bất biến T_min <= T_mean <= T_max, độ ẩm/mây [0,100]%, mưa/gió >= 0, hướng gió [0,360); "
                "tuyệt đối không chạy lại tổng hợp hourly)."
            ),
        },
        "H05": {
            "title": "H05 / UI-04 (Tích hợp phân cụm khí hậu 63 tỉnh, hồ sơ cụm & PCA/bản đồ)",
            "sender": "TV3",
            "reviewer": "TV4 (review phương pháp phân cụm, bộ chỉ số & độ ổn định)",
            "mapping": (
                f"<repo>/models/clustering/ -> {report.paths.clustering_dir}; "
                f"<repo>/reports/figures/clustering/ -> {report.paths.figures_clustering_dir}"
            ),
            "schema": (
                f"cluster_assignments.csv đúng 5 cột (dataset_version, model_version, city_id, cluster_id, "
                f"distance_to_centroid; cho phép NA nếu thuật toán không dùng centroid) × {EXPECTED_CITY_COUNT} tỉnh; "
                "cluster_profiles.csv bao phủ đủ mã cụm; metrics.json khớp phiên bản và đủ 3 chỉ số "
                "Silhouette, Davies–Bouldin, Calinski–Harabasz; không dùng biến địa lý để ép cụm."
            ),
            "how_to_check": (
                "Chạy `python scripts/verify_tv5_handoffs.py` gọi `validate_and_load_h05` "
                "kiểm tra đồng bộ dataset_version/model_version, trích xuất 3 metrics và join 1-1 "
                "với configs/locations.csv theo city_id (chỉ đọc kết quả, không fit lại clustering)."
            ),
        },
        "H06": {
            "title": "H06 / UI-05..06 (Tích hợp mô hình dự đoán mưa ngày kế tiếp, suy luận & hiệu năng)",
            "sender": "TV4",
            "reviewer": "TV3 (review chuyên môn); TV1 (đối chiếu provenance & khóa niêm phong)",
            "mapping": (
                f"{WORKSPACE_WORK_DIR / 'models' / 'prediction'} -> {report.paths.prediction_dir}; "
                f"lịch sử suy luận 35 cột -> {report.paths.prediction_dataset_path}; "
                f"hình -> {report.paths.figures_prediction_dir}"
            ),
            "schema": (
                "rain_model_bundle.joblib + metrics.json + 4 bảng breakdown (city 63 tỉnh, season, region, 60 grids) "
                "trong bộ 12 tệp mục 7.1; nhãn mưa t+1 >= 1.0 mm; output suy luận 8 cột "
                "(city_id, obs_date, target_date, prob_rain, pred_rain, threshold, dataset_version, model_version); "
                "ngoại lệ 2024-12-31 -> 2025-01-01 ngoại mẫu không có nhãn thực tế."
            ),
            "how_to_check": (
                "Chạy `python scripts/verify_tv5_handoffs.py` gọi `load_model_bundle`, "
                "`verify_bundle_matches_metrics`, đối chiếu phiên bản toàn bộ CSV breakdown và chạy "
                "`predict_rain` / `run_single_city_offline_inference` trên cửa sổ 8 ngày đủ 24 giờ "
                "(tuyệt đối không huấn luyện lại hay chạy evaluate-test trên holdout 2024)."
            ),
        },
    }
    meta = meta_by_pkg[package_id]

    ds_ver = check.dataset_version if check.dataset_version else "CHƯA XÁC ĐỊNH (tệp thiếu hoặc lỗi)"
    if package_id == "H04":
        model_ver = "không áp dụng (gói dữ liệu thời tiết ngày & EDA không có model)"
    else:
        model_ver = check.model_version if check.model_version else "CHƯA XÁC ĐỊNH (tệp thiếu hoặc lỗi)"

    is_accepted = check.status == "READY"
    verdict = (
        "ACCEPTED"
        if is_accepted
        else f"REJECTED (trạng thái hệ thống: {check.status} — giao trả chủ gói {check.owner})"
    )

    if package_id == "H04":
        evidence = (
            f"{check.summary} (số dòng daily={check.details.get('daily_rows', 0):,}, "
            f"quality_report={check.details.get('has_quality_report', False)}, "
            f"climate_profiles={check.details.get('has_climate_profiles', False)}, "
            f"hình DQ={check.details.get('dq_figure_count', 0)}, hình EDA={check.details.get('eda_figure_count', 0)})."
        )
    elif package_id == "H05":
        scores = check.details.get("scores", {})
        score_txt = (
            f"Silhouette={scores.get('silhouette'):.4f}, "
            f"Davies-Bouldin={scores.get('davies_bouldin'):.4f}, "
            f"Calinski-Harabasz={scores.get('calinski_harabasz'):.2f}"
            if isinstance(scores, dict) and {"silhouette", "davies_bouldin", "calinski_harabasz"}.issubset(scores)
            else "chưa trích xuất đủ 3 chỉ số"
        )
        evidence = (
            f"{check.summary} ({score_txt}; số hình={check.details.get('figure_count', 0)})."
        )
    else:
        evidence = f"{check.summary} | Kiểm tra suy luận mẫu: {report.h06_inference_check.summary}"

    issues: list[str] = []
    if check.errors:
        issues.extend(check.errors)
    if check.warnings:
        issues.extend([f"[Cảnh báo] {w}" for w in check.warnings])
    if not issues:
        if package_id == "H04":
            issues.append(
                "Không có lỗi hợp đồng; giữ lưu ý 3 cặp tỉnh dùng chung ô lưới ERA5 (60 lưới / 63 tỉnh) và ngày biên 2010-01-01 có 17 giờ."
            )
        elif package_id == "H05":
            issues.append(
                "Không có lỗi hợp đồng; lưu ý diễn giải 3 cặp tỉnh dùng chung ô lưới ERA5 khi trình bày bản đồ cụm."
            )
        else:
            issues.append(
                "Không có lỗi hợp đồng; ngày 2024-12-31 -> 2025-01-01 chỉ minh họa suy luận ngoại mẫu và không chạm holdout_receipt_registry."
            )

    next_action = (
        f"Không có lỗi chặn — TV5 tích hợp chính thức {package_id} vào dashboard/báo cáo; TV1 tổng hợp trạng thái vào H08."
        if is_accepted
        else f"{check.owner} xử lý toàn bộ lỗi hợp đồng nêu trên, cập nhật phiên bản/checksum và gửi TV5 chạy kiểm nhận lại."
    )

    lines = [
        f"Mã bàn giao / đầu việc: {_one_line(meta['title'])}",
        f"Người gửi: {_one_line(meta['sender'])}",
        "Người nhận: TV5",
        f"Reviewer chuyên môn: {_one_line(meta['reviewer'])}",
        f"Ngày gửi / ngày kiểm nhận: {check_date} (kiểm nhận tự động lúc {report.inspected_at_utc})",
        f"Commit code: {_one_line(report.git_commit)}",
        f"dataset_version: {_one_line(ds_ver)}",
        f"model_version: {_one_line(model_ver)}",
        "Kênh/vị trí trao đổi nội bộ: Thư mục bàn giao cục bộ trên máy nhận (không chứa credential hay token truy cập)",
        f"Mapping thư mục nguồn → đích: {_one_line(meta['mapping'])}",
        f"Môi trường thư viện / hướng dẫn cài: {_one_line(report.environment_summary)}",
        f"Tệp | SHA-256 | số dòng hoặc vai trò: {_one_line(_format_digest_list(digests))}",
        f"Schema, đơn vị, phạm vi và ngoại lệ: {_one_line(meta['schema'])}",
        f"Cách kiểm tra / input mẫu / output kỳ vọng: {_one_line(meta['how_to_check'])}",
        f"Kết quả trên máy nhận: {_one_line(verdict)}",
        f"Bằng chứng kiểm tra: {_one_line(evidence)}",
        f"Lỗi/giới hạn còn lại: {_one_line('; '.join(issues))}",
        f"Người xử lý lỗi / lần kiểm nhận tiếp theo: {_one_line(next_action)}",
    ]

    assert len(lines) == len(RECEIPT_TEMPLATE_PREFIXES) == 18
    for line, expected_prefix in zip(lines, RECEIPT_TEMPLATE_PREFIXES):
        assert line.startswith(expected_prefix), f"Line mismatch: {line!r} vs {expected_prefix!r}"

    return "\n".join(lines) + "\n"


def emit_handoff_receipts(
    report: HandoffInspectionReport,
    output_dir: Path,
) -> dict[HandoffId, Path]:
    """Write H04_receipt.md, H05_receipt.md, and H06_receipt.md to output_dir."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: dict[HandoffId, Path] = {}
    for pkg_id in ("H04", "H05", "H06"):
        out_path = target_dir / f"{pkg_id}_receipt.md"
        content = format_handoff_receipt_markdown(report, pkg_id)
        out_path.write_text(content, encoding="utf-8")
        written[pkg_id] = out_path
    return written


def format_human_report(
    report: HandoffInspectionReport,
    written_receipts: Mapping[str, Path] | None = None,
) -> str:
    """Render a concise Vietnamese diagnostic overview for terminal output."""
    out: list[str] = [
        "=== BÁO CÁO KIỂM NHẬN GÓI BÀN GIAO TV5 (CHỈ ĐỌC — KHÔNG RETRAIN / KHÔNG CHẤM HOLDOUT) ===",
        f"Thời điểm kiểm nhận (UTC): {report.inspected_at_utc}",
        f"Commit hiện tại          : {report.git_commit}",
        f"Chế độ lịch ngày H04     : {'Đầy đủ 2010–2024 (345.177 dòng)' if report.require_full_calendar else 'Cho phép lịch rút gọn (--allow-partial-calendar)'}",
        f"Danh mục địa điểm (TV1)  : [{report.locations_status}] {report.city_count} tỉnh/thành ({report.shared_grid_city_count} tỉnh thuộc 3 cặp chung ô lưới ERA5)",
    ]
    if report.locations_error:
        out.append(f"  ! Lỗi TV1: {report.locations_error}")

    for pkg_id in ("H04", "H05", "H06"):
        chk = report.get_package_check(pkg_id)
        verdict = "ACCEPTED" if chk.status == "READY" else "REJECTED"
        out.append("")
        out.append(
            f"[{pkg_id}] Chủ gói: {chk.owner} | Trạng thái: {chk.status} | Kết luận biên bản: {verdict}"
        )
        out.append(f"  Tóm tắt : {chk.summary}")
        out.append(
            f"  Phiên bản: dataset_version={chk.dataset_version or 'N/A'}, model_version={chk.model_version or 'N/A'}"
        )
        for err in chk.errors:
            out.append(f"  [LỖI]     {err}")
        for warn in chk.warnings:
            out.append(f"  [LƯU Ý]   {warn}")
        if pkg_id == "H06":
            out.append(
                f"  [SUY LUẬN MẪU] [{report.h06_inference_check.status}] {report.h06_inference_check.summary}"
            )

    if written_receipts:
        out.append("")
        out.append("Đã ghi biên bản bàn giao theo mẫu 18 dòng (Mục 6 docs/data_artifact_delivery.md):")
        for pkg_id, rpath in written_receipts.items():
            out.append(f"  - {pkg_id}: {rpath}")

    out.append("")
    out.append(
        f"TỔNG KẾT TÍCH HỢP TV5: {'SẴN SÀNG (ALL READY)' if report.all_ready else 'CHƯA ĐỦ ĐIỀU KIỆN NGHIỆM THU (CÓ GÓI BLOCKED)'}"
    )
    return "\n".join(out)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser covering all DashboardPaths overrides and verification options."""
    parser = argparse.ArgumentParser(
        description=(
            "Kiểm nhận chỉ đọc các gói bàn giao H04 (TV2), H05 (TV3), H06 (TV4) cho TV5 "
            "và xuất biên bản bàn giao 18 dòng theo docs/data_artifact_delivery.md Mục 6."
        )
    )
    parser.add_argument("--locations-path", default=None, help="Đường dẫn tới configs/locations.csv")
    parser.add_argument(
        "--geojson-path",
        default=None,
        help="Đường dẫn tới configs/geojson/vietnam_provinces.geojson",
    )
    parser.add_argument(
        "--repo-meta-dir",
        default=None,
        help="Thư mục metadata trong repo (mặc định: data/PROCESSED)",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Thư mục đầu ra H04 của TV2 (mặc định: data/processed)",
    )
    parser.add_argument(
        "--clustering-dir",
        default=None,
        help="Thư mục đầu ra H05 của TV3 (mặc định: models/clustering)",
    )
    parser.add_argument(
        "--prediction-dir",
        default=None,
        help="Thư mục đầu ra H06 đã niêm phong của TV4 (mặc định: ../_work_data/models/prediction)",
    )
    parser.add_argument(
        "--prediction-dataset-path",
        default=None,
        help="Đường dẫn tới daily_prediction_dataset.parquet (35 cột) để kiểm tra cửa sổ 8 ngày",
    )
    parser.add_argument(
        "--figures-clustering-dir",
        default=None,
        help="Thư mục hình phân cụm H05 (mặc định: reports/figures/clustering)",
    )
    parser.add_argument(
        "--figures-prediction-dir",
        default=None,
        help="Thư mục hình dự đoán mưa H06 (mặc định: reports/figures/prediction)",
    )

    cal_group = parser.add_mutually_exclusive_group()
    cal_group.add_argument(
        "--require-full-calendar",
        dest="require_full_calendar",
        action="store_true",
        help=f"Yêu cầu đủ {EXPECTED_DAILY_ROWS:,} dòng lịch 2010–2024 trong weather_daily.parquet (mặc định)",
    )
    cal_group.add_argument(
        "--allow-partial-calendar",
        dest="require_full_calendar",
        action="store_false",
        help="Cho phép cửa sổ lịch rút gọn (hữu ích khi kiểm thử trên fixture tổng hợp nhỏ)",
    )
    parser.set_defaults(require_full_calendar=True)

    parser.add_argument(
        "--emit-receipts-dir",
        type=Path,
        default=None,
        help="Thư mục xuất biên bản bàn giao điền sẵn (H04_receipt.md, H05_receipt.md, H06_receipt.md)",
    )
    parser.add_argument(
        "--json",
        dest="emit_json",
        action="store_true",
        help="Xuất báo cáo tóm tắt dạng JSON ra stdout",
    )
    parser.add_argument(
        "--strict-exit-code",
        action="store_true",
        help="Thoát với mã lỗi 1 nếu bất kỳ gói nào (H04, H05, H06) không ở trạng thái READY",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """CLI entry point returning 0 (or 1 under --strict-exit-code when any package is not READY)."""
    stdout_enc = getattr(sys.stdout, "encoding", None)
    if (
        isinstance(stdout_enc, str)
        and stdout_enc.lower().replace("-", "") != "utf8"
        and hasattr(sys.stdout, "reconfigure")
    ):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass

    effective_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    args = parser.parse_args(effective_argv)

    paths = DashboardPaths.from_env_and_args(argv=effective_argv, environ=environ)
    report = inspect_all_tv5_handoffs(
        paths,
        require_full_calendar=bool(args.require_full_calendar),
    )

    written_receipts: dict[HandoffId, Path] | None = None
    if args.emit_receipts_dir is not None:
        written_receipts = emit_handoff_receipts(report, args.emit_receipts_dir)

    if args.emit_json:
        payload = report.to_summary_dict()
        if written_receipts is not None:
            payload["emitted_receipts"] = {k: str(v) for k, v in written_receipts.items()}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_human_report(report, written_receipts=written_receipts))

    if args.strict_exit_code and not report.all_ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
