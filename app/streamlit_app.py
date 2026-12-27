"""Bảng điều hành Phân tích Khí hậu và Dự báo Mưa Việt Nam giai đoạn 2010 đến 2024.

Thiết kế theo phong cách bảng quản trị sáng:
- Thanh mục lục 5 chuyên đề nằm ngang một hàng ở góc trên bên trái, biểu trưng Khí hậu và Dự báo Việt Nam đặt ở góc trên bên phải.
- Toàn bộ khu vực nội dung, biểu đồ, hình ảnh và bảng tự dựng đều nằm gọn trong khung trắng có viền phân tách rõ ràng.
- Không hiển thị mã nguồn kho lưu trữ, đường dẫn ổ đĩa, mã phiên bản kỹ thuật hay trạng thái bàn giao nội bộ.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from app.config import (
    CLIMATE_PROFILE_LABELS,
    DATE_END,
    DATE_START,
    EXPECTED_CITY_COUNT,
    EXPECTED_DAILY_ROWS,
    EXPECTED_DAYS_PER_CITY,
    EXPECTED_GRID_COUNT,
    FIRST_BOUNDARY_HOURS,
    OUT_OF_SAMPLE_OBS_DATE,
    OUT_OF_SAMPLE_TARGET_DATE,
    RAIN_DAY_THRESHOLD_MM,
    REGION_ORDER,
    SEASON_MAP,
    UNIT_SPECS,
    DashboardPaths,
    dir_fingerprint,
    file_fingerprint,
)
from app.contracts import (
    H06_FULL_12_FILES,
    H04Package,
    H05Package,
    H06Package,
    load_locations_catalog,
    load_prediction_daily_input,
    run_batch_feature_offline_inference,
    run_single_city_offline_inference,
    validate_and_load_h04,
    validate_and_load_h05,
    validate_and_load_h06,
)
from app.mock_fixtures import (
    build_mock_h04_package,
    build_mock_h05_package,
    build_mock_h06_package,
)
from app.ui_components import (
    BI_AMBER,
    BI_BLUE,
    BI_COLOR_SEQUENCE,
    BI_CORAL,
    BI_GREEN,
    BI_NAVY,
    DQ_FIGURE_CAPTIONS,
    EDA_FIGURE_CAPTIONS,
    ERA5_ATTRIBUTION,
    FONT_STACK,
    PREDICTION_FIGURE_CAPTIONS,
    REGION_COLOR_MAP,
    SEASON_DISPLAY_NAMES_CLEAN,
    apply_bi_plotly_layout,
    build_8day_history_figure,
    build_animated_monthly_climate_cycle,
    build_bi_arc_gauge,
    build_cluster_profile_chart,
    build_cluster_radar_chart,
    build_confusion_matrix_figure,
    build_dq_rain_stratification_chart,
    build_feature_importance_and_grid_sensitivity_charts,
    build_interactive_geo_climate_scatter,
    build_interactive_wind_rose_chart,
    build_interannual_warming_trend_chart,
    build_model_baseline_comparison_chart,
    build_probability_gauge_figure,
    build_rain_drivers_correlation_chart,
    build_regional_elevation_interactive_chart,
    build_season_region_performance_charts,
    build_shared_grid_note,
    build_shared_grid_pairs_table,
    build_threshold_and_calibration_charts,
    build_vietnam_choropleth_map,
    format_centroid_distance,
    get_page_theme,
    get_variable_label_and_unit,
    inject_chart_and_kpi_animators,
    inject_custom_css,
    inject_page_background,
    prepare_vietnam_geojson,
    render_animated_bi_arc_gauge,
    render_animated_probability_gauge,
    render_bi_table,
    render_demo_notice,
    render_figure_gallery,
    render_kpi_card,
    render_page_hero,
    render_section_heading,
    render_top_right_vietnam_logo,
    render_unavailable_notice,
    strip_parenthetical_notes,
)
from src.prediction.config import HISTORY_WINDOW_DAYS

PAGE_OPTIONS: tuple[str, ...] = (
    "Tổng quan",
    "Khám phá khí hậu",
    "Phân cụm khí hậu",
    "Dự báo mưa",
    "Hiệu năng mô hình",
)

TEST_2024_BASELINES_TABLE: list[dict[str, Any]] = [
    {
        "Phương pháp dự báo": "Mô hình Rừng ngẫu nhiên 75 đặc trưng khí tượng",
        "Ngưỡng": 0.46,
        "PR AUC": 0.9201,
        "ROC AUC": 0.9135,
        "Điểm F1": 0.8488,
        "Precision": 0.8173,
        "Recall": 0.8828,
        "Độ chính xác": 0.8294,
        "Sai số Brier": 0.1186,
    },
    {
        "Phương pháp dự báo": "Dự báo quán tính theo trạng thái mưa hôm trước",
        "Ngưỡng": 0.50,
        "PR AUC": 0.7786,
        "ROC AUC": 0.8118,
        "Điểm F1": 0.8277,
        "Precision": 0.8279,
        "Recall": 0.8276,
        "Độ chính xác": 0.8132,
        "Sai số Brier": 0.1526,
    },
    {
        "Phương pháp dự báo": "Tần suất mưa lịch sử theo tỉnh và tháng ở ngưỡng mặc định",
        "Ngưỡng": 0.50,
        "PR AUC": 0.8467,
        "ROC AUC": 0.8334,
        "Điểm F1": 0.7825,
        "Precision": 0.7687,
        "Recall": 0.7968,
        "Độ chính xác": 0.7598,
        "Sai số Brier": 0.1664,
    },
    {
        "Phương pháp dự báo": "Tần suất mưa lịch sử theo tỉnh và tháng ở ngưỡng tối ưu",
        "Ngưỡng": 0.42,
        "PR AUC": 0.8467,
        "ROC AUC": 0.8334,
        "Điểm F1": 0.7751,
        "Precision": 0.6975,
        "Recall": 0.8721,
        "Độ chính xác": 0.7255,
        "Sai số Brier": 0.1664,
    },
    {
        "Phương pháp dự báo": "Dự báo mặc định theo lớp phổ biến luôn có mưa",
        "Ngưỡng": 0.50,
        "PR AUC": 0.5423,
        "ROC AUC": 0.5000,
        "Điểm F1": 0.7032,
        "Precision": 0.5423,
        "Recall": 1.0000,
        "Độ chính xác": 0.5423,
        "Sai số Brier": 0.4577,
    },
]

TEST_2024_SEASON_TABLE: list[dict[str, Any]] = [
    {"Mùa khí tượng": "Mùa Đông tháng 12 đến tháng 2", "Số mẫu": 5670, "Tỷ lệ mưa %": 34.02, "PR AUC": 0.8498, "ROC AUC": 0.9134, "Precision": 0.7685, "Recall": 0.7278, "Điểm F1": 0.7476, "Sai số Brier": 0.1148},
    {"Mùa khí tượng": "Mùa Xuân tháng 3 đến tháng 5", "Số mẫu": 5796, "Tỷ lệ mưa %": 39.01, "PR AUC": 0.8429, "ROC AUC": 0.8980, "Precision": 0.7470, "Recall": 0.8147, "Điểm F1": 0.7794, "Sai số Brier": 0.1300},
    {"Mùa khí tượng": "Mùa Hè tháng 6 đến tháng 8", "Số mẫu": 5796, "Tỷ lệ mưa %": 79.55, "PR AUC": 0.9491, "ROC AUC": 0.8428, "Precision": 0.8584, "Recall": 0.9493, "Điểm F1": 0.9015, "Sai số Brier": 0.1160},
    {"Mùa khí tượng": "Mùa Thu tháng 9 đến tháng 11", "Số mẫu": 5733, "Tỷ lệ mưa %": 64.00, "PR AUC": 0.9418, "ROC AUC": 0.9113, "Precision": 0.8305, "Recall": 0.9226, "Điểm F1": 0.8741, "Sai số Brier": 0.1134},
]

TEST_2024_REGION_TABLE: list[dict[str, Any]] = [
    {"Vùng khí hậu": "Đồng bằng sông Cửu Long", "Số mẫu": 4745, "Tỷ lệ mưa %": 56.27, "PR AUC": 0.9530, "ROC AUC": 0.9522, "Điểm F1": 0.9113, "Sai số Brier": 0.0805},
    {"Vùng khí hậu": "Đông Nam Bộ", "Số mẫu": 2190, "Tỷ lệ mưa %": 51.96, "PR AUC": 0.9360, "ROC AUC": 0.9436, "Điểm F1": 0.8861, "Sai số Brier": 0.0940},
    {"Vùng khí hậu": "Tây Nguyên", "Số mẫu": 1825, "Tỷ lệ mưa %": 51.56, "PR AUC": 0.9462, "ROC AUC": 0.9480, "Điểm F1": 0.8844, "Sai số Brier": 0.0892},
    {"Vùng khí hậu": "Đông Bắc Bộ", "Số mẫu": 3285, "Tỷ lệ mưa %": 57.99, "PR AUC": 0.9247, "ROC AUC": 0.9022, "Điểm F1": 0.8467, "Sai số Brier": 0.1256},
    {"Vùng khí hậu": "Tây Bắc Bộ", "Số mẫu": 2190, "Tỷ lệ mưa %": 54.89, "PR AUC": 0.9164, "ROC AUC": 0.9030, "Điểm F1": 0.8371, "Sai số Brier": 0.1267},
    {"Vùng khí hậu": "Duyên hải Nam Trung Bộ", "Số mẫu": 2920, "Tỷ lệ mưa %": 57.05, "PR AUC": 0.9022, "ROC AUC": 0.8774, "Điểm F1": 0.8252, "Sai số Brier": 0.1411},
    {"Vùng khí hậu": "Đồng bằng sông Hồng", "Số mẫu": 3650, "Tỷ lệ mưa %": 49.21, "PR AUC": 0.8720, "ROC AUC": 0.8775, "Điểm F1": 0.7861, "Sai số Brier": 0.1439},
    {"Vùng khí hậu": "Bắc Trung Bộ", "Số mẫu": 2190, "Tỷ lệ mưa %": 52.60, "PR AUC": 0.8664, "ROC AUC": 0.8484, "Điểm F1": 0.7797, "Sai số Brier": 0.1593},
]

TEST_2024_CONFUSION_MATRIX_REF: dict[str, int] = {
    "tn": 8065,
    "fp": 2460,
    "fn": 1462,
    "tp": 11008,
}


# ---------------------------------------------------------------------------
# Bộ nhớ đệm đọc dữ liệu nhanh
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def cached_locations_and_geojson(
    locations_path_str: str,
    geojson_path_str: str,
    locations_fp: tuple[str, int, int] | None,
    geojson_fp: tuple[str, int, int] | None,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    _ = (locations_fp, geojson_fp)
    loc_df, raw_gj = load_locations_catalog(
        Path(locations_path_str),
        Path(geojson_path_str),
    )
    assert raw_gj is not None
    merged_gj, island_overlays = prepare_vietnam_geojson(raw_gj)
    return loc_df, merged_gj, island_overlays


@st.cache_resource(show_spinner=False)
def cached_load_h04(
    paths: DashboardPaths,
    h04_fp: tuple[Any, ...],
    _locations_df: pd.DataFrame,
) -> H04Package:
    _ = h04_fp
    return validate_and_load_h04(paths, _locations_df)


@st.cache_resource(show_spinner=False)
def cached_load_h05(
    paths: DashboardPaths,
    h05_fp: tuple[Any, ...],
    _locations_df: pd.DataFrame,
) -> H05Package:
    _ = h05_fp
    return validate_and_load_h05(paths, _locations_df)


@st.cache_resource(show_spinner=False)
def cached_load_h06(
    paths: DashboardPaths,
    h06_fp: tuple[Any, ...],
    _locations_df: pd.DataFrame,
) -> H06Package:
    _ = h06_fp
    return validate_and_load_h06(paths, _locations_df)


@st.cache_resource(show_spinner=False)
def cached_load_prediction_daily_dataset(
    dataset_path_str: str,
    dataset_fp: tuple[str, int, int] | None,
    canonical_cities_tuple: tuple[str, ...],
) -> tuple[pd.DataFrame | None, str | None]:
    _ = dataset_fp
    try:
        df = load_prediction_daily_input(
            Path(dataset_path_str),
            canonical_cities=set(canonical_cities_tuple),
        )
        return df, None
    except Exception as exc:
        return None, str(exc)


@st.cache_resource(show_spinner=False)
def cached_build_mock_suite(
    locations_fp: tuple[str, int, int] | None,
    h04_meta_fp: tuple[Any, ...],
    h06_fig_fp: tuple[Any, ...],
    _paths: DashboardPaths,
    _locations_df: pd.DataFrame,
    _real_h04: H04Package,
    _real_h06: H06Package,
) -> tuple[H04Package, pd.DataFrame, H05Package, H06Package]:
    _ = (locations_fp, h04_meta_fp, h06_fig_fp)
    mock_h04, mock_daily_35 = build_mock_h04_package(_paths, _locations_df, real_h04=_real_h04)
    mock_h05 = build_mock_h05_package(_locations_df)
    mock_h06 = build_mock_h06_package(
        _locations_df,
        mock_daily_35,
        existing_figures=_real_h06.figures,
    )
    return mock_h04, mock_daily_35, mock_h05, mock_h06


@st.cache_data(show_spinner=False)
def cached_read_html_map(html_path_str: str, html_fp: tuple[str, int, int] | None) -> str:
    _ = html_fp
    return Path(html_path_str).read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def cached_batch_inference(
    model_version: str,
    dataset_version: str,
    h06_fp: tuple[Any, ...],
    is_mock: bool,
    _bundle: dict[str, Any],
    _inf_df: pd.DataFrame,
    _locations_df: pd.DataFrame,
) -> pd.DataFrame:
    _ = (model_version, dataset_version, h06_fp, is_mock)
    return run_batch_feature_offline_inference(_bundle, _inf_df, _locations_df)


def _compute_h04_fingerprint(paths: DashboardPaths) -> tuple[Any, ...]:
    return (
        str(paths.processed_dir),
        file_fingerprint(paths.weather_daily_path),
        file_fingerprint(paths.quality_report_path),
        file_fingerprint(paths.location_coverage_path),
        file_fingerprint(paths.climate_profiles_path),
        file_fingerprint(paths.split_summary_path),
        dir_fingerprint(paths.figures_dq_dir),
        dir_fingerprint(paths.figures_eda_dir),
    )


def _compute_h05_fingerprint(paths: DashboardPaths) -> tuple[Any, ...]:
    return (
        str(paths.clustering_dir),
        dir_fingerprint(
            paths.clustering_dir,
            ("cluster_assignments.csv", "cluster_profiles.csv", "metrics.json"),
        ),
        dir_fingerprint(paths.figures_clustering_dir),
    )


def _compute_h06_fingerprint(paths: DashboardPaths) -> tuple[Any, ...]:
    return (
        str(paths.prediction_dir),
        dir_fingerprint(paths.prediction_dir, H06_FULL_12_FILES),
        dir_fingerprint(paths.figures_prediction_dir),
        dir_fingerprint(paths.external_figures_prediction_dir),
    )


def render_top_header() -> tuple[str, bool]:
    """Thanh điều hướng nền xanh navy đậm gạch chân phát sáng bên trái và logo Việt Nam phát sáng bên phải."""
    default_mock = os.environ.get("TV5_ALLOW_SYNTHETIC_DEMO", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    with st.container(border=False, key="tv5_top_navbar"):
        col_nav, col_logo = st.columns([2.65, 1.35], vertical_alignment="center")
        with col_nav:
            selected_page = st.radio(
                "Mục lục phân tích",
                options=list(PAGE_OPTIONS),
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key="nav_page",
            )
        with col_logo:
            render_top_right_vietnam_logo()

    with st.container(border=False, key="tv5_utility_bar"):
        col_note, col_toggle = st.columns([2.25, 1.75], vertical_alignment="center")
        with col_note:
            st.markdown(
                f'<div style="font-size:1.05rem;color:#334155;">'
                f"<b>Chuyên đề đang xem:</b> {selected_page} &nbsp;·&nbsp; Phạm vi 63 tỉnh thành Việt Nam giai đoạn 2010 đến 2024"
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_toggle:
            mock_enabled = st.toggle(
                "Bật dữ liệu minh họa tương tác cho phần chưa nạp dữ liệu gốc",
                value=default_mock,
                key="mock_demo_mode",
            )
    return selected_page, mock_enabled


# ---------------------------------------------------------------------------
# Trang 1 — Tổng quan
# ---------------------------------------------------------------------------


def render_page_1_overview(
    locations_df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: list[dict[str, Any]],
    h04: H04Package,
) -> None:
    render_page_hero(
        "Tổng quan Dữ liệu Khí tượng Việt Nam giai đoạn 2010 đến 2024",
        get_page_theme(PAGE_OPTIONS[0])["atmosphere_note"],
        page_name=PAGE_OPTIONS[0],
    )

    with st.container(border=True):
        render_section_heading("Phạm vi không gian và thời gian của chuỗi quan trắc khí tượng")
        st.markdown(
            f"Hệ thống tổng hợp dữ liệu khí tượng tái phân tích liên tục từ ngày {DATE_START} đến hết ngày {DATE_END}, "
            f"trải dài suốt 15 năm tương đương {EXPECTED_DAYS_PER_CITY:,} ngày trên toàn bộ {EXPECTED_CITY_COUNT} tỉnh thành Việt Nam. "
            f"Dữ liệu theo múi giờ Việt Nam được quy chuẩn về {EXPECTED_GRID_COUNT} ô lưới không gian có độ phân giải 0,25 độ, "
            "thể hiện đầy đủ đất liền cùng Quần đảo Hoàng Sa thuộc Đà Nẵng và Quần đảo Trường Sa thuộc Khánh Hòa."
        )

    qr = h04.quality_report or {}
    hourly_audit = qr.get("hourly_audit", {}) if isinstance(qr, dict) else {}
    anomalies = hourly_audit.get("anomalies", {}) if isinstance(hourly_audit, dict) else {}
    cleaning_log = qr.get("cleaning_log", {}) if isinstance(qr, dict) else {}
    daily_val = qr.get("daily_contract_validation", {}) if isinstance(qr, dict) else {}

    hourly_rows = int(hourly_audit.get("total_rows", 8_284_248))
    daily_rows = int(daily_val.get("rows", EXPECTED_DAILY_ROWS))
    spillover_dropped = int(cleaning_log.get("rows_dropped_outside_range_spillover", 441))
    first_day_h = int(cleaning_log.get("first_day_hours_per_city_due_to_utc_offset", FIRST_BOUNDARY_HOURS))
    rh_clipped = int(cleaning_log.get("rh_clipped_above_100", anomalies.get("rh_gt_100_count", 1645)))

    with st.container(border=True):
        render_section_heading("Các chỉ số quy mô và chất lượng chuẩn hóa dữ liệu")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Bản ghi khí tượng theo giờ",
                f"{hourly_rows:,}",
                "Tổng hợp 15 năm quan trắc với 82 thông số khí quyển",
                accent=BI_BLUE,
            )
        with k2:
            render_kpi_card(
                "Bản ghi khí tượng cấp ngày",
                f"{daily_rows:,}",
                "63 tỉnh thành nhân với 5.479 ngày và 22 biến chuẩn",
                accent=BI_NAVY,
            )
        with k3:
            render_kpi_card(
                "Số giờ độ ẩm vượt trần đã hiệu chỉnh",
                f"{rh_clipped:,}",
                "Chuẩn hóa các giá trị vượt 100 phần trăm ở vùng núi cao",
                accent=BI_CORAL,
            )
        with k4:
            render_kpi_card(
                "Mức đạt ràng buộc vật lý",
                "100,0 %",
                f"Không trùng khóa ngày, ngày đầu có {first_day_h} giờ và lọc {spillover_dropped} giờ tràn năm",
                accent=BI_GREEN,
            )

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            render_animated_bi_arc_gauge(
                "Độ đầy đủ biến bắt buộc",
                100.0,
                decimals=1,
                bar_color=BI_GREEN,
                subtitle="81 trên 82 biến đầy đủ tuyệt đối",
            )
        with g2:
            render_animated_bi_arc_gauge(
                "Tỷ lệ ô lưới độc lập",
                (EXPECTED_GRID_COUNT / EXPECTED_CITY_COUNT) * 100.0,
                decimals=2,
                bar_color=BI_BLUE,
                subtitle="60 ô lưới đại diện 63 tỉnh thành",
            )
        with g3:
            render_animated_bi_arc_gauge(
                "Giờ mưa phùn dưới 0,1 mm",
                34.05,
                decimals=2,
                bar_color=BI_AMBER,
                subtitle="Đã loại nhiễu theo ngưỡng WMO",
            )
        with g4:
            render_animated_bi_arc_gauge(
                "Tỷ lệ ngày mưa toàn tập",
                56.62,
                decimals=2,
                bar_color=BI_CORAL,
                subtitle="Ngưỡng ngày mưa từ 1,0 mm trở lên",
            )

    with st.container(border=True):
        render_section_heading("Bản đồ phân vùng địa lý và bảng tra cứu 63 tỉnh thành Việt Nam")
        map_col, tbl_col = st.columns([1.18, 1.0], gap="medium")
        with map_col:
            color_mode = st.radio(
                "Chọn chỉ tiêu tô màu trên bản đồ nền",
                options=("Tám vùng khí hậu Việt Nam", "Độ cao địa hình theo mét"),
                horizontal=True,
                key="p1_map_color_mode",
            )
            if color_mode == "Tám vùng khí hậu Việt Nam":
                fig_map = build_vietnam_choropleth_map(
                    locations_df,
                    merged_geojson=merged_geojson,
                    island_overlays=island_overlays,
                    value_col="region",
                    title="Phân bố tám vùng khí hậu trên 63 tỉnh thành và hai quần đảo Việt Nam",
                    colorbar_title="Vùng khí hậu",
                    is_categorical=True,
                    color_discrete_map=REGION_COLOR_MAP,
                    category_orders={"region": list(REGION_ORDER)},
                    height=590,
                )
            else:
                fig_map = build_vietnam_choropleth_map(
                    locations_df,
                    merged_geojson=merged_geojson,
                    island_overlays=island_overlays,
                    value_col="elevation",
                    title="Độ cao địa hình điểm đại diện của 63 tỉnh thành theo mét",
                    colorbar_title="Độ cao mét",
                    is_categorical=False,
                    color_continuous_scale="Blues",
                    value_format=".0f",
                    unit_suffix="m",
                    height=590,
                )
            st.plotly_chart(fig_map, width="stretch")

        with tbl_col:
            search_q = st.text_input(
                "Tìm kiếm tỉnh thành hoặc đô thị trung tâm",
                value="",
                placeholder="Nhập tên địa phương như Đà Nẵng, Khánh Hòa, Huế, Hà Nội",
                key="p1_city_search",
            )
            reg_filter = st.multiselect(
                "Lọc theo vùng khí hậu",
                options=list(REGION_ORDER),
                default=[],
                placeholder="Hiển thị toàn bộ tám vùng khí hậu",
                key="p1_region_filter",
            )
            cat_df = locations_df.copy()
            if h04.location_coverage_df is not None:
                cov_cols = [
                    c
                    for c in ("city_id", "days", "temp_mean", "precip_annual_approx")
                    if c in h04.location_coverage_df.columns
                ]
                cat_df = cat_df.merge(h04.location_coverage_df[cov_cols], on="city_id", how="left")

            city_to_prov = dict(zip(locations_df["city_id"], locations_df["province_name"]))
            cat_df["Ghi chú ô lưới"] = cat_df["city_id"].map(
                lambda cid: build_shared_grid_note(cid, city_to_prov)
            )
            if reg_filter:
                cat_df = cat_df.loc[cat_df["region"].isin(reg_filter)]
            if search_q.strip():
                q = search_q.strip().lower()
                mask = (
                    cat_df["province_name"].str.lower().str.contains(q, na=False)
                    | cat_df["display_name"].str.lower().str.contains(q, na=False)
                )
                cat_df = cat_df.loc[mask]

            rename_cols: dict[str, str] = {
                "province_name": "Tỉnh thành",
                "display_name": "Đô thị trung tâm",
                "region": "Vùng khí hậu",
                "elevation": "Độ cao mét",
                "temp_mean": "Nhiệt độ TB °C",
                "precip_annual_approx": "Lượng mưa năm mm",
            }
            show_cols = [c for c in rename_cols if c in cat_df.columns] + ["Ghi chú ô lưới"]
            disp_cat = cat_df[show_cols].rename(columns=rename_cols).copy()
            render_bi_table(
                disp_cat,
                title=f"Danh mục khí tượng 63 tỉnh thành — đang hiển thị {len(disp_cat)} địa phương",
                max_height=465,
            )

    with st.container(border=True):
        render_section_heading("Ba cặp tỉnh lân cận dùng chung tâm ô lưới khí tượng 0,25 độ")
        st.markdown(
            "Do bước lưới không gian 0,25 độ tương ứng khoảng 27 km nên ba cặp tỉnh liền kề dưới đây có trung tâm hành chính rơi vào cùng một nút lưới, "
            "dẫn tới chuỗi số liệu khí tượng theo giờ và theo ngày của hai tỉnh trong mỗi cặp hoàn toàn đồng nhất."
        )
        render_bi_table(build_shared_grid_pairs_table(locations_df), max_height=260)

    with st.container(border=True):
        render_section_heading("Phân tích động chất lượng dữ liệu mưa và phân bố độ cao 63 tỉnh thành")
        dq_c1, dq_c2 = st.columns([1.0, 1.25], gap="medium")
        with dq_c1:
            st.plotly_chart(build_dq_rain_stratification_chart(), width="stretch")
        with dq_c2:
            st.plotly_chart(build_regional_elevation_interactive_chart(locations_df), width="stretch")
        if h04.dq_figures:
            with st.expander("Xem kho biểu đồ kiểm định tĩnh lưu trữ gốc", expanded=False):
                render_figure_gallery(h04.dq_figures, captions_map=DQ_FIGURE_CAPTIONS, cols=2)


# ---------------------------------------------------------------------------
# Trang 2 — Khám phá khí hậu
# ---------------------------------------------------------------------------


def render_page_2_eda(
    locations_df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: list[dict[str, Any]],
    h04: H04Package,
) -> None:
    render_page_hero(
        "Khám phá Đặc trưng Khí hậu và Phân hóa Mùa vụ Việt Nam",
        get_page_theme(PAGE_OPTIONS[1])["atmosphere_note"],
        page_name=PAGE_OPTIONS[1],
    )

    with st.container(border=True):
        render_section_heading("Bộ lọc không gian và mùa khí tượng")
        f_col1, f_col2, f_col3 = st.columns([1.3, 1.3, 1.0])
        with f_col1:
            selected_regions = st.multiselect(
                "Chọn vùng khí hậu cần phân tích",
                options=list(REGION_ORDER),
                default=list(REGION_ORDER),
                key="p2_regions",
            )
        active_regions = selected_regions if selected_regions else list(REGION_ORDER)
        filtered_locs = locations_df.loc[locations_df["region"].isin(active_regions)].reset_index(drop=True)
        city_label_map = {
            row.city_id: str(row.province_name)
            for row in locations_df.itertuples(index=False)
        }
        with f_col2:
            avail_cities = filtered_locs["city_id"].tolist()
            default_cities = [
                c for c in ("ha_noi", "thua_thien_hue", "da_nang", "lam_dong", "tp_hcm") if c in avail_cities
            ] or avail_cities[:3]
            selected_cities = st.multiselect(
                "Chọn các tỉnh thành đối chiếu trực tiếp",
                options=avail_cities,
                default=default_cities,
                format_func=lambda cid: city_label_map.get(cid, cid),
                key="p2_cities",
            )
        with f_col3:
            season_options = ["ALL", "DJF", "MAM", "JJA", "SON"]
            selected_season = st.selectbox(
                "Chọn mùa khí tượng cho chuỗi ngày",
                options=season_options,
                index=0,
                format_func=lambda s: SEASON_DISPLAY_NAMES_CLEAN.get(s, s),
                key="p2_season",
            )

    tab_c, tab_a, tab_b = st.tabs(
        [
            "Biểu đồ động 12 tháng, hoa gió và hoàn lưu",
            "Hồ sơ khí hậu 63 tỉnh thành",
            "Diễn biến chuỗi thời gian ngày",
        ]
    )

    with tab_a:
        if h04.climate_profiles_df is None:
            render_unavailable_notice(
                "Chưa nạp bảng hồ sơ khí hậu 63 tỉnh",
                "Hệ thống chưa tìm thấy bảng thống kê khí hậu trung bình nhiều năm trên máy hiện tại.",
            )
        else:
            prof_df = locations_df.merge(h04.climate_profiles_df, on="city_id", how="inner")
            profile_vars = [c for c in CLIMATE_PROFILE_LABELS if c in prof_df.columns]

            with st.container(border=True):
                sel_prof_var = st.selectbox(
                    "Chọn chỉ tiêu khí hậu trung bình nhiều năm giai đoạn 2010 đến 2024",
                    options=profile_vars,
                    index=profile_vars.index("precip_annual_mean_mm") if "precip_annual_mean_mm" in profile_vars else 0,
                    format_func=lambda v: get_variable_label_and_unit(v)[2],
                    key="p2_profile_var",
                )
                var_label, var_unit, _ = get_variable_label_and_unit(sel_prof_var)

                sub_df = prof_df.loc[prof_df["region"].isin(active_regions)].copy()
                vals = pd.to_numeric(sub_df[sel_prof_var], errors="coerce")
                max_idx = vals.idxmax()
                min_idx = vals.idxmin()

                k1, k2, k3, k4 = st.columns(4)
                with k1:
                    render_kpi_card(
                        f"Trung bình trên {len(sub_df)} tỉnh",
                        f"{vals.mean():.2f} {var_unit}",
                        var_label,
                        accent=BI_BLUE,
                    )
                with k2:
                    render_kpi_card(
                        "Giá trị trung vị toàn vùng",
                        f"{vals.median():.2f} {var_unit}",
                        var_label,
                        accent=BI_NAVY,
                    )
                with k3:
                    render_kpi_card(
                        "Mức cao nhất toàn vùng",
                        f"{vals.loc[max_idx]:.2f} {var_unit}",
                        f"Tại tỉnh {sub_df.loc[max_idx, 'province_name']}",
                        accent=BI_CORAL,
                    )
                with k4:
                    render_kpi_card(
                        "Mức thấp nhất toàn vùng",
                        f"{vals.loc[min_idx]:.2f} {var_unit}",
                        f"Tại tỉnh {sub_df.loc[min_idx, 'province_name']}",
                        accent=BI_GREEN,
                    )

            with st.container(border=True):
                col_map, col_reg = st.columns([1.15, 1.0], gap="medium")
                with col_map:
                    scale_name = (
                        "Blues"
                        if "precip" in sel_prof_var or "rain" in sel_prof_var or "humidity" in sel_prof_var
                        else ("RdYlBu_r" if "temp" in sel_prof_var else "YlGnBu")
                    )
                    fig_prof_map = build_vietnam_choropleth_map(
                        prof_df,
                        merged_geojson=merged_geojson,
                        island_overlays=island_overlays,
                        value_col=sel_prof_var,
                        title=f"Phân bố không gian của {var_label}",
                        colorbar_title=f"{var_label}, {var_unit}",
                        color_continuous_scale=scale_name,
                        value_format=".2f",
                        unit_suffix=var_unit,
                        height=580,
                    )
                    st.plotly_chart(fig_prof_map, width="stretch")

                with col_reg:
                    reg_order_active = [r for r in REGION_ORDER if r in set(sub_df["region"])]
                    fig_box = px.box(
                        sub_df,
                        x="region",
                        y=sel_prof_var,
                        color="region",
                        points="all",
                        hover_name="province_name",
                        category_orders={"region": reg_order_active},
                        color_discrete_map=REGION_COLOR_MAP,
                        labels={"region": "Vùng khí hậu", sel_prof_var: f"{var_label}, {var_unit}"},
                    )
                    apply_bi_plotly_layout(
                        fig_box,
                        title=f"So sánh theo vùng khí hậu đối với {var_label}",
                        height=580,
                        margin={"l": 18, "r": 18, "t": 56, "b": 98},
                    )
                    fig_box.update_layout(showlegend=False, xaxis_tickangle=-24)
                    st.plotly_chart(fig_box, width="stretch")

            with st.container(border=True):
                city_to_prov = dict(zip(locations_df["city_id"], locations_df["province_name"]))
                rank_df = sub_df.sort_values(sel_prof_var, ascending=False).reset_index(drop=True)
                rank_df["Hạng"] = np.arange(1, len(rank_df) + 1)
                rank_df["Ghi chú ô lưới"] = rank_df["city_id"].map(
                    lambda cid: build_shared_grid_note(cid, city_to_prov)
                )
                col_header = f"{var_label}, {var_unit}"
                table_out = rank_df[
                    ["Hạng", "province_name", "region", "elevation", sel_prof_var, "Ghi chú ô lưới"]
                ].rename(
                    columns={
                        "province_name": "Tỉnh thành",
                        "region": "Vùng khí hậu",
                        "elevation": "Độ cao mét",
                        sel_prof_var: col_header,
                    }
                )
                render_bi_table(
                    table_out,
                    title=f"Bảng xếp hạng tỉnh thành theo chỉ tiêu {var_label}",
                    max_height=380,
                )

    with tab_b:
        if h04.daily_df is None:
            with st.container(border=True):
                render_unavailable_notice(
                    "Chưa nạp chuỗi dữ liệu khí tượng chi tiết từng ngày",
                    "Chuỗi dữ liệu ngày đầy đủ 15 năm hiện chưa có trên máy này. "
                    "Hãy bật công tắc dữ liệu minh họa tương tác ở góc trên bên trái nếu bạn muốn xem thử biểu đồ chuỗi thời gian theo ngày và theo tháng.",
                )
        else:
            daily_df = h04.daily_df
            daily_vars = [c for c in UNIT_SPECS if c in daily_df.columns and c != "elevation"]
            with st.container(border=True):
                ctrl1, ctrl2 = st.columns([1.2, 1.4])
                with ctrl1:
                    sel_daily_var = st.selectbox(
                        "Chọn biến khí tượng cấp ngày cần quan sát",
                        options=daily_vars,
                        index=daily_vars.index("temperature_mean") if "temperature_mean" in daily_vars else 0,
                        format_func=lambda v: get_variable_label_and_unit(v)[2],
                        key="p2_daily_var",
                    )
                d_min_avail = daily_df["date"].min()
                d_max_avail = daily_df["date"].max()
                default_start = max(d_min_avail, d_max_avail - timedelta(days=365))
                with ctrl2:
                    date_range_val = st.date_input(
                        "Chọn khoảng ngày quan trắc theo giờ Việt Nam",
                        value=(default_start, d_max_avail),
                        min_value=d_min_avail,
                        max_value=d_max_avail,
                        key="p2_date_range",
                    )

                if isinstance(date_range_val, (tuple, list)) and len(date_range_val) == 2:
                    d_start, d_end = date_range_val[0], date_range_val[1]
                elif isinstance(date_range_val, (tuple, list)) and len(date_range_val) == 1:
                    d_start = d_end = date_range_val[0]
                else:
                    d_start = d_end = d_max_avail

                cities_for_ts = selected_cities if selected_cities else filtered_locs["city_id"].head(3).tolist()
                mask = (
                    daily_df["city_id"].isin(cities_for_ts)
                    & (daily_df["date"] >= d_start)
                    & (daily_df["date"] <= d_end)
                )
                ts_sub = daily_df.loc[mask].copy()
                if selected_season != "ALL":
                    season_months = [m for m, s in SEASON_MAP.items() if s == selected_season]
                    ts_sub = ts_sub.loc[ts_sub["month"].isin(season_months)]

                d_label, d_unit, _ = get_variable_label_and_unit(sel_daily_var)
                y_axis_title = f"{d_label}, {d_unit}"
                if len(ts_sub) == 0:
                    render_unavailable_notice(
                        "Không có bản ghi khớp bộ lọc",
                        "Hãy mở rộng khoảng ngày hoặc chọn thêm tỉnh thành và mùa khí tượng để hiển thị biểu đồ.",
                    )
                else:
                    ts_sub["Tỉnh thành"] = ts_sub["city_id"].map(lambda c: city_label_map.get(c, c))
                    agg_mode = st.radio(
                        "Mức tổng hợp thời gian",
                        options=("Hiển thị từng ngày", "Tổng hợp theo từng tháng"),
                        horizontal=True,
                        key="p2_ts_granularity",
                    )
                    if agg_mode == "Tổng hợp theo từng tháng":
                        ts_sub["year_month"] = pd.to_datetime(ts_sub["date"]).dt.to_period("M").astype(str)
                        agg_fn = "sum" if sel_daily_var in ("precipitation_sum", "precipitation_hours") else "mean"
                        monthly_ts = (
                            ts_sub.groupby(["year_month", "Tỉnh thành"], as_index=False)[sel_daily_var]
                            .agg(agg_fn)
                            .sort_values("year_month")
                        )
                        fig_ts = px.line(
                            monthly_ts,
                            x="year_month",
                            y=sel_daily_var,
                            color="Tỉnh thành",
                            markers=True,
                            color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                            labels={"year_month": "Tháng quan trắc", sel_daily_var: y_axis_title},
                        )
                        agg_desc = "Tổng cộng theo tháng" if agg_fn == "sum" else "Trung bình theo tháng"
                        apply_bi_plotly_layout(
                            fig_ts,
                            title=f"{agg_desc} của {d_label} từ {d_start} đến {d_end}",
                            height=410,
                            margin={"l": 18, "r": 18, "t": 56, "b": 54},
                        )
                    else:
                        ts_sorted = ts_sub.sort_values("date")
                        fig_ts = px.line(
                            ts_sorted,
                            x="date",
                            y=sel_daily_var,
                            color="Tỉnh thành",
                            color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                            labels={"date": "Ngày quan trắc", sel_daily_var: y_axis_title},
                        )
                        apply_bi_plotly_layout(
                            fig_ts,
                            title=f"Diễn biến từng ngày của {d_label} từ {d_start} đến {d_end}",
                            height=410,
                            margin={"l": 18, "r": 18, "t": 56, "b": 54},
                        )
                    fig_ts.update_layout(legend={"orientation": "h", "y": -0.22, "x": 0.0})
                    st.plotly_chart(fig_ts, width="stretch")

                    c_cyc, c_dist = st.columns(2, gap="medium")
                    with c_cyc:
                        cyc_df = (
                            ts_sub.groupby(["month", "Tỉnh thành"], as_index=False)[sel_daily_var]
                            .mean()
                            .sort_values("month")
                        )
                        fig_cyc = px.line(
                            cyc_df,
                            x="month",
                            y=sel_daily_var,
                            color="Tỉnh thành",
                            markers=True,
                            color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                            labels={"month": "Tháng trong năm", sel_daily_var: y_axis_title},
                        )
                        fig_cyc.update_xaxes(dtick=1)
                        apply_bi_plotly_layout(
                            fig_cyc,
                            title=f"Chu kỳ 12 tháng của {d_label}",
                            height=365,
                            margin={"l": 18, "r": 18, "t": 54, "b": 54},
                        )
                        fig_cyc.update_layout(legend={"orientation": "h", "y": -0.24, "x": 0.0})
                        st.plotly_chart(fig_cyc, width="stretch")

                    with c_dist:
                        fig_dist = px.box(
                            ts_sub,
                            x="Tỉnh thành",
                            y=sel_daily_var,
                            color="Tỉnh thành",
                            color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                            labels={sel_daily_var: y_axis_title},
                        )
                        apply_bi_plotly_layout(
                            fig_dist,
                            title=f"Phân phối giá trị ngày của {d_label}",
                            height=365,
                            margin={"l": 18, "r": 18, "t": 54, "b": 54},
                        )
                        fig_dist.update_layout(showlegend=False)
                        st.plotly_chart(fig_dist, width="stretch")

    with tab_c:
        with st.container(border=True):
            render_section_heading("Bản đồ khí tượng tương tác đa lớp toàn quốc")
            if h04.interactive_map_html is not None and h04.interactive_map_html.is_file():
                st.markdown(
                    "Bản đồ tương tác dưới đây hiển thị ranh giới 63 tỉnh thành, Quần đảo Hoàng Sa thuộc Đà Nẵng, "
                    "Quần đảo Trường Sa thuộc Khánh Hòa, đường đẳng áp mực biển và trường vector gió qua bốn mùa và 12 tháng."
                )
                html_fp = file_fingerprint(h04.interactive_map_html)
                html_str = cached_read_html_map(str(h04.interactive_map_html), html_fp)
                components.html(html_str, height=660, scrolling=True)
            else:
                render_unavailable_notice(
                    "Chưa có bản đồ tương tác",
                    "Tệp bản đồ tương tác hiện chưa được nạp trên máy này.",
                )

        with st.container(border=True):
            render_section_heading("Chu kỳ nhiệt ẩm 12 tháng chuyển động và xu thế ấm lên giai đoạn 2010 đến 2024")
            st.plotly_chart(build_animated_monthly_climate_cycle(), width="stretch")
            st.plotly_chart(build_interannual_warming_trend_chart(), width="stretch")

        with st.container(border=True):
            render_section_heading("Hoa gió cực tương tác và các yếu tố khí tượng dẫn dắt mưa ngày kế tiếp")
            w_col, d_col = st.columns([1.0, 1.15], gap="medium")
            with w_col:
                wr_city = st.radio(
                    "Chọn trạm đại diện hiển thị hoa gió",
                    options=("Hà Nội", "Đà Nẵng", "Pleiku", "TP. Hồ Chí Minh"),
                    horizontal=True,
                    key="p2_wind_rose_city",
                )
                st.plotly_chart(build_interactive_wind_rose_chart(wr_city), width="stretch")
            with d_col:
                st.plotly_chart(build_rain_drivers_correlation_chart(), width="stretch")
            if h04.eda_figures:
                with st.expander("Xem kho chín biểu đồ khám phá tĩnh lưu trữ gốc", expanded=False):
                    render_figure_gallery(h04.eda_figures, captions_map=EDA_FIGURE_CAPTIONS, cols=2)


# ---------------------------------------------------------------------------
# Trang 3 — Phân cụm khí hậu
# ---------------------------------------------------------------------------


def render_page_3_clustering(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: list[dict[str, Any]],
    h05: H05Package,
) -> None:
    render_page_hero(
        "Phân cụm Vùng Khí hậu Tự nhiên Việt Nam",
        get_page_theme(PAGE_OPTIONS[2])["atmosphere_note"],
        page_name=PAGE_OPTIONS[2],
    )

    if h05.check.status == "BLOCKED":
        with st.container(border=True):
            render_unavailable_notice(
                "Kết quả phân cụm chính thức đang được cập nhật",
                "Hệ thống chỉ đọc bảng gán cụm và hồ sơ vùng khí hậu đã hoàn thiện, không tự chạy lại thuật toán phân cụm trên giao diện. "
                "Bạn có thể bật công tắc dữ liệu minh họa tương tác ở góc trên bên trái để xem trước cấu trúc bản đồ và bảng phân cụm 63 tỉnh thành.",
            )
        with st.container(border=True):
            render_section_heading("Khám phá tương tác cấu trúc địa hình và phân vùng khí hậu 63 tỉnh thành")
            st.markdown(
                "Biểu đồ phân tán tương tác dưới đây thể hiện rõ sự phân hóa địa hình theo vĩ độ Bắc và độ cao trên tám vùng khí hậu Việt Nam, "
                "cho phép di chuột tra cứu trực tiếp từng tỉnh thành cùng bản đồ phân vùng tương tác bên cạnh."
            )
            geo_c1, geo_c2 = st.columns([1.1, 1.0], gap="medium")
            with geo_c1:
                st.plotly_chart(build_interactive_geo_climate_scatter(locations_df), width="stretch")
            with geo_c2:
                fig_prev_map = build_vietnam_choropleth_map(
                    locations_df,
                    merged_geojson=merged_geojson,
                    island_overlays=island_overlays,
                    value_col="region",
                    title="Bản đồ tám vùng khí hậu trên 63 tỉnh thành và hai quần đảo",
                    colorbar_title="Vùng khí hậu",
                    is_categorical=True,
                    color_discrete_map=REGION_COLOR_MAP,
                    category_orders={"region": list(REGION_ORDER)},
                    height=450,
                )
                st.plotly_chart(fig_prev_map, width="stretch")
        return

    assert h05.joined_cities_df is not None
    assert h05.profiles_df is not None
    assert h05.metrics is not None

    scores = h05.metrics.get("_normalized_scores", {})
    algo_name = strip_parenthetical_notes(
        str(h05.metrics.get("algorithm", h05.metrics.get("model_family", "Thuật toán phân cụm")))
    )
    n_clusters = int(h05.joined_cities_df["cluster_id"].nunique())

    with st.container(border=True):
        render_section_heading("Chỉ số đánh giá chất lượng phân cụm vùng khí hậu")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "Chỉ số gắn kết Silhouette",
                f"{float(scores.get('silhouette', np.nan)):.4f}",
                "Càng cao càng thể hiện độ tách biệt tốt giữa các cụm",
                accent=BI_BLUE,
            )
        with c2:
            render_kpi_card(
                "Chỉ số Davies Bouldin",
                f"{float(scores.get('davies_bouldin', np.nan)):.4f}",
                "Càng thấp càng thể hiện các cụm ít chồng lấn",
                accent=BI_CORAL,
            )
        with c3:
            render_kpi_card(
                "Chỉ số Calinski Harabasz",
                f"{float(scores.get('calinski_harabasz', np.nan)):.2f}",
                "Tỷ số phương sai giữa các cụm trên nội cụm",
                accent=BI_AMBER,
            )
        with c4:
            render_kpi_card(
                "Số cụm khí hậu tự nhiên",
                f"{n_clusters} cụm",
                f"Phương pháp {algo_name} trên 63 tỉnh thành",
                accent=BI_GREEN,
            )

    joined = h05.joined_cities_df.copy()
    prof = h05.profiles_df.copy()
    if "cluster_label" in prof.columns:
        prof["cluster_label"] = prof["cluster_label"].astype(str).map(strip_parenthetical_notes)
    label_lookup: dict[str, str] = {}
    if "cluster_label" in prof.columns:
        label_lookup = dict(zip(prof["cluster_id"].astype(str), prof["cluster_label"].astype(str)))
    joined["cluster_display"] = joined["cluster_id"].astype(str).map(
        lambda cid: label_lookup.get(cid, f"Cụm khí hậu số {cid}")
    )
    joined["dist_formatted"] = joined["distance_to_centroid"].map(format_centroid_distance)

    with st.container(border=True):
        render_section_heading("Bản đồ phân cụm khí hậu và hồ sơ đặc trưng từng cụm")
        col_map, col_prof = st.columns([1.12, 1.0], gap="medium")
        with col_map:
            fig_clu_map = build_vietnam_choropleth_map(
                joined,
                merged_geojson=merged_geojson,
                island_overlays=island_overlays,
                value_col="cluster_display",
                title="Bản đồ phân bố các cụm khí hậu tự nhiên trên 63 tỉnh thành Việt Nam",
                colorbar_title="Nhãn cụm khí hậu",
                is_categorical=True,
                extra_hover_cols=[
                    ("cluster_id", "Mã số cụm"),
                    ("dist_formatted", "Khoảng cách tới tâm cụm"),
                ],
                height=600,
            )
            st.plotly_chart(fig_clu_map, width="stretch")

        with col_prof:
            prof_clean = prof.rename(
                columns={
                    "cluster_id": "Mã cụm",
                    "cluster_label": "Tên cụm khí hậu",
                    "city_count": "Số tỉnh",
                    "temp_mean_annual": "Nhiệt độ TB °C",
                    "precip_annual_mean_mm": "Lượng mưa năm mm",
                    "humidity_mean_annual": "Độ ẩm %",
                    "temp_annual_range": "Biên độ nhiệt năm °C",
                    "description": "Đặc điểm chính",
                }
            )
            if "Đặc điểm chính" in prof_clean.columns:
                prof_clean = prof_clean.drop(columns=["Đặc điểm chính"])
            render_bi_table(prof_clean, title="Hồ sơ khí hậu trung bình của từng cụm", max_height=260)
            fig_prof_bar = build_cluster_profile_chart(prof)
            if fig_prof_bar is not None:
                st.plotly_chart(fig_prof_bar, width="stretch")

    with st.container(border=True):
        render_section_heading("Bảng đối chiếu phân cụm trên toàn bộ 63 tỉnh thành")
        f_clu = st.multiselect(
            "Lọc danh sách theo cụm khí hậu",
            options=sorted(joined["cluster_display"].unique().tolist()),
            default=[],
            placeholder="Hiển thị toàn bộ các cụm khí hậu",
            key="p3_cluster_filter",
        )
        city_to_prov = dict(zip(locations_df["city_id"], locations_df["province_name"]))
        tbl_clu = joined.copy()
        if f_clu:
            tbl_clu = tbl_clu.loc[tbl_clu["cluster_display"].isin(f_clu)]
        tbl_clu["Ghi chú ô lưới"] = tbl_clu["city_id"].map(
            lambda cid: build_shared_grid_note(cid, city_to_prov)
        )
        out_clu = tbl_clu[
            [
                "province_name",
                "region",
                "cluster_display",
                "dist_formatted",
                "Ghi chú ô lưới",
            ]
        ].rename(
            columns={
                "province_name": "Tỉnh thành",
                "region": "Vùng địa lý hành chính",
                "cluster_display": "Cụm khí hậu tự nhiên",
                "dist_formatted": "Khoảng cách tới tâm cụm",
            }
        )
        render_bi_table(out_clu, max_height=380)

    with st.container(border=True):
        render_section_heading("Biểu đồ radar đa chiều và phân hóa địa hình giữa các cụm khí hậu")
        rad_c1, rad_c2 = st.columns([1.05, 1.0], gap="medium")
        with rad_c1:
            st.plotly_chart(build_cluster_radar_chart(h05.profiles_df), width="stretch")
        with rad_c2:
            st.plotly_chart(build_interactive_geo_climate_scatter(locations_df), width="stretch")
        if h05.figures:
            with st.expander("Xem kho biểu đồ phân cụm tĩnh lưu trữ gốc", expanded=False):
                render_figure_gallery(h05.figures, cols=2)


# ---------------------------------------------------------------------------
# Trang 4 — Dự báo mưa
# ---------------------------------------------------------------------------


def _get_valid_obs_date_bounds(
    pred_daily_df: pd.DataFrame,
    city_id: str,
) -> tuple[date, date, list[date]]:
    d_col = "date_norm" if "date_norm" in pred_daily_df.columns else (
        "obs_date" if "obs_date" in pred_daily_df.columns else "date"
    )
    sub = pred_daily_df.loc[pred_daily_df["city_id"] == city_id].copy()
    if "hours_in_day" in sub.columns:
        sub = sub.loc[pd.to_numeric(sub["hours_in_day"], errors="coerce") >= 24]
    dates_sorted = sorted(set(pd.to_datetime(sub[d_col]).dt.date.tolist()))
    date_set = set(dates_sorted)
    valid: list[date] = []
    for d in dates_sorted:
        if all((d - timedelta(days=k)) in date_set for k in range(HISTORY_WINDOW_DAYS + 1)):
            valid.append(d)
    if not valid:
        fallback = dates_sorted[-1] if dates_sorted else OUT_OF_SAMPLE_OBS_DATE
        return fallback, fallback, []
    return valid[0], valid[-1], valid


def render_page_4_prediction(
    paths: DashboardPaths,
    locations_df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: list[dict[str, Any]],
    h06: H06Package,
    pred_daily_df: pd.DataFrame | None,
) -> None:
    render_page_hero(
        "Dự báo Khả năng Mưa Ngày Kế Tiếp tại Việt Nam",
        get_page_theme(PAGE_OPTIONS[3])["atmosphere_note"],
        page_name=PAGE_OPTIONS[3],
    )

    with st.container(border=True):
        render_section_heading("Quy ước khung thời gian quan trắc và dự báo")
        st.markdown(
            f"Mỗi ngày quan sát khép sổ lúc 23 giờ 00 phút theo giờ Việt Nam, tổng hợp trọn vẹn diễn biến khí tượng trong 24 giờ trước đó. "
            f"Mô hình sử dụng chuỗi 8 ngày lịch sử liên tiếp của từng tỉnh để tính toán 75 biến khí tượng đầu vào và dự báo xác suất xuất hiện mưa từ {RAIN_DAY_THRESHOLD_MM:.1f} mm trở lên trong ngày kế tiếp."
        )

    if h06.bundle is None:
        with st.container(border=True):
            render_unavailable_notice(
                "Chưa nạp tệp mô hình suy luận tương tác trên máy hiện tại",
                "Hãy bật công tắc dữ liệu minh họa tương tác ở góc trên bên trái để chạy thử giao diện dự báo từng tỉnh theo cửa sổ 8 ngày và bản đồ xác suất mưa toàn quốc.",
            )
        with st.container(border=True):
            render_section_heading("Kết quả dự báo minh họa từ dữ liệu ngày 31 tháng 12 năm 2024 cho ngày 01 tháng 01 năm 2025")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Tỉnh thành dự báo có mưa", "16 / 63", "Ngưỡng quyết định 46 phần trăm", accent=BI_BLUE)
            with k2:
                render_kpi_card("Tập trung tại miền Trung", "12 / 16", "Gồm toàn bộ 8 tỉnh Nam Trung Bộ và 4 tỉnh Bắc Trung Bộ", accent=BI_CORAL)
            with k3:
                render_kpi_card("Xác suất mưa cao nhất", "97,40 %", "Ghi nhận tại tỉnh Phú Yên", accent=BI_NAVY)
            with k4:
                render_kpi_card("Xác suất mưa thấp nhất", "4,92 %", "Ghi nhận tại thành phố Hải Phòng", accent=BI_GREEN)
            st.markdown(
                "Do ngày 01 tháng 01 năm 2025 nằm ngoài phạm vi chuỗi dữ liệu 2010 đến 2024 nên chưa có lượng mưa thực đo để kiểm chứng đúng sai. "
                "Các địa phương có xác suất mưa cao nhất gồm Phú Yên đạt 97,40 phần trăm, Bình Định đạt 95,99 phần trăm và Thừa Thiên Huế đạt 92,41 phần trăm."
            )
        return

    bundle = h06.bundle
    city_label_map = {
        row.city_id: f"{row.province_name} — Trung tâm {row.display_name}"
        for row in locations_df.itertuples(index=False)
    }
    city_to_prov = dict(zip(locations_df["city_id"], locations_df["province_name"]))

    sub_tab1, sub_tab2 = st.tabs(
        [
            "Dự báo chi tiết một tỉnh từ chuỗi 8 ngày lịch sử",
            "Bản đồ dự báo đồng loạt 63 tỉnh thành",
        ]
    )

    with sub_tab1:
        if pred_daily_df is None:
            with st.container(border=True):
                render_unavailable_notice(
                    "Chưa nạp chuỗi dữ liệu lịch sử 35 biến cho từng tỉnh",
                    "Hệ thống chưa có chuỗi dữ liệu ngày lịch sử để cắt cửa sổ 8 ngày theo ngày tùy chọn. Bạn vẫn có thể xem bản đồ dự báo toàn quốc 63 tỉnh ở thẻ bên cạnh.",
                )
        else:
            with st.container(border=True):
                col_sel1, col_sel2 = st.columns([1.35, 1.0])
                all_city_ids = locations_df["city_id"].tolist()
                default_idx = all_city_ids.index("thua_thien_hue") if "thua_thien_hue" in all_city_ids else 0
                with col_sel1:
                    sel_city = st.selectbox(
                        "Chọn tỉnh thành cần dự báo mưa ngày kế tiếp",
                        options=all_city_ids,
                        index=default_idx,
                        format_func=lambda cid: city_label_map.get(cid, cid),
                        key="p4_single_city",
                    )
                min_obs, max_obs, valid_obs_list = _get_valid_obs_date_bounds(pred_daily_df, sel_city)
                with col_sel2:
                    sel_obs_date = st.date_input(
                        "Chọn ngày quan sát khép sổ lúc 23 giờ 00 phút",
                        value=max_obs,
                        min_value=min_obs,
                        max_value=max_obs,
                        key="p4_obs_date",
                    )

            if not isinstance(sel_obs_date, date):
                sel_obs_date = max_obs

            if valid_obs_list and sel_obs_date not in set(valid_obs_list):
                render_unavailable_notice(
                    "Ngày quan sát chưa đủ 8 ngày lịch sử liên tiếp",
                    "Vui lòng chọn ngày khác có đủ 8 ngày liên tiếp trọn vẹn 24 giờ cho tỉnh đã chọn.",
                )
            else:
                try:
                    inf_res = run_single_city_offline_inference(
                        bundle=bundle,
                        df_prediction_daily=pred_daily_df,
                        city_id=sel_city,
                        obs_date=sel_obs_date,
                    )
                    is_rain = inf_res.pred_rain == 1
                    verdict_str = "Dự báo có mưa từ 1,0 mm trở lên" if is_rain else "Dự báo không mưa dưới 1,0 mm"

                    with st.container(border=True):
                        render_section_heading(f"Kết quả dự báo mưa cho tỉnh {city_to_prov.get(sel_city, sel_city)}")
                        k1, k2, k3, k4 = st.columns(4)
                        with k1:
                            render_kpi_card(
                                "Xác suất mưa ngày kế tiếp",
                                f"{inf_res.prob_rain * 100.0:.2f} %",
                                f"Ngưỡng quyết định {inf_res.threshold * 100.0:.0f} phần trăm",
                                accent=BI_CORAL if is_rain else BI_GREEN,
                            )
                        with k2:
                            render_kpi_card(
                                "Kết luận phân lớp",
                                "Có mưa" if is_rain else "Không mưa",
                                verdict_str,
                                accent=BI_BLUE if is_rain else BI_GREEN,
                            )
                        with k3:
                            render_kpi_card(
                                "Ngày quan sát khép sổ",
                                inf_res.obs_date.isoformat(),
                                "Tính đến 23 giờ 00 phút giờ Việt Nam",
                                accent=BI_NAVY,
                            )
                        with k4:
                            render_kpi_card(
                                "Ngày mục tiêu dự báo",
                                inf_res.target_date.isoformat(),
                                "Khung 24 giờ ngay sau giờ khép sổ",
                                accent=BI_BLUE,
                            )

                        if inf_res.is_out_of_sample:
                            st.markdown(
                                f"""
                                <div class="bi-notice-warn">
                                    <b>Lưu ý dự báo ngoài phạm vi quan trắc:</b> Ngày {inf_res.target_date.isoformat()} nằm ngoài giai đoạn 2010 đến 2024
                                    nên chưa có lượng mưa thực đo để kiểm chứng, kết quả chỉ mang tính minh họa suy luận.
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        if inf_res.is_within_uncertainty_band:
                            st.markdown(
                                f"""
                                <div class="bi-notice-warn">
                                    <b>Cảnh báo vùng cận ngưỡng bất định cao:</b> Xác suất dự báo {inf_res.prob_rain * 100.0:.2f} phần trăm rơi vào dải từ 36 đến 56 phần trăm
                                    quanh ngưỡng quyết định, là vùng tập trung gần một phần ba tổng sai số nên cần thận trọng khi diễn giải.
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                        if inf_res.shared_grid_info is not None:
                            partner_cid = inf_res.shared_grid_info["partner_city_id"]
                            partner_name = city_to_prov.get(partner_cid, partner_cid)
                            st.markdown(
                                f"""
                                <div class="bi-notice-info">
                                    <b>Lưu ý không gian ô lưới:</b> Tỉnh {city_to_prov.get(sel_city, sel_city)} dùng chung tâm ô lưới tọa độ {inf_res.shared_grid_info['grid_coord']}
                                    với tỉnh {partner_name}, do đó chuỗi khí tượng đầu vào và xác suất dự báo của hai tỉnh đồng nhất.
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        g_col, h_col = st.columns([1.0, 1.45], gap="medium")
                        with g_col:
                            render_animated_probability_gauge(
                                prob_rain=inf_res.prob_rain,
                                threshold=inf_res.threshold,
                                province_label=str(city_to_prov.get(sel_city, sel_city)),
                                target_date_str=inf_res.target_date.isoformat(),
                                height=372,
                            )
                        with h_col:
                            fig_hist = build_8day_history_figure(
                                inf_res.history_8d_df,
                                province_label=str(city_to_prov.get(sel_city, sel_city)),
                            )
                            st.plotly_chart(fig_hist, width="stretch")

                    with st.container(border=True):
                        hist_cols = {
                            "date": "Ngày quan sát",
                            "temperature_mean": "Nhiệt độ TB °C",
                            "relative_humidity_mean": "Độ ẩm %",
                            "precipitation_sum": "Tổng mưa mm",
                            "precipitation_hours": "Số giờ mưa",
                            "wind_speed_max": "Gió cực đại km/h",
                            "pressure_mean": "Áp suất hPa",
                            "cloud_cover_mean": "Độ che phủ mây %",
                        }
                        keep_h = [c for c in hist_cols if c in inf_res.history_8d_df.columns]
                        hist_tbl = inf_res.history_8d_df[keep_h].rename(columns=hist_cols)
                        render_bi_table(
                            hist_tbl,
                            title="Chuỗi 8 ngày khí tượng đầu vào được sử dụng cho lượt dự báo này",
                            max_height=320,
                        )
                except Exception as exc:
                    render_unavailable_notice(
                        "Không thể chạy dự báo cho lựa chọn hiện tại",
                        strip_parenthetical_notes(str(exc)),
                    )

    with sub_tab2:
        if h06.inference_last_day_df is None:
            with st.container(border=True):
                render_unavailable_notice(
                    "Chưa có bảng đặc trưng dự báo đồng loạt 63 tỉnh",
                    "Dữ liệu đầu vào cho lượt dự báo toàn quốc hiện chưa có trên máy này.",
                )
        else:
            h06_fp = _compute_h06_fingerprint(paths)
            batch_df = cached_batch_inference(
                str(bundle["model_version"]),
                str(bundle["dataset_version"]),
                h06_fp,
                h06.check.is_mock,
                bundle,
                h06.inference_last_day_df,
                locations_df,
            )

            obs_vals = sorted(batch_df["obs_date"].astype(str).unique().tolist()) if "obs_date" in batch_df.columns else [OUT_OF_SAMPLE_OBS_DATE.isoformat()]
            tgt_vals = sorted(batch_df["target_date"].astype(str).unique().tolist()) if "target_date" in batch_df.columns else [OUT_OF_SAMPLE_TARGET_DATE.isoformat()]
            thr_val = float(batch_df["threshold"].iloc[0])

            with st.container(border=True):
                if bool(batch_df["is_out_of_sample"].any()):
                    st.markdown(
                        f"""
                        <div class="bi-notice-warn">
                            <b>Lưu ý minh họa dự báo ngoài phạm vi mẫu:</b> Ngày mục tiêu {tgt_vals[0]} nằm ngoài chuỗi dữ liệu 2010 đến 2024 nên không có số liệu mưa thực đo để chấm độ chính xác.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                rain_cnt = int((batch_df["pred_rain"] == 1).sum())
                dry_cnt = int((batch_df["pred_rain"] == 0).sum())
                unc_cnt = int(batch_df["in_uncertainty_band"].sum())
                top_row = batch_df.iloc[0]

                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    render_kpi_card(
                        "Số tỉnh dự báo có mưa",
                        f"{rain_cnt} / {len(batch_df)}",
                        f"Xác suất từ {thr_val * 100.0:.0f} phần trăm trở lên",
                        accent=BI_BLUE,
                    )
                with b2:
                    render_kpi_card(
                        "Số tỉnh dự báo không mưa",
                        f"{dry_cnt} / {len(batch_df)}",
                        f"Xác suất thấp hơn {thr_val * 100.0:.0f} phần trăm",
                        accent=BI_GREEN,
                    )
                with b3:
                    render_kpi_card(
                        "Tỉnh thuộc vùng cận ngưỡng",
                        f"{unc_cnt} tỉnh",
                        "Xác suất trong khoảng 36 đến 56 phần trăm",
                        accent=BI_AMBER,
                    )
                with b4:
                    render_kpi_card(
                        "Xác suất mưa cao nhất",
                        f"{float(top_row['prob_rain']) * 100.0:.1f} %",
                        f"Tại tỉnh {top_row['province_name']}",
                        accent=BI_CORAL,
                    )

            with st.container(border=True):
                map_mode = st.radio(
                    "Chọn cách thể hiện bản đồ dự báo toàn quốc",
                    options=("Thang xác suất mưa liên tục", "Phân lớp quyết định có mưa hoặc không mưa"),
                    horizontal=True,
                    key="p4_batch_map_mode",
                )
                batch_plot = batch_df.copy()
                batch_plot["elevation"] = batch_plot["city_id"].map(
                    dict(zip(locations_df["city_id"], locations_df["elevation"]))
                )
                batch_plot["verdict_label"] = np.where(
                    batch_plot["pred_rain"] == 1,
                    "Có mưa từ 1,0 mm",
                    "Không mưa dưới 1,0 mm",
                )
                batch_plot["prob_pct_str"] = batch_plot["prob_rain"].map(lambda v: f"{float(v) * 100.0:.2f} %")

                if map_mode == "Thang xác suất mưa liên tục":
                    fig_bmap = build_vietnam_choropleth_map(
                        batch_plot,
                        merged_geojson=merged_geojson,
                        island_overlays=island_overlays,
                        value_col="prob_rain",
                        title=f"Bản đồ xác suất mưa dự báo cho ngày {tgt_vals[0]} từ dữ liệu ngày {obs_vals[0]}",
                        colorbar_title="Xác suất mưa",
                        color_continuous_scale="Blues",
                        range_color=(0.0, 1.0),
                        value_format=".1%",
                        extra_hover_cols=[("verdict_label", "Kết luận phân lớp")],
                        height=600,
                    )
                else:
                    fig_bmap = build_vietnam_choropleth_map(
                        batch_plot,
                        merged_geojson=merged_geojson,
                        island_overlays=island_overlays,
                        value_col="verdict_label",
                        title=f"Bản đồ phân lớp dự báo mưa ngày {tgt_vals[0]} tại ngưỡng {thr_val:.2f}",
                        colorbar_title="Kết luận dự báo",
                        is_categorical=True,
                        color_discrete_map={
                            "Có mưa từ 1,0 mm": BI_BLUE,
                            "Không mưa dưới 1,0 mm": "#CBD5E1",
                        },
                        extra_hover_cols=[("prob_pct_str", "Xác suất mưa")],
                        height=600,
                    )
                st.plotly_chart(fig_bmap, width="stretch")

            with st.container(border=True):
                fc1, fc2 = st.columns(2)
                with fc1:
                    reg_f = st.multiselect(
                        "Lọc kết quả theo vùng khí hậu",
                        options=list(REGION_ORDER),
                        default=[],
                        placeholder="Hiển thị toàn bộ tám vùng khí hậu",
                        key="p4_batch_reg_filter",
                    )
                with fc2:
                    only_unc = st.checkbox(
                        "Chỉ hiện các tỉnh thuộc dải bất định từ 36 đến 56 phần trăm",
                        value=False,
                        key="p4_batch_unc_only",
                    )
                tbl_b = batch_plot.copy()
                if reg_f:
                    tbl_b = tbl_b.loc[tbl_b["region"].isin(reg_f)]
                if only_unc:
                    tbl_b = tbl_b.loc[tbl_b["in_uncertainty_band"]]
                tbl_b["Mức độ tin cậy"] = np.where(
                    tbl_b["in_uncertainty_band"],
                    "Cận ngưỡng bất định 36 đến 56 phần trăm",
                    "Ổn định ngoài vùng cận ngưỡng",
                )
                tbl_b["Ghi chú ô lưới"] = tbl_b["city_id"].map(
                    lambda cid: build_shared_grid_note(cid, city_to_prov)
                )
                disp_b = tbl_b[
                    [
                        "province_name",
                        "region",
                        "obs_date",
                        "target_date",
                        "prob_pct_str",
                        "verdict_label",
                        "Mức độ tin cậy",
                        "Ghi chú ô lưới",
                    ]
                ].rename(
                    columns={
                        "province_name": "Tỉnh thành",
                        "region": "Vùng khí hậu",
                        "obs_date": "Ngày quan sát",
                        "target_date": "Ngày dự báo",
                        "prob_pct_str": "Xác suất mưa",
                        "verdict_label": "Kết luận dự báo",
                    }
                )
                render_bi_table(disp_b, title="Bảng kết quả dự báo chi tiết trên 63 tỉnh thành", max_height=390)


# ---------------------------------------------------------------------------
# Trang 5 — Hiệu năng mô hình và giới hạn
# ---------------------------------------------------------------------------


def _render_limitations_section() -> None:
    with st.container(border=True):
        render_section_heading("Sáu giới hạn khoa học của dữ liệu tái phân tích và phạm vi ứng dụng")
        col_l1, col_l2 = st.columns(2, gap="medium")
        with col_l1:
            st.markdown(
                """
                **1. Độ phân giải không gian 0,25 độ và hiện tượng 60 ô lưới trên 63 tỉnh**

                Mỗi ô lưới khí tượng rộng xấp xỉ 27 km nên làm trơn địa hình núi cao dốc đứng và khiến ba cặp tỉnh liền kề dùng chung một tâm lưới. Kiểm định độc lập trên 60 ô lưới cho điểm PR AUC đạt 0,9210 và điểm F1 đạt 0,8499, cho thấy hiện tượng trùng lưới không làm sai lệch thứ hạng mô hình.

                **2. Thiên lệch mưa phùn nhẹ của mô hình tái phân tích toàn cầu**

                Dữ liệu tái phân tích phát sinh lượng mưa rất nhỏ dưới 0,1 mm mỗi giờ ở tới 34,05 phần trăm số giờ. Dù đã áp ngưỡng 0,1 mm mỗi giờ theo chuẩn khí tượng thế giới, dữ liệu vẫn có xu hướng ước tính số ngày mưa nhẹ ở vùng núi cao hơn trạm đo mặt đất và làm dịu đỉnh các trận giông cục bộ.

                **3. Khuyết dữ liệu tự nhiên ở biến ức chế đối lưu và hiệu chỉnh siêu bão hòa**

                Biến ức chế đối lưu khuyết tự nhiên ở 44,78 phần trăm số giờ khi khí quyển không có tầng ức chế nên đã tách khỏi 22 biến bắt buộc cấp ngày. Ngoài ra, 1.645 bản ghi giờ có độ ẩm vượt nhẹ trên 100 phần trăm tại vùng núi phía Bắc đã được chuẩn hóa về đúng trần 100 phần trăm.
                """
            )
        with col_l2:
            st.markdown(
                """
                **4. Biên múi giờ ngày đầu chuỗi và mốc khép sổ 23 giờ địa phương**

                Do nguồn dữ liệu cắt từ 00 giờ quốc tế ngày 01 tháng 01 năm 2010 nên theo giờ Việt Nam ngày đầu tiên chỉ có 17 giờ; tám ngày đầu năm 2010 được loại khỏi tập huấn luyện để mọi cửa sổ trễ 7 ngày đều đủ 24 giờ mỗi ngày. Mốc tích lũy khép sổ lúc 23 giờ địa phương bảo đảm không chồng lấn giữa ngày quan sát và ngày dự báo.

                **5. Độ chính xác giảm vào giai đoạn giao mùa và khu vực Bắc Trung Bộ**

                Trên năm kiểm tra 2024, sai số tăng cao vào tháng 4 khi tỷ lệ mưa giảm còn 16,77 phần trăm cùng hai tháng chuyển mùa tháng 5 và tháng 11. Xét theo vùng, Bắc Trung Bộ đạt điểm F1 thấp nhất ở mức 0,7797 do tương tác phức tạp giữa không khí lạnh, địa hình Trường Sơn và nhiễu động nhiệt đới.

                **6. Tập trung sai số ở vùng cận ngưỡng và phạm vi học thuật**

                Dải xác suất từ 36 đến 56 phần trăm chỉ chiếm 12,42 phần trăm số ngày nhưng chứa tới 32,48 phần trăm tổng sai số, vì vậy luôn cần đọc trực tiếp xác suất thay vì chỉ nhìn nhãn phân lớp. Hệ thống phục vụ nghiên cứu khoa học hồi cứu, không thay thế bản tin dự báo thời tiết nghiệp vụ và cảnh báo thiên tai chính thức của Trung tâm Dự báo Khí tượng Thủy văn Quốc gia.
                """
            )


def render_page_5_performance_and_limits(
    locations_df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: list[dict[str, Any]],
    h06: H06Package,
) -> None:
    render_page_hero(
        "Hiệu năng Đánh giá Mô hình Dự báo Mưa và Giới hạn Nghiên cứu",
        get_page_theme(PAGE_OPTIONS[4])["atmosphere_note"],
        page_name=PAGE_OPTIONS[4],
    )

    if h06.metrics is None:
        with st.container(border=True):
            render_section_heading("Tổng hợp chỉ số đánh giá độc lập trên tập kiểm tra năm 2024 gồm 22.995 mẫu")
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Điểm PR AUC", "92,01 %", "Cao hơn đường cơ sở lịch sử 7,34 điểm phần trăm", accent=BI_BLUE)
            with k2:
                render_kpi_card("Điểm ROC AUC", "91,35 %", "Đánh giá độc lập trên toàn bộ 63 tỉnh năm 2024", accent=BI_NAVY)
            with k3:
                render_kpi_card("Điểm cân bằng F1", "84,88 %", "Recall đạt 88,28 phần trăm và Precision đạt 81,73 phần trăm", accent=BI_GREEN)
            with k4:
                render_kpi_card("Sai số xác suất Brier", "0,1186", "Sai số hiệu chỉnh 10 nhóm đạt 0,0291", accent=BI_CORAL)

            g1, g2, g3, g4 = st.columns(4)
            with g1:
                render_animated_bi_arc_gauge("Điểm PR AUC", 92.01, bar_color=BI_BLUE, subtitle="Tập kiểm tra năm 2024")
            with g2:
                render_animated_bi_arc_gauge("Điểm ROC AUC", 91.35, bar_color=BI_AMBER, subtitle="Tập kiểm tra năm 2024")
            with g3:
                render_animated_bi_arc_gauge("Điểm cân bằng F1", 84.88, bar_color=BI_GREEN, subtitle="Ngưỡng quyết định 0,46")
            with g4:
                render_animated_bi_arc_gauge("Tỷ lệ sai số tổng", 17.06, bar_color=BI_CORAL, subtitle="3.922 sai số trên 22.995 ngày")

        with st.container(border=True):
            render_section_heading("Ma trận nhầm lẫn và đối sánh tương tác với ba phương pháp cơ sở năm 2024")
            col_cm, col_bl = st.columns([1.0, 1.3], gap="medium")
            with col_cm:
                st.plotly_chart(build_confusion_matrix_figure(TEST_2024_CONFUSION_MATRIX_REF, 0.46), width="stretch")
            with col_bl:
                bl_df_ref = pd.DataFrame(TEST_2024_BASELINES_TABLE)
                sel_bl_metric = st.radio(
                    "Chọn chỉ số đối chiếu trực quan",
                    options=("PR AUC", "ROC AUC", "Điểm F1", "Sai số Brier"),
                    horizontal=True,
                    key="p5_ref_bl_metric",
                )
                st.plotly_chart(
                    build_model_baseline_comparison_chart(bl_df_ref, sel_bl_metric),
                    width="stretch",
                )
            render_bi_table(
                bl_df_ref,
                title="Bảng số liệu đối chiếu mô hình chính với ba phương pháp cơ sở năm 2024",
                max_height=280,
                float_decimals=4,
            )

        r1, r2, r3 = st.tabs(
            [
                "Biểu đồ tương tác theo bốn mùa và tám vùng",
                "Quét ngưỡng quyết định và hiệu chỉnh xác suất",
                "Đóng góp đặc trưng và kiểm tra độ nhạy 60 ô lưới",
            ]
        )
        with r1:
            with st.container(border=True):
                sdf_ref = pd.DataFrame(TEST_2024_SEASON_TABLE)
                rdf_ref = pd.DataFrame(TEST_2024_REGION_TABLE)
                fig_s_ref, fig_r_ref = build_season_region_performance_charts(sdf_ref, rdf_ref)
                c_s, c_r = st.columns(2, gap="medium")
                with c_s:
                    st.plotly_chart(fig_s_ref, width="stretch")
                    render_bi_table(
                        sdf_ref,
                        title="Hiệu năng dự báo theo bốn mùa khí tượng năm 2024",
                        max_height=260,
                        float_decimals=4,
                    )
                with c_r:
                    st.plotly_chart(fig_r_ref, width="stretch")
                    render_bi_table(
                        rdf_ref,
                        title="Hiệu năng dự báo theo tám vùng khí hậu Việt Nam",
                        max_height=300,
                        float_decimals=4,
                    )
        with r2:
            with st.container(border=True):
                fig_thr, fig_cal = build_threshold_and_calibration_charts(0.46)
                tc1, tc2 = st.columns(2, gap="medium")
                with tc1:
                    st.plotly_chart(fig_thr, width="stretch")
                with tc2:
                    st.plotly_chart(fig_cal, width="stretch")
        with r3:
            with st.container(border=True):
                fig_imp, fig_sens = build_feature_importance_and_grid_sensitivity_charts()
                ic1, ic2 = st.columns(2, gap="medium")
                with ic1:
                    st.plotly_chart(fig_imp, width="stretch")
                with ic2:
                    st.plotly_chart(fig_sens, width="stretch")
                if h06.figures:
                    with st.expander("Xem kho sáu biểu đồ đánh giá tĩnh lưu trữ gốc", expanded=False):
                        render_figure_gallery(h06.figures, captions_map=PREDICTION_FIGURE_CAPTIONS, cols=2)

        _render_limitations_section()
        return

    m = h06.metrics
    thr = float(m.get("threshold", 0.46))
    pr_auc_v = float(m.get("pr_auc", 0.0))
    roc_auc_v = float(m.get("roc_auc", 0.0))
    f1_v = float(m.get("f1", 0.0))
    acc_v = float(m.get("accuracy", 0.0))
    prec_v = float(m.get("precision", 0.0))
    rec_v = float(m.get("recall", 0.0))
    brier_val = m.get("brier_score")

    with st.container(border=True):
        render_section_heading("Chỉ số hiệu năng tổng hợp của mô hình dự báo mưa")
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Điểm PR AUC", f"{pr_auc_v * 100.0:.2f} %", f"Giá trị {pr_auc_v:.4f}", accent=BI_BLUE)
        with k2:
            render_kpi_card("Điểm ROC AUC", f"{roc_auc_v * 100.0:.2f} %", f"Giá trị {roc_auc_v:.4f}", accent=BI_NAVY)
        with k3:
            render_kpi_card("Điểm cân bằng F1", f"{f1_v * 100.0:.2f} %", f"Tại ngưỡng quyết định {thr:.2f}", accent=BI_GREEN)
        with k4:
            render_kpi_card(
                "Sai số bình phương Brier",
                f"{float(brier_val):.4f}" if brier_val is not None else "Chưa có",
                f"Độ chính xác toàn cục đạt {acc_v * 100.0:.2f} phần trăm",
                accent=BI_CORAL,
            )

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            render_animated_bi_arc_gauge("Điểm PR AUC", pr_auc_v * 100.0, bar_color=BI_BLUE, subtitle="Khả năng xếp hạng lớp mưa")
        with g2:
            render_animated_bi_arc_gauge("Điểm ROC AUC", roc_auc_v * 100.0, bar_color=BI_AMBER, subtitle="Khả năng phân tách hai lớp")
        with g3:
            render_animated_bi_arc_gauge("Điểm cân bằng F1", f1_v * 100.0, bar_color=BI_GREEN, subtitle=f"Ngưỡng quyết định {thr:.2f}")
        with g4:
            render_animated_bi_arc_gauge("Độ phủ phát hiện ngày mưa", rec_v * 100.0, bar_color=BI_CORAL, subtitle=f"Precision đạt {prec_v * 100.0:.1f}%")

    with st.container(border=True):
        render_section_heading("Ma trận nhầm lẫn và đối sánh với các phương pháp cơ sở")
        col_cm, col_bl = st.columns([1.0, 1.25], gap="medium")
        with col_cm:
            cm_dict = m.get("confusion_matrix")
            if isinstance(cm_dict, dict):
                st.plotly_chart(build_confusion_matrix_figure(cm_dict, thr), width="stretch")
            else:
                render_unavailable_notice("Chưa có ma trận nhầm lẫn", "Tập kết quả hiện tại không đính kèm ma trận nhầm lẫn.")

        with col_bl:
            baselines_test = m.get("baselines_test")
            if isinstance(baselines_test, dict) and baselines_test:
                bl_rows: list[dict[str, Any]] = [
                    {
                        "Phương pháp dự báo": "Mô hình Rừng ngẫu nhiên chính thức",
                        "Ngưỡng": thr,
                        "PR AUC": m.get("pr_auc"),
                        "ROC AUC": m.get("roc_auc"),
                        "Điểm F1": m.get("f1"),
                        "Precision": m.get("precision"),
                        "Recall": m.get("recall"),
                        "Sai số Brier": m.get("brier_score"),
                    }
                ]
                for bl_name, bl_vals in baselines_test.items():
                    if isinstance(bl_vals, dict):
                        bl_rows.append(
                            {
                                "Phương pháp dự báo": strip_parenthetical_notes(str(bl_name)),
                                "Ngưỡng": bl_vals.get("threshold"),
                                "PR AUC": bl_vals.get("pr_auc"),
                                "ROC AUC": bl_vals.get("roc_auc"),
                                "Điểm F1": bl_vals.get("f1"),
                                "Precision": bl_vals.get("precision"),
                                "Recall": bl_vals.get("recall"),
                                "Sai số Brier": bl_vals.get("brier_score"),
                            }
                        )
                render_bi_table(pd.DataFrame(bl_rows), title="Bảng đối chiếu mô hình với các đường cơ sở", max_height=370, float_decimals=4)
            else:
                render_bi_table(pd.DataFrame(TEST_2024_BASELINES_TABLE), title="Đối chiếu chuẩn trên tập kiểm tra năm 2024", max_height=370, float_decimals=4)

    t_sr, t_city, t_val, t_figs = st.tabs(
        [
            "Phân rã theo bốn mùa và tám vùng",
            "Bản đồ hiệu năng 63 tỉnh và 60 ô lưới",
            "Quét ngưỡng quyết định trên tập kiểm định",
            "Bộ biểu đồ đánh giá mô hình",
        ]
    )

    with t_sr:
        with st.container(border=True):
            cs, cr = st.columns(2, gap="medium")
            with cs:
                if h06.metrics_by_season_df is not None:
                    sdf = h06.metrics_by_season_df.copy()
                    s_col = "season" if "season" in sdf.columns else sdf.columns[0]
                    metric_cols = [c for c in ("pr_auc", "roc_auc", "f1", "precision", "recall") if c in sdf.columns]
                    fig_s = px.bar(
                        sdf.melt(id_vars=[s_col], value_vars=metric_cols, var_name="Chỉ số", value_name="Giá trị"),
                        x=s_col,
                        y="Giá trị",
                        color="Chỉ số",
                        barmode="group",
                        color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                    )
                    fig_s.update_yaxes(range=[0.0, 1.05])
                    apply_bi_plotly_layout(
                        fig_s,
                        title="Hiệu năng dự báo qua bốn mùa khí tượng",
                        height=380,
                        margin={"l": 18, "r": 18, "t": 54, "b": 54},
                    )
                    fig_s.update_layout(legend={"orientation": "h", "y": -0.22, "x": 0.0})
                    st.plotly_chart(fig_s, width="stretch")
                    render_bi_table(sdf, max_height=260, float_decimals=4)
            with cr:
                if h06.metrics_by_region_df is not None:
                    rdf = h06.metrics_by_region_df.copy()
                    r_col = "region" if "region" in rdf.columns else rdf.columns[0]
                    m_col = "f1" if "f1" in rdf.columns else ("pr_auc" if "pr_auc" in rdf.columns else rdf.columns[-1])
                    fig_r = px.bar(
                        rdf.sort_values(m_col, ascending=True),
                        x=m_col,
                        y=r_col,
                        orientation="h",
                        color=r_col,
                        color_discrete_map=REGION_COLOR_MAP,
                    )
                    fig_r.update_xaxes(range=[0.0, 1.05])
                    apply_bi_plotly_layout(
                        fig_r,
                        title=f"So sánh {get_variable_label_and_unit(m_col)[0]} giữa tám vùng khí hậu",
                        height=380,
                        margin={"l": 18, "r": 18, "t": 54, "b": 38},
                    )
                    fig_r.update_layout(showlegend=False)
                    st.plotly_chart(fig_r, width="stretch")
                    render_bi_table(rdf, max_height=300, float_decimals=4)

    with t_city:
        with st.container(border=True):
            if h06.metrics_by_city_df is not None:
                city_m = locations_df.merge(
                    h06.metrics_by_city_df.drop(columns=[c for c in ("region",) if c in h06.metrics_by_city_df.columns]),
                    on="city_id",
                    how="inner",
                )
                avail_m = [c for c in ("f1", "pr_auc", "roc_auc", "precision", "recall", "brier_score") if c in city_m.columns]
                sel_cm = st.selectbox(
                    "Chọn chỉ số đánh giá hiển thị trên bản đồ 63 tỉnh thành",
                    options=avail_m,
                    index=0,
                    format_func=lambda c: get_variable_label_and_unit(c)[0],
                    key="p5_city_metric_col",
                )
                cm_lbl = get_variable_label_and_unit(sel_cm)[0]
                fig_cm_map = build_vietnam_choropleth_map(
                    city_m,
                    merged_geojson=merged_geojson,
                    island_overlays=island_overlays,
                    value_col=sel_cm,
                    title=f"Phân bố {cm_lbl} trên 63 tỉnh thành Việt Nam",
                    colorbar_title=cm_lbl,
                    color_continuous_scale="Reds" if sel_cm == "brier_score" else "Blues",
                    value_format=".4f",
                    height=580,
                )
                st.plotly_chart(fig_cm_map, width="stretch")

                city_to_prov = dict(zip(locations_df["city_id"], locations_df["province_name"]))
                asc = sel_cm == "brier_score"
                ranked_c = city_m.sort_values(sel_cm, ascending=asc).reset_index(drop=True)
                ranked_c["Hạng"] = np.arange(1, len(ranked_c) + 1)
                ranked_c["Ghi chú ô lưới"] = ranked_c["city_id"].map(
                    lambda cid: build_shared_grid_note(cid, city_to_prov)
                )
                keep_c = ["Hạng", "province_name", "region"] + avail_m + ["Ghi chú ô lưới"]
                render_bi_table(
                    ranked_c[keep_c].rename(columns={"province_name": "Tỉnh thành", "region": "Vùng khí hậu"}),
                    title="Bảng xếp hạng hiệu năng chi tiết trên 63 tỉnh thành",
                    max_height=360,
                    float_decimals=4,
                )

            if h06.metrics_60_grids_df is not None:
                render_bi_table(
                    h06.metrics_60_grids_df,
                    title="Đối chiếu độ nhạy giữa 63 tỉnh thành và 60 ô lưới độc lập",
                    max_height=220,
                    float_decimals=4,
                )

    with t_val:
        with st.container(border=True):
            if h06.threshold_sweep_df is not None:
                sw = h06.threshold_sweep_df.copy()
                t_col = "threshold" if "threshold" in sw.columns else sw.columns[0]
                y_cols = [c for c in ("f1", "precision", "recall", "accuracy") if c in sw.columns]
                if y_cols:
                    fig_sw = px.line(
                        sw.melt(id_vars=[t_col], value_vars=y_cols, var_name="Chỉ số", value_name="Giá trị"),
                        x=t_col,
                        y="Giá trị",
                        color="Chỉ số",
                        color_discrete_sequence=list(BI_COLOR_SEQUENCE),
                    )
                    fig_sw.add_vline(
                        x=thr,
                        line_dash="dash",
                        line_color=BI_CORAL,
                        annotation_text=f"Ngưỡng chọn {thr:.2f}",
                        annotation_font={"family": FONT_STACK, "size": 15, "color": BI_CORAL},
                    )
                    apply_bi_plotly_layout(
                        fig_sw,
                        title="Biến thiên hiệu năng theo ngưỡng quyết định trên giai đoạn kiểm định",
                        height=380,
                        margin={"l": 18, "r": 18, "t": 56, "b": 54},
                    )
                    fig_sw.update_layout(legend={"orientation": "h", "y": -0.22, "x": 0.0})
                    st.plotly_chart(fig_sw, width="stretch")
                render_bi_table(sw, title="Bảng kết quả quét ngưỡng quyết định", max_height=260, float_decimals=4)
            else:
                render_unavailable_notice(
                    "Chưa có bảng quét ngưỡng chi tiết",
                    "Dữ liệu chi tiết 91 ngưỡng trên tập kiểm định hiện chưa có trong gói đang mở.",
                )

            if h06.validation_comparison_df is not None:
                render_bi_table(
                    h06.validation_comparison_df,
                    title="Bảng so sánh 88 cấu hình mô hình trên giai đoạn kiểm định",
                    max_height=300,
                    float_decimals=4,
                )

    with t_figs:
        with st.container(border=True):
            fig_thr_d, fig_cal_d = build_threshold_and_calibration_charts(thr)
            fig_imp_d, fig_sens_d = build_feature_importance_and_grid_sensitivity_charts()
            dc1, dc2 = st.columns(2, gap="medium")
            with dc1:
                st.plotly_chart(fig_cal_d, width="stretch")
            with dc2:
                st.plotly_chart(fig_imp_d, width="stretch")
            st.plotly_chart(fig_sens_d, width="stretch")
            if h06.figures:
                with st.expander("Xem kho biểu đồ đánh giá tĩnh lưu trữ gốc", expanded=False):
                    render_figure_gallery(h06.figures, captions_map=PREDICTION_FIGURE_CAPTIONS, cols=2)

    _render_limitations_section()


# ---------------------------------------------------------------------------
# Điểm vào chính của ứng dụng
# ---------------------------------------------------------------------------


def main() -> None:
    t_render_start = time.perf_counter()

    st.set_page_config(
        page_title="Khí hậu và Dự báo Việt Nam",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    paths = DashboardPaths.from_env_and_args(sys.argv[1:])
    selected_page, mock_enabled = render_top_header()
    inject_page_background(selected_page)

    loc_fp = file_fingerprint(paths.locations_path)
    gj_fp = file_fingerprint(paths.geojson_path)
    try:
        locations_df, merged_geojson, island_overlays = cached_locations_and_geojson(
            str(paths.locations_path),
            str(paths.geojson_path),
            loc_fp,
            gj_fp,
        )
    except Exception as exc:
        render_unavailable_notice(
            "Không thể nạp danh mục địa lý 63 tỉnh thành",
            strip_parenthetical_notes(str(exc)),
        )
        return

    h04_fp = _compute_h04_fingerprint(paths)
    h05_fp = _compute_h05_fingerprint(paths)
    h06_fp = _compute_h06_fingerprint(paths)

    real_h04 = cached_load_h04(paths, h04_fp, locations_df)
    real_h05 = cached_load_h05(paths, h05_fp, locations_df)
    real_h06 = cached_load_h06(paths, h06_fp, locations_df)

    canonical_cities_tuple = tuple(locations_df["city_id"].astype(str).tolist())
    pred_ds_fp = file_fingerprint(paths.prediction_dataset_path)
    real_pred_daily_df, _ = cached_load_prediction_daily_dataset(
        str(paths.prediction_dataset_path),
        pred_ds_fp,
        canonical_cities_tuple,
    )

    h04_active = real_h04
    h05_active = real_h05
    h06_active = real_h06
    pred_daily_active = real_pred_daily_df
    pred_daily_is_mock = False

    if mock_enabled:
        mock_h04, mock_daily_35, mock_h05, mock_h06 = cached_build_mock_suite(
            loc_fp,
            h04_fp,
            dir_fingerprint(paths.figures_prediction_dir),
            paths,
            locations_df,
            real_h04,
            real_h06,
        )
        if real_h04.check.status == "BLOCKED":
            h04_active = mock_h04
        if real_h05.check.status == "BLOCKED":
            h05_active = mock_h05
        if real_h06.check.status == "BLOCKED":
            h06_active = mock_h06
        if real_pred_daily_df is None:
            pred_daily_active = mock_daily_35
            pred_daily_is_mock = True

    any_mock_active = (
        mock_enabled
        and (
            h04_active.check.is_mock
            or h05_active.check.is_mock
            or h06_active.check.is_mock
            or pred_daily_is_mock
        )
    )
    if any_mock_active:
        render_demo_notice()

    if selected_page == PAGE_OPTIONS[0]:
        render_page_1_overview(
            locations_df=locations_df,
            merged_geojson=merged_geojson,
            island_overlays=island_overlays,
            h04=h04_active,
        )
    elif selected_page == PAGE_OPTIONS[1]:
        render_page_2_eda(
            locations_df=locations_df,
            merged_geojson=merged_geojson,
            island_overlays=island_overlays,
            h04=h04_active,
        )
    elif selected_page == PAGE_OPTIONS[2]:
        render_page_3_clustering(
            paths=paths,
            locations_df=locations_df,
            merged_geojson=merged_geojson,
            island_overlays=island_overlays,
            h05=h05_active,
        )
    elif selected_page == PAGE_OPTIONS[3]:
        render_page_4_prediction(
            paths=paths,
            locations_df=locations_df,
            merged_geojson=merged_geojson,
            island_overlays=island_overlays,
            h06=h06_active,
            pred_daily_df=pred_daily_active,
        )
    elif selected_page == PAGE_OPTIONS[4]:
        render_page_5_performance_and_limits(
            locations_df=locations_df,
            merged_geojson=merged_geojson,
            island_overlays=island_overlays,
            h06=h06_active,
        )

    elapsed_s = time.perf_counter() - t_render_start
    st.markdown(
        f'<div class="tv5-footer">'
        f"{ERA5_ATTRIBUTION}<br/>"
        f"Thời gian dựng trang: <b>{elapsed_s:.2f} giây</b>."
        f"</div>",
        unsafe_allow_html=True,
    )
    inject_chart_and_kpi_animators()


if __name__ == "__main__":
    main()
