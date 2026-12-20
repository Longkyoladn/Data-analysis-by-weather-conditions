"""Thành phần giao diện BI sáng chuẩn quản trị, phông Times New Roman cỡ lớn và bảng tự dựng.

Nguyên tắc trình bày:
- Nền tổng thể xám sáng dịu #F2F4F8, mọi khu vực nội dung đều nằm trong khung trắng #FFFFFF có viền rõ nét và chống tràn khung.
- Không hiển thị mã nguồn, tên tệp, phiên bản kỹ thuật hay trạng thái bàn giao nội bộ lên giao diện người dùng cuối.
- Bảng dữ liệu được thiết kế bằng HTML/CSS nền sáng đồng nhất phông Times New Roman, không dùng bảng khung đen mặc định.
- Mọi bản đồ Việt Nam thể hiện đầy đủ 63 tỉnh thành cùng Quần đảo Hoàng Sa thuộc Đà Nẵng và Quần đảo Trường Sa thuộc Khánh Hòa.
"""

from __future__ import annotations

import base64
import copy
import html
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.config import (
    CLIMATE_PROFILE_LABELS,
    DUPLICATE_GRID_COORDS,
    DUPLICATE_GRID_MAP,
    DUPLICATE_GRID_PAIRS,
    REGION_ORDER,
    UNCERTAINTY_BAND,
    UNIT_SPECS,
)

FONT_STACK: str = "'Times New Roman', Times, Georgia, serif"

BI_NAVY: str = "#1B365D"
BI_BLUE: str = "#2E5E8E"
BI_BLUE_LIGHT: str = "#EBF2F9"
BI_CORAL: str = "#E85353"
BI_CORAL_LIGHT: str = "#FDECEC"
BI_AMBER: str = "#E59A1A"
BI_AMBER_LIGHT: str = "#FEF6E6"
BI_GREEN: str = "#139A63"
BI_GREEN_LIGHT: str = "#E7F7F0"
BI_TRACK_GRAY: str = "#E4E8EF"
BI_GRID_GRAY: str = "#E8EDF3"
BI_BORDER: str = "#D5DDE7"
BI_CANVAS: str = "#F2F4F8"
BI_TEXT: str = "#1F2937"
BI_MUTED: str = "#526071"

BI_COLOR_SEQUENCE: tuple[str, ...] = (
    "#2E5E8E",
    "#E85353",
    "#E59A1A",
    "#139A63",
    "#1B365D",
    "#5C88B5",
    "#C96A2B",
    "#3B7A57",
)

ERA5_ATTRIBUTION: str = (
    "Nguồn dữ liệu khí tượng: Copernicus ERA5 qua Earth Data Hub DestinE; "
    "độ cao địa hình từ Open-Meteo Elevation API; phạm vi 63 tỉnh thành trên 60 ô lưới không gian 0,25 độ, "
    "bao gồm Quần đảo Hoàng Sa thuộc thành phố Đà Nẵng và Quần đảo Trường Sa thuộc tỉnh Khánh Hòa."
)

VN_LON_RANGE: list[float] = [101.8, 117.5]
VN_LAT_RANGE: list[float] = [7.5, 23.8]

SOVEREIGNTY_ARCHIPELAGOS: tuple[dict[str, Any], ...] = (
    {
        "id": "hoang_sa",
        "label": "Quần đảo Hoàng Sa\nTP. Đà Nẵng",
        "full_name": "Quần đảo Hoàng Sa thuộc thành phố Đà Nẵng, Việt Nam",
        "lat": 16.50,
        "lon": 112.00,
        "parent_geojson_name": "Da Nang city",
    },
    {
        "id": "truong_sa",
        "label": "Quần đảo Trường Sa\nKhánh Hòa",
        "full_name": "Quần đảo Trường Sa thuộc tỉnh Khánh Hòa, Việt Nam",
        "lat": 10.00,
        "lon": 114.00,
        "parent_geojson_name": "Khanh Hoa",
    },
)

SEASON_DISPLAY_NAMES_CLEAN: dict[str, str] = {
    "ALL": "Cả năm từ tháng 1 đến tháng 12",
    "DJF": "Mùa Đông từ tháng 12 đến tháng 2",
    "MAM": "Mùa Xuân giao mùa từ tháng 3 đến tháng 5",
    "JJA": "Mùa Hè gió mùa Tây Nam từ tháng 6 đến tháng 8",
    "SON": "Mùa Thu mưa bão Trung Bộ từ tháng 9 đến tháng 11",
}

CLEAN_VARIABLE_SPECS: dict[str, dict[str, str]] = {
    "temperature_mean": {"label": "Nhiệt độ trung bình ngày", "unit": "°C"},
    "temperature_min": {"label": "Nhiệt độ thấp nhất ngày", "unit": "°C"},
    "temperature_max": {"label": "Nhiệt độ cao nhất ngày", "unit": "°C"},
    "relative_humidity_mean": {"label": "Độ ẩm tương đối trung bình", "unit": "%"},
    "precipitation_sum": {"label": "Tổng lượng mưa ngày", "unit": "mm"},
    "precipitation_hours": {"label": "Số giờ mưa đo được từ 0,1 mm mỗi giờ", "unit": "giờ"},
    "wind_speed_max": {"label": "Tốc độ gió cực đại ngày", "unit": "km/h"},
    "wind_direction": {"label": "Hướng gió vector trung bình ngày", "unit": "độ"},
    "pressure_mean": {"label": "Áp suất bề mặt trung bình", "unit": "hPa"},
    "cloud_cover_mean": {"label": "Độ che phủ mây trung bình", "unit": "%"},
    "elevation": {"label": "Độ cao địa hình", "unit": "m"},
    "temp_mean_annual": {"label": "Nhiệt độ trung bình năm", "unit": "°C"},
    "temp_min_mean": {"label": "Nhiệt độ tối thấp trung bình", "unit": "°C"},
    "temp_max_mean": {"label": "Nhiệt độ tối cao trung bình", "unit": "°C"},
    "diurnal_temp_range_mean": {"label": "Biên độ nhiệt ngày trung bình", "unit": "°C"},
    "temp_annual_range": {"label": "Biên độ nhiệt năm", "unit": "°C"},
    "precip_annual_mean_mm": {"label": "Tổng lượng mưa trung bình năm", "unit": "mm/năm"},
    "rainy_days_per_year": {"label": "Số ngày mưa mỗi năm từ 1,0 mm trở lên", "unit": "ngày/năm"},
    "heavy_rain_days_per_year": {"label": "Số ngày mưa lớn mỗi năm từ 20 mm trở lên", "unit": "ngày/năm"},
    "precip_seasonality_index": {"label": "Chỉ số mùa vụ mưa Walsh Lawler", "unit": "chỉ số"},
    "dry_months_count": {"label": "Số tháng khô dưới 60 mm mỗi năm", "unit": "tháng"},
    "humidity_mean_annual": {"label": "Độ ẩm tương đối trung bình năm", "unit": "%"},
    "wind_speed_mean_annual": {"label": "Tốc độ gió trung bình năm", "unit": "km/h"},
    "wind_speed_max_p95": {"label": "Tốc độ gió cực đại phân vị 95 phần trăm", "unit": "km/h"},
    "pressure_mean_annual": {"label": "Áp suất bề mặt trung bình năm", "unit": "hPa"},
    "cloud_cover_mean_annual": {"label": "Độ che phủ mây trung bình năm", "unit": "%"},
    "solar_radiation_daily_mean_mj": {"label": "Bức xạ mặt trời trung bình ngày", "unit": "MJ/m²/ngày"},
    "tcwv_mean_annual": {"label": "Tổng cột hơi nước khí quyển trung bình năm", "unit": "kg/m²"},
    "temp_std_daily": {"label": "Độ lệch chuẩn nhiệt độ ngày", "unit": "°C"},
    "precip_std_daily": {"label": "Độ lệch chuẩn lượng mưa ngày", "unit": "mm"},
    "wind_speed_max_mean": {"label": "Tốc độ gió cực đại ngày trung bình", "unit": "km/h"},
    "precip_annual_std_mm": {"label": "Độ lệch chuẩn tổng mưa năm", "unit": "mm/năm"},
    "top3_wettest_months_ratio": {"label": "Tỷ trọng mưa ba tháng ẩm nhất", "unit": "tỷ lệ"},
    "prob_rain": {"label": "Xác suất mưa ngày kế tiếp", "unit": "tỷ lệ"},
    "f1": {"label": "Điểm cân bằng F1", "unit": "điểm"},
    "pr_auc": {"label": "Diện tích dưới đường cong Precision Recall", "unit": "điểm"},
    "roc_auc": {"label": "Diện tích dưới đường cong ROC", "unit": "điểm"},
    "precision": {"label": "Độ chính xác dự báo mưa Precision", "unit": "điểm"},
    "recall": {"label": "Độ phủ phát hiện ngày mưa Recall", "unit": "điểm"},
    "brier_score": {"label": "Sai số bình phương xác suất Brier", "unit": "sai số"},
    "accuracy": {"label": "Tỷ lệ dự báo đúng toàn cục", "unit": "điểm"},
}

DQ_FIGURE_CAPTIONS: dict[str, str] = {
    "dq01_completeness_and_missingness.png": (
        "Độ phủ dữ liệu suốt 15 năm trên 63 tỉnh thành và tỷ lệ đầy đủ trên 82 biến khí tượng theo giờ."
    ),
    "dq02_rh_anomaly_and_precip_thresholds.png": (
        "Phân bố độ ẩm vượt ngưỡng bão hòa tại vùng núi cao và phân tầng cường độ mưa theo giờ đo được."
    ),
    "dq03_spatial_grid_and_elevation.png": (
        "Phân bố độ cao địa hình và sơ đồ 60 ô lưới không gian đại diện cho 63 tỉnh thành Việt Nam."
    ),
    "dq04_outlier_inspection_by_region_season.png": (
        "Kiểm tra các giá trị cực trị khí tượng theo tám vùng và bốn mùa, giữ trọn hiện tượng bão lũ thực tế."
    ),
    "dq05_contract_invariants_dashboard.png": (
        "Kết quả kiểm tra toàn bộ các ràng buộc vật lý và tính toàn vẹn của chuỗi số liệu khí tượng cấp ngày."
    ),
}

EDA_FIGURE_CAPTIONS: dict[str, str] = {
    "eda01_synoptic_weather_maps_4seasons.png": (
        "Bản đồ hoàn lưu khí tượng bốn mùa kết hợp trường nhiệt độ, đẳng áp mực biển và hướng gió 10 mét."
    ),
    "eda02_precipitation_synoptic_map.png": (
        "Phân bố tổng lượng mưa năm, số ngày mưa và chỉ số mùa vụ mưa trên đất liền và hai quần đảo Hoàng Sa, Trường Sa."
    ),
    "eda03_seasonal_cycles_by_region.png": (
        "Chu kỳ biến thiên nhiệt độ và lượng mưa qua 12 tháng trên tám vùng khí hậu, nổi bật hiện tượng lệch pha mưa miền Trung."
    ),
    "eda04_distributions_by_region.png": (
        "Phân phối nhiệt độ, độ ẩm, gió cực đại và độ che phủ mây theo tám vùng khí hậu Việt Nam."
    ),
    "eda05_wind_rose_by_region.png": (
        "Biểu đồ hoa gió thể hiện hướng và tốc độ gió thịnh hành tại Hà Nội, Đà Nẵng, Pleiku và Thành phố Hồ Chí Minh."
    ),
    "eda06_multivariate_correlations_and_rain_drivers.png": (
        "Tương quan đa biến giữa các thông số khí tượng ngày hôm trước với khả năng xuất hiện mưa ngày kế tiếp."
    ),
    "eda07_climate_clustering_preview_pca.png": (
        "Phép chiếu hai thành phần chính đầu tiên giải thích 54,78 phần trăm phương sai trên 22 đặc trưng khí hậu."
    ),
    "eda08_interannual_trends_and_splits.png": (
        "Diễn biến nhiệt độ và lượng mưa liên năm giai đoạn 2010 đến 2024 cùng xu thế ấm lên 0,51 độ C mỗi thập kỷ."
    ),
    "eda09_rain_imbalance_and_persistence.png": (
        "Tỷ lệ ngày mưa giữa 63 tỉnh thành và mức độ duy trì chuỗi mưa liên tiếp theo xác suất chuyển trạng thái."
    ),
}

PREDICTION_FIGURE_CAPTIONS: dict[str, str] = {
    "val_pr_and_threshold_sweep.png": (
        "Đường cong Precision Recall và kết quả quét 91 ngưỡng quyết định trên giai đoạn kiểm định 2022 đến 2023."
    ),
    "test_confusion_and_baseline_comparison.png": (
        "Ma trận nhầm lẫn tại ngưỡng 0,46 và đối chiếu mô hình Rừng ngẫu nhiên với ba phương pháp cơ sở năm 2024."
    ),
    "test_pr_roc_curves.png": (
        "Đường cong Precision Recall đạt 0,9201 và đường cong ROC đạt 0,9135 trên tập đánh giá độc lập năm 2024."
    ),
    "test_calibration_and_prob_dist.png": (
        "Độ hiệu chỉnh xác suất 10 nhóm và phân bố xác suất mưa dự báo xung quanh vùng cận ngưỡng từ 36 đến 56 phần trăm."
    ),
    "test_season_region_60grid.png": (
        "Hiệu năng dự báo phân rã theo bốn mùa, tám vùng khí hậu và kiểm tra độ nhạy giữa 63 tỉnh với 60 ô lưới độc lập."
    ),
    "test_city_performance_and_importance.png": (
        "Thứ hạng điểm F1 của 63 tỉnh thành năm 2024 và nhóm biến khí tượng có mức đóng góp cao nhất cho mô hình."
    ),
}

REGION_COLOR_MAP: dict[str, str] = {
    "Tây Bắc Bộ": "#1B365D",
    "Đông Bắc Bộ": "#2E5E8E",
    "Đồng bằng sông Hồng": "#4B7FB0",
    "Bắc Trung Bộ": "#139A63",
    "Duyên hải Nam Trung Bộ": "#E59A1A",
    "Tây Nguyên": "#C96A2B",
    "Đông Nam Bộ": "#E85353",
    "Đồng bằng sông Cửu Long": "#8F2D56",
}

BACKGROUNDS_DIR: Path = Path(__file__).resolve().parent / "assets" / "backgrounds"

PAGE_THEME_PROFILES: dict[str, dict[str, str]] = {
    "Tổng quan": {
        "image": "page1_overview.jpg",
        "veil_top": "rgba(236, 244, 252, 0.24)",
        "veil_mid": "rgba(241, 246, 252, 0.36)",
        "veil_bot": "rgba(242, 245, 250, 0.54)",
        "fallback_gradient": "linear-gradient(160deg, #DDEBF8 0%, #EAF3F7 55%, #F4F7FA 100%)",
        "accent": "#1B4F8A",
        "atmosphere_note": "Toàn cảnh không gian biển đảo, đất liền và chuỗi dữ liệu khí tượng Việt Nam suốt 15 năm",
    },
    "Khám phá khí hậu": {
        "image": "page2_climate_eda.jpg",
        "veil_top": "rgba(250, 246, 238, 0.22)",
        "veil_mid": "rgba(247, 245, 240, 0.36)",
        "veil_bot": "rgba(243, 245, 249, 0.54)",
        "fallback_gradient": "linear-gradient(160deg, #E3EEF7 0%, #F7EFE2 58%, #EEF3F6 100%)",
        "accent": "#C97A16",
        "atmosphere_note": "Biến thiên hoàn lưu gió mùa, nền nhiệt, bức xạ và nhịp điệu bốn mùa trên 63 tỉnh thành",
    },
    "Phân cụm khí hậu": {
        "image": "page3_clustering.jpg",
        "veil_top": "rgba(238, 246, 242, 0.22)",
        "veil_mid": "rgba(242, 247, 245, 0.36)",
        "veil_bot": "rgba(243, 246, 248, 0.54)",
        "fallback_gradient": "linear-gradient(160deg, #DFECE8 0%, #EDF3EF 55%, #F2F5F8 100%)",
        "accent": "#138A5C",
        "atmosphere_note": "Bản đồ địa hình sinh thái và cấu trúc phân vùng khí hậu tự nhiên từ Bắc vào Nam",
    },
    "Dự báo mưa": {
        "image": "page4_rain_forecast.jpg",
        "veil_top": "rgba(230, 240, 250, 0.14)",
        "veil_mid": "rgba(235, 242, 249, 0.24)",
        "veil_bot": "rgba(240, 244, 250, 0.42)",
        "fallback_gradient": "linear-gradient(160deg, #D9E5F2 0%, #E7EEF5 55%, #F1F4F8 100%)",
        "accent": "#2E5E8E",
        "atmosphere_note": "Dự báo xác suất mưa ngày kế tiếp theo diễn biến ẩm khí quyển và chuỗi quan trắc tám ngày",
    },
    "Hiệu năng mô hình": {
        "image": "page5_model_performance.jpg",
        "veil_top": "rgba(234, 242, 252, 0.22)",
        "veil_mid": "rgba(240, 245, 251, 0.35)",
        "veil_bot": "rgba(242, 245, 250, 0.54)",
        "fallback_gradient": "linear-gradient(160deg, #D8E7F6 0%, #E9F0F8 55%, #F3F6FA 100%)",
        "accent": "#1B365D",
        "atmosphere_note": "Đánh giá độ chính xác, độ hiệu chỉnh xác suất và giới hạn tin cậy trên năm kiểm tra độc lập 2024",
    },
}


@st.cache_data(show_spinner=False)
def _load_background_data_uri(image_filename: str) -> str | None:
    """Đọc tệp ảnh nền cục bộ và mã hóa base64 lưu đệm để chạy hoàn toàn ngoại tuyến."""
    path = BACKGROUNDS_DIR / image_filename
    if not path.is_file():
        return None
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def get_page_theme(page_name: str) -> dict[str, str]:
    """Trả về thông tin chủ đề nền và câu dẫn đặc trưng cho trang đang xem."""
    return PAGE_THEME_PROFILES.get(page_name, PAGE_THEME_PROFILES["Tổng quan"])


def inject_page_background(page_name: str) -> None:
    """Áp dụng hình nền khí tượng riêng biệt theo từng trang để giao diện có chiều sâu và bản sắc."""
    theme = get_page_theme(page_name)
    data_uri = _load_background_data_uri(theme["image"])
    if data_uri:
        bg_layer = (
            f"linear-gradient(180deg, {theme['veil_top']} 0%, {theme['veil_mid']} 52%, {theme['veil_bot']} 100%), "
            f'url("{data_uri}")'
        )
    else:
        bg_layer = theme["fallback_gradient"]

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: {bg_layer} !important;
            background-size: cover !important;
            background-position: center top !important;
            background-attachment: fixed !important;
            background-repeat: no-repeat !important;
        }}
        .bi-page-hero {{
            border-left: 5px solid {theme['accent']} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero(title: str, subtitle: str) -> None:
    """Hiển thị dải tiêu đề kính mờ nhẹ đầu trang để phô diễn nền khí tượng riêng của từng chuyên đề."""
    st.markdown(
        f"""
        <div class="bi-page-hero">
            <h1 class="bi-page-hero-title">{html.escape(title)}</h1>
            <div class="bi-page-hero-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def strip_parenthetical_notes(text: str) -> str:
    """Loại bỏ chú thích trong ngoặc đơn hoặc ngoặc vuông để câu văn gọn và rõ."""
    cleaned = re.sub(r"\s*\([^)]*\)", "", str(text))
    cleaned = re.sub(r"\s*\[[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -—·")
    return cleaned


def apply_bi_plotly_layout(
    fig: go.Figure,
    title: str | None = None,
    height: int | None = None,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Áp dụng chuẩn biểu đồ nền trắng BI và phông Times New Roman cỡ lớn."""
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "autosize": True,
        "font": {
            "family": FONT_STACK,
            "size": 16,
            "color": BI_TEXT,
        },
        "hoverlabel": {
            "bgcolor": "#FFFFFF",
            "bordercolor": BI_NAVY,
            "font": {"family": FONT_STACK, "size": 15, "color": BI_TEXT},
        },
        "colorway": list(BI_COLOR_SEQUENCE),
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": f"<b>{title}</b>",
            "x": 0.01,
            "xanchor": "left",
            "font": {"family": FONT_STACK, "size": 20, "color": BI_NAVY},
        }
    if height is not None:
        layout_kwargs["height"] = height
    if margin is not None:
        layout_kwargs["margin"] = margin

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        showline=True,
        linecolor="#CBD5E1",
        tickfont={"family": FONT_STACK, "size": 15, "color": BI_TEXT},
        title_font={"family": FONT_STACK, "size": 17, "color": BI_NAVY},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=BI_GRID_GRAY,
        zeroline=True,
        zerolinecolor="#CBD5E1",
        showline=False,
        tickfont={"family": FONT_STACK, "size": 15, "color": BI_TEXT},
        title_font={"family": FONT_STACK, "size": 17, "color": BI_NAVY},
    )
    return fig


def inject_custom_css() -> None:
    """Thiết lập giao diện sáng toàn diện, khung phân tách rõ ràng, phông Times New Roman không đè biểu tượng hệ thống."""
    st.markdown(
        f"""
        <style>
        /* Ẩn thanh bên trái và thanh tiêu đề mặc định của Streamlit để không bao giờ che nội dung phía trên */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {{
            display: none !important;
        }}

        /* Nền sáng toàn trang và khung căn giữa có đường viền chống tràn */
        html, body, .stApp {{
            background-color: {BI_CANVAS} !important;
            color: {BI_TEXT} !important;
            overflow-x: hidden !important;
        }}
        .stApp::before {{
            content: "";
            display: block;
            height: 4px;
            width: 100%;
            background: linear-gradient(90deg, #030C30 0%, #1D4ED8 50%, #030C30 100%);
            position: fixed;
            top: 0;
            left: 0;
            z-index: 9999;
        }}
        .block-container {{
            max-width: 1520px !important;
            padding-top: 1.05rem !important;
            padding-left: 1.65rem !important;
            padding-right: 1.65rem !important;
            padding-bottom: 2.2rem !important;
            box-sizing: border-box !important;
            overflow-x: hidden !important;
        }}

        /* Phông Times New Roman cỡ lớn nhưng tuyệt đối giữ nguyên Material Icon font của Streamlit */
        body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li,
        h1, h2, h3, h4, h5, h6, label, input, select, textarea,
        button, table, th, td, .bi-kpi-card, .bi-section-head,
        .bi-page-hero, .vn-logo-box, .bi-table-wrap, .bi-notice-info,
        .bi-notice-warn, .tv5-footer {{
            font-family: {FONT_STACK} !important;
        }}
        [data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-icons {{
            font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
        }}

        /* Cỡ chữ phóng to cân đối, dễ đọc */
        .stMarkdown p, .stMarkdown li {{
            font-size: 1.18rem !important;
            line-height: 1.62 !important;
            color: {BI_TEXT} !important;
        }}
        h1 {{
            font-size: 2.05rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.1rem !important;
            margin-bottom: 0.35rem !important;
            line-height: 1.25 !important;
        }}
        h2 {{
            font-size: 1.62rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0.45rem !important;
        }}
        h3, h4, h5 {{
            font-size: 1.34rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.4rem !important;
        }}

        /* Dải tiêu đề kính mờ đầu trang để hình nền khí tượng riêng của từng trang hiện rõ sinh động */
        .bi-page-hero {{
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(8px) saturate(118%);
            -webkit-backdrop-filter: blur(8px) saturate(118%);
            border: 1px solid rgba(255, 255, 255, 0.88);
            border-left: 5px solid {BI_NAVY};
            border-radius: 8px;
            padding: 0.88rem 1.3rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.08);
        }}
        .bi-page-hero-title {{
            font-family: {FONT_STACK} !important;
            font-size: 2.02rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin: 0 0 0.25rem 0 !important;
            line-height: 1.24 !important;
        }}
        .bi-page-hero-sub {{
            font-family: {FONT_STACK} !important;
            font-size: 1.14rem !important;
            color: #334155 !important;
            line-height: 1.45 !important;
        }}

        /* Mọi khung nội dung st.container(border=True) thành thẻ kính mờ trắng sáng nổi bật trên ảnh nền từng trang */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(255, 255, 255, 0.91) !important;
            backdrop-filter: blur(10px) saturate(112%) !important;
            -webkit-backdrop-filter: blur(10px) saturate(112%) !important;
            border: 1px solid rgba(203, 213, 225, 0.88) !important;
            border-radius: 8px !important;
            padding: 1.05rem 1.25rem !important;
            box-shadow: 0 6px 22px rgba(15, 23, 42, 0.08) !important;
            margin-bottom: 0.9rem !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }}

        /* Thanh điều hướng chính trên cùng: nền xanh navy đậm sang trọng, nút tab gạch chân phát sáng theo mẫu */
        .st-key-tv5_top_navbar {{
            background: linear-gradient(90deg, #030B2E 0%, #061649 48%, #0A2266 100%) !important;
            border: 1px solid rgba(147, 197, 253, 0.24) !important;
            border-radius: 10px !important;
            padding: 0.22rem 1.35rem 0.0rem 1.35rem !important;
            box-shadow: 0 10px 28px rgba(3, 11, 46, 0.30) !important;
            margin-bottom: 0.65rem !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }}
        .st-key-tv5_top_navbar [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
            gap: 0.6rem !important;
        }}
        .st-key-tv5_top_navbar [data-testid="stElementContainer"],
        .st-key-tv5_top_navbar [data-testid="stRadio"] {{
            margin-bottom: 0 !important;
            padding-bottom: 0 !important;
        }}

        /* Dải công cụ nhẹ dưới thanh điều hướng để đặt công tắc dữ liệu minh họa tách biệt gọn gàng */
        .st-key-tv5_utility_bar {{
            background: rgba(255, 255, 255, 0.76) !important;
            backdrop-filter: blur(8px) !important;
            -webkit-backdrop-filter: blur(8px) !important;
            border: 1px solid rgba(203, 213, 225, 0.85) !important;
            border-radius: 8px !important;
            padding: 0.42rem 1.15rem !important;
            margin-bottom: 0.85rem !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
        }}

        /* Ép toàn bộ ô chọn, nhập liệu, tab và expander về giao diện sáng */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {{
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
        }}
        .stSelectbox div[data-baseweb="select"] > div,
        .stMultiSelect div[data-baseweb="select"] > div,
        .stTextInput input,
        .stDateInput input {{
            font-family: {FONT_STACK} !important;
            font-size: 1.08rem !important;
            background-color: #FFFFFF !important;
            border: 1px solid #C5D0DC !important;
            color: {BI_TEXT} !important;
            border-radius: 4px !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-testid="stPopoverBody"] {{
            background-color: #FFFFFF !important;
            color: {BI_TEXT} !important;
            border: 1px solid {BI_BORDER} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: rgba(255, 255, 255, 0.94) !important;
            border: 1px solid {BI_BORDER} !important;
            border-radius: 6px !important;
            overflow: hidden !important;
        }}
        [data-testid="stExpander"] summary p {{
            font-size: 1.16rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
        }}

        /* Radio chọn bộ lọc bên trong các thẻ nội dung: dạng nút sáng thanh lịch */
        div[role="radiogroup"] {{
            display: flex !important;
            flex-direction: row !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 0.4rem !important;
            overflow-x: auto !important;
        }}
        div[role="radiogroup"] > label > div:first-child {{
            display: none !important;
        }}
        div[role="radiogroup"] > label {{
            background-color: #F7F9FC !important;
            border: 1px solid {BI_BORDER} !important;
            border-radius: 5px !important;
            padding: 0.48rem 0.92rem !important;
            margin: 0 !important;
            white-space: nowrap !important;
            cursor: pointer !important;
            transition: all 0.2s ease !important;
        }}
        div[role="radiogroup"] > label:hover {{
            background-color: {BI_BLUE_LIGHT} !important;
            border-color: {BI_BLUE} !important;
        }}
        div[role="radiogroup"] > label p {{
            font-family: {FONT_STACK} !important;
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin: 0 !important;
        }}
        div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {BI_NAVY} !important;
            border-color: {BI_NAVY} !important;
        }}
        div[role="radiogroup"] > label:has(input:checked) p {{
            color: #FFFFFF !important;
        }}

        /* Ghi đè riêng cho thanh mục lục chính 5 trang trên nền xanh navy: không viền hộp, phát sáng đáy và gạch chân trắng rực */
        .st-key-nav_page div[role="radiogroup"] {{
            gap: 0.25rem !important;
            align-items: stretch !important;
            padding-bottom: 0 !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label {{
            background: transparent !important;
            border: none !important;
            border-bottom: 3px solid transparent !important;
            border-radius: 0 !important;
            padding: 0.92rem 1.15rem 0.84rem 1.15rem !important;
            margin: 0 !important;
            position: relative !important;
            transition: background 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label p {{
            font-family: {FONT_STACK} !important;
            font-size: 1.20rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.015em !important;
            color: rgba(226, 238, 255, 0.82) !important;
            text-shadow: none !important;
            transition: color 0.22s ease, text-shadow 0.22s ease !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label:hover {{
            background: linear-gradient(180deg, rgba(125, 211, 252, 0.0) 12%, rgba(125, 211, 252, 0.16) 100%) !important;
            border: none !important;
            border-bottom: 3px solid rgba(224, 242, 254, 0.82) !important;
            box-shadow: inset 0 -10px 16px -10px rgba(147, 210, 255, 0.55) !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label:hover p {{
            color: #FFFFFF !important;
            text-shadow: 0 0 12px rgba(186, 230, 253, 0.72) !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label:has(input:checked) {{
            background: linear-gradient(180deg, rgba(125, 211, 252, 0.0) 8%, rgba(147, 197, 253, 0.24) 100%) !important;
            border: none !important;
            border-bottom: 3px solid #F0F9FF !important;
            box-shadow: inset 0 -14px 20px -10px rgba(147, 210, 255, 0.78), 0 4px 18px -2px rgba(186, 230, 253, 0.85) !important;
        }}
        .st-key-nav_page div[role="radiogroup"] > label:has(input:checked) p {{
            color: #FFFFFF !important;
            text-shadow: 0 0 14px rgba(191, 219, 254, 0.92), 0 0 5px rgba(255, 255, 255, 0.65) !important;
        }}

        /* Chữ công tắc bật chế độ minh họa gọn đẹp trên nền sáng */
        [data-testid="stCheckbox"] p,
        [data-testid="stToggle"] p {{
            font-family: {FONT_STACK} !important;
            font-size: 1.06rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
        }}

        /* Tabs ngang phông lớn sáng rõ */
        .stTabs [data-baseweb="tab-list"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            border-bottom: 2px solid {BI_BORDER} !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 0.25rem 0.5rem 0 0.5rem !important;
            gap: 0.4rem !important;
        }}
        button[data-baseweb="tab"] p {{
            font-family: {FONT_STACK} !important;
            font-size: 1.15rem !important;
            font-weight: 700 !important;
            color: {BI_MUTED} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] p {{
            color: {BI_NAVY} !important;
        }}

        /* Logo Khí hậu và Dự báo Việt Nam phát sáng trang trọng ở góc phải thanh điều hướng xanh navy */
        .vn-logo-box {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.78rem;
            padding: 0.35rem 0.15rem 0.5rem 0.15rem;
            box-sizing: border-box;
            width: 100%;
        }}
        .vn-logo-text {{
            text-align: right;
            white-space: nowrap;
        }}
        .vn-logo-title {{
            font-size: 1.24rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: 0.03em;
            line-height: 1.2;
            text-transform: uppercase;
            text-shadow: 0 0 12px rgba(186, 230, 253, 0.55);
        }}
        .vn-logo-sub {{
            font-size: 0.96rem;
            color: #B9D6F8;
            line-height: 1.25;
            margin-top: 0.14rem;
        }}
        .vn-logo-badge {{
            flex-shrink: 0;
            filter: drop-shadow(0 0 9px rgba(147, 210, 255, 0.62));
        }}

        /* Tiêu đề phần nội dung bên trong mỗi khung thẻ */
        .bi-section-head {{
            font-size: 1.32rem;
            font-weight: 700;
            color: {BI_NAVY};
            border-bottom: 2px solid #EDF1F6;
            padding-bottom: 0.42rem;
            margin-bottom: 0.75rem;
        }}

        /* Thẻ chỉ số KPI sáng chuẩn bảng quản trị */
        .bi-kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid {BI_BORDER};
            border-top: 3px solid {BI_BLUE};
            border-radius: 6px;
            padding: 1.0rem 1.05rem;
            text-align: center;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            min-height: 146px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-sizing: border-box;
        }}
        .bi-kpi-title {{
            font-size: 1.18rem;
            font-weight: 700;
            color: #263240;
            margin-bottom: 0.35rem;
            line-height: 1.3;
        }}
        .bi-kpi-value {{
            font-size: 2.32rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.32rem;
        }}
        .bi-kpi-sub {{
            font-size: 1.02rem;
            color: {BI_MUTED};
            line-height: 1.35;
        }}

        /* Hộp thông báo sáng rõ, không nền tối */
        .bi-notice-info {{
            background-color: #FFFFFF;
            border: 1px solid {BI_BORDER};
            border-left: 5px solid {BI_BLUE};
            border-radius: 6px;
            padding: 0.95rem 1.2rem;
            margin-bottom: 0.85rem;
            font-size: 1.14rem;
            line-height: 1.6;
            color: {BI_TEXT};
        }}
        .bi-notice-warn {{
            background-color: {BI_AMBER_LIGHT};
            border: 1px solid #F0D290;
            border-left: 5px solid {BI_AMBER};
            border-radius: 6px;
            padding: 0.92rem 1.2rem;
            margin-bottom: 0.85rem;
            font-size: 1.14rem;
            line-height: 1.6;
            color: #3D2B08;
        }}

        /* Bảng dữ liệu tự thiết kế nền sáng, chữ Times New Roman, viền rõ, cuộn mượt */
        .bi-table-card {{
            background-color: #FFFFFF;
            border: 1px solid {BI_BORDER};
            border-radius: 6px;
            overflow: hidden;
            margin-bottom: 0.85rem;
            box-sizing: border-box;
            width: 100%;
        }}
        .bi-table-caption {{
            background-color: #F7F9FC;
            border-bottom: 1px solid {BI_BORDER};
            padding: 0.65rem 1.0rem;
            font-size: 1.20rem;
            font-weight: 700;
            color: {BI_NAVY};
        }}
        .bi-table-scroll {{
            width: 100%;
            overflow-x: auto;
            overflow-y: auto;
            box-sizing: border-box;
        }}
        table.bi-table {{
            width: 100%;
            border-collapse: collapse;
            background-color: #FFFFFF;
            color: {BI_TEXT};
            font-family: {FONT_STACK};
            font-size: 1.08rem;
        }}
        table.bi-table thead th {{
            position: sticky;
            top: 0;
            z-index: 2;
            background-color: #EDF2F8;
            color: {BI_NAVY};
            font-weight: 700;
            text-align: left;
            padding: 0.68rem 0.85rem;
            border-bottom: 2px solid {BI_BLUE};
            border-right: 1px solid #DCE4EE;
            white-space: nowrap;
        }}
        table.bi-table thead th.num-col {{
            text-align: right;
        }}
        table.bi-table tbody td {{
            padding: 0.58rem 0.85rem;
            border-bottom: 1px solid #E8EDF3;
            border-right: 1px solid #F0F3F8;
            color: {BI_TEXT};
            vertical-align: middle;
            line-height: 1.45;
        }}
        table.bi-table tbody td.num-col {{
            text-align: right;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        table.bi-table tbody tr:nth-child(even) {{
            background-color: #FAFBFD;
        }}
        table.bi-table tbody tr:hover {{
            background-color: {BI_BLUE_LIGHT};
        }}

        /* Khóa chặt mọi cột, khung ảnh, biểu đồ Plotly và iframe bên trong khung trắng không bao giờ vượt biên */
        [data-testid="stColumn"],
        [data-testid="stElementContainer"],
        [data-testid="stFullScreenFrame"],
        [data-testid="stImageContainer"] {{
            max-width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
        }}
        button[data-testid="stBaseButton-secondary"] {{
            background-color: #FFFFFF !important;
            color: {BI_NAVY} !important;
            border: 1px solid {BI_BORDER} !important;
            font-family: {FONT_STACK} !important;
            font-size: 1.08rem !important;
            font-weight: 700 !important;
        }}
        button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: {BI_BLUE_LIGHT} !important;
            border-color: {BI_BLUE} !important;
        }}
        button[data-testid="stBaseButton-primary"] {{
            background-color: {BI_NAVY} !important;
            color: #FFFFFF !important;
            border: 1px solid {BI_NAVY} !important;
            font-family: {FONT_STACK} !important;
            font-size: 1.08rem !important;
            font-weight: 700 !important;
        }}
        [data-testid="stPlotlyChart"] {{
            background-color: #FFFFFF !important;
            border: 1px solid {BI_BORDER} !important;
            border-radius: 6px !important;
            padding: 0.45rem !important;
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow: hidden !important;
        }}
        [data-testid="stPlotlyChart"] > div {{
            max-width: 100% !important;
            overflow: hidden !important;
        }}
        [data-testid="stImage"] {{
            background-color: #FFFFFF !important;
            border: 1px solid {BI_BORDER} !important;
            border-radius: 6px !important;
            padding: 0.8rem !important;
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow: hidden !important;
            margin-bottom: 0.85rem !important;
        }}
        [data-testid="stImage"] img {{
            width: 100% !important;
            max-width: 100% !important;
            height: auto !important;
            display: block !important;
            object-fit: contain !important;
            border-radius: 3px !important;
        }}
        [data-testid="stImageCaption"] {{
            font-family: {FONT_STACK} !important;
            font-size: 1.06rem !important;
            color: {BI_MUTED} !important;
            margin-top: 0.5rem !important;
            line-height: 1.45 !important;
            text-align: left !important;
        }}
        iframe {{
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
            border: 1px solid {BI_BORDER} !important;
            border-radius: 6px !important;
            background-color: #FFFFFF !important;
        }}

        /* Chân trang kính mờ trắng nổi bật trên ảnh nền */
        .tv5-footer {{
            margin-top: 1.4rem;
            padding: 0.95rem 1.25rem;
            background-color: rgba(255, 255, 255, 0.90);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(203, 213, 225, 0.88);
            border-radius: 8px;
            font-size: 1.06rem;
            color: {BI_MUTED};
            line-height: 1.55;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_right_vietnam_logo() -> None:
    """Hiển thị biểu trưng Khí hậu và Dự báo Việt Nam phát sáng hài hòa ở góc phải thanh điều hướng xanh navy."""
    st.markdown(
        """
        <div class="vn-logo-box">
            <div class="vn-logo-text">
                <div class="vn-logo-title">Khí hậu và Dự báo Việt Nam</div>
                <div class="vn-logo-sub">Phân tích Khí tượng 63 Tỉnh Thành</div>
            </div>
            <svg class="vn-logo-badge" width="46" height="46" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Biểu trưng Khí hậu và Dự báo Việt Nam">
                <rect x="2" y="2" width="60" height="60" rx="10" fill="rgba(255,255,255,0.08)" stroke="#BFDBFE" stroke-width="2"/>
                <circle cx="24" cy="23" r="8.8" fill="#FBBF24"/>
                <path d="M24 9V12M24 34V37M10 23H13M35 23H38M14.2 13.2L16.4 15.4M31.6 30.6L33.8 32.8M33.8 13.2L31.6 15.4M16.4 30.6L14.2 32.8" stroke="#FDE68A" stroke-width="2" stroke-linecap="round"/>
                <path d="M24 39H46.5C51.2 39 55 35.2 55 30.5C55 26.1 51.6 22.5 47.3 22.1C45.9 16.9 41.2 13 35.5 13C28.8 13 23.4 18.3 23.3 25C19.2 25.4 16 28.8 16 33C16 36.3 18.7 39 22 39H24Z" fill="#FFFFFF" stroke="#E0F2FE" stroke-width="1.8" stroke-linejoin="round"/>
                <path d="M12 46.5C17 44 22 49 27 46.5C32 44 37 49 42 46.5C47 44 50 47.5 53 46.5" stroke="#7DD3FC" stroke-width="2.5" stroke-linecap="round"/>
                <path d="M15 53C20 50.5 25 55.5 30 53C35 50.5 40 55.5 45 53C48 51.5 50.5 53 52 53" stroke="#6EE7B7" stroke-width="2.2" stroke-linecap="round"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str) -> None:
    """Tiêu đề mục rõ ràng nằm bên trong khung thẻ."""
    st.markdown(f'<div class="bi-section-head">{html.escape(title)}</div>', unsafe_allow_html=True)


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str = "",
    accent: str = BI_BLUE,
) -> None:
    """Hiển thị thẻ chỉ số KPI sáng có viền đỉnh màu đồng bộ bảng quản trị."""
    sub_html = f'<div class="bi-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="bi-kpi-card" style="border-top-color:{accent};">
            <div class="bi-kpi-title">{html.escape(title)}</div>
            <div class="bi-kpi-value" style="color:{accent};">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


_HIDDEN_INTERNAL_TABLE_COLS: frozenset[str] = frozenset(
    {
        "dataset_version",
        "model_version",
        "city_id",
        "artifact_path",
        "source_path",
    }
)

_CLEAN_TABLE_HEADER_MAP: dict[str, str] = {
    "season": "Mùa khí tượng",
    "region": "Vùng khí hậu",
    "province_name": "Tỉnh thành",
    "threshold": "Ngưỡng quyết định",
    "f1": "Điểm F1",
    "pr_auc": "PR AUC",
    "roc_auc": "ROC AUC",
    "precision": "Precision",
    "recall": "Recall",
    "accuracy": "Độ chính xác",
    "brier_score": "Sai số Brier",
    "ece_10bin": "Sai số hiệu chỉnh 10 nhóm",
    "support": "Số ngày đánh giá",
    "n_samples": "Số mẫu",
    "n_rows": "Số bản ghi",
    "n_locations": "Số địa điểm",
    "rain_rate": "Tỷ lệ ngày mưa",
    "model_name": "Tên mô hình",
    "feature_set": "Nhóm đặc trưng",
    "variant": "Biến thể cấu hình",
    "scope": "Phạm vi đánh giá",
}


def render_bi_table(
    df: pd.DataFrame,
    title: str | None = None,
    max_height: int = 400,
    float_decimals: int = 2,
) -> None:
    """Hiển thị bảng dữ liệu tự thiết kế nền sáng, chữ Times New Roman, viền khung rõ ràng."""
    if df is None or len(df) == 0:
        st.markdown(
            '<div class="bi-notice-info">Hiện không có bản ghi nào phù hợp với điều kiện lọc đã chọn.</div>',
            unsafe_allow_html=True,
        )
        return

    clean_df = df.drop(
        columns=[c for c in df.columns if str(c).strip() in _HIDDEN_INTERNAL_TABLE_COLS],
        errors="ignore",
    ).copy()
    rename_map = {
        c: _CLEAN_TABLE_HEADER_MAP[str(c)]
        for c in clean_df.columns
        if str(c) in _CLEAN_TABLE_HEADER_MAP and _CLEAN_TABLE_HEADER_MAP[str(c)] not in clean_df.columns
    }
    if rename_map:
        clean_df = clean_df.rename(columns=rename_map)

    numeric_cols: set[str] = set()
    for col in clean_df.columns:
        if pd.api.types.is_numeric_dtype(clean_df[col]):
            numeric_cols.add(str(col))

    header_cells = "".join(
        f'<th class="{"num-col" if str(col) in numeric_cols else ""}">{html.escape(str(col))}</th>'
        for col in clean_df.columns
    )

    body_rows: list[str] = []
    for _, row in clean_df.iterrows():
        tds: list[str] = []
        for col in clean_df.columns:
            val = row[col]
            is_num = str(col) in numeric_cols
            if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)) or pd.isna(val):
                disp = "—"
            elif isinstance(val, (bool, np.bool_)):
                disp = "Có" if bool(val) else "Không"
            elif isinstance(val, (int, np.integer)):
                disp = f"{int(val):,}"
            elif isinstance(val, (float, np.floating)):
                if float(val).is_integer() and abs(float(val)) >= 100:
                    disp = f"{int(round(float(val))):,}"
                else:
                    disp = f"{float(val):,.{float_decimals}f}"
            else:
                disp = strip_parenthetical_notes(str(val))
            tds.append(f'<td class="{"num-col" if is_num else ""}">{html.escape(disp)}</td>')
        body_rows.append(f"<tr>{''.join(tds)}</tr>")

    caption_html = f'<div class="bi-table-caption">{html.escape(title)}</div>' if title else ""
    table_html = (
        f'<div class="bi-table-card">'
        f"{caption_html}"
        f'<div class="bi-table-scroll" style="max-height:{int(max_height)}px;">'
        f'<table class="bi-table">'
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table>"
        f"</div>"
        f"</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_demo_notice(detail: str | None = None) -> None:
    """Thông báo trang nhã khi người dùng bật chế độ xem minh họa tương tác."""
    suffix = f" {detail}" if detail else ""
    st.markdown(
        f"""
        <div class="bi-notice-warn">
            <b>Đang bật chế độ xem minh họa tương tác.</b>
            Phần biểu đồ tương tác đang sử dụng chuỗi dữ liệu mô phỏng để trình diễn đầy đủ chức năng giao diện khi máy hiện tại chưa nạp tệp dữ liệu lớn.{suffix}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_unavailable_notice(title: str, message: str) -> None:
    """Thông báo gọn gàng trên nền sáng khi tệp dữ liệu lớn chưa được nạp trên máy hiện tại."""
    st.markdown(
        f"""
        <div class="bi-notice-info">
            <div style="font-size:1.22rem;font-weight:700;color:{BI_NAVY};margin-bottom:0.3rem;">{html.escape(title)}</div>
            <div>{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_bi_arc_gauge(
    title: str,
    value: float,
    min_val: float = 0.0,
    max_val: float = 100.0,
    suffix: str = " %",
    decimals: int = 2,
    bar_color: str = BI_BLUE,
    subtitle: str = "",
    threshold_val: float | None = None,
    height: int = 250,
) -> go.Figure:
    """Dựng đồng hồ bán nguyệt sáng rõ đồng bộ bảng quản trị."""
    gauge_cfg: dict[str, Any] = {
        "axis": {
            "range": [min_val, max_val],
            "tickwidth": 1,
            "tickcolor": BI_MUTED,
            "tickfont": {"family": FONT_STACK, "size": 14, "color": BI_MUTED},
        },
        "bar": {"color": bar_color, "thickness": 0.72},
        "bgcolor": BI_TRACK_GRAY,
        "borderwidth": 0,
    }
    if threshold_val is not None:
        gauge_cfg["threshold"] = {
            "line": {"color": BI_CORAL, "width": 3},
            "thickness": 0.82,
            "value": threshold_val,
        }

    title_text = f"<b>{title}</b>"
    if subtitle:
        title_text = f"<b>{title}</b><br><span style='font-size:15px;color:{BI_MUTED}'>{subtitle}</span>"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(value),
            title={"text": title_text, "font": {"family": FONT_STACK, "size": 18, "color": BI_NAVY}},
            number={
                "suffix": suffix,
                "valueformat": f".{decimals}f",
                "font": {"family": FONT_STACK, "size": 30, "color": BI_NAVY},
            },
            gauge=gauge_cfg,
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": FONT_STACK, "size": 16, "color": BI_TEXT},
        height=height,
        margin={"l": 20, "r": 20, "t": 66, "b": 16},
    )
    return fig


def get_variable_label_and_unit(var_name: str) -> tuple[str, str, str]:
    """Trả về tên tiếng Việt cụ thể, đơn vị đo và chuỗi ghép không dùng ngoặc đơn."""
    spec = (
        CLEAN_VARIABLE_SPECS.get(var_name)
        or UNIT_SPECS.get(var_name)
        or CLIMATE_PROFILE_LABELS.get(var_name)
    )
    if spec is not None:
        lbl = strip_parenthetical_notes(spec["label"])
        unit = strip_parenthetical_notes(spec["unit"])
        return lbl, unit, f"{lbl}, đơn vị {unit}"
    clean_name = strip_parenthetical_notes(var_name)
    return clean_name, "đơn vị chuẩn", clean_name


def format_centroid_distance(val: Any) -> str:
    """Định dạng khoảng cách tới tâm cụm rõ ràng."""
    if val is None or pd.isna(val):
        return "Không áp dụng"
    try:
        fval = float(val)
        if not np.isfinite(fval):
            return "Không áp dụng"
        return f"{fval:.4f}"
    except (TypeError, ValueError):
        return "Không áp dụng"


def build_shared_grid_note(
    city_id: str,
    city_to_province: Mapping[str, str] | None = None,
) -> str:
    """Giải thích ngắn gọn nếu địa phương dùng chung ô lưới không gian 0,25 độ."""
    info = DUPLICATE_GRID_MAP.get(str(city_id))
    if info is None:
        return "Ô lưới khí tượng độc lập"
    partner_id = info["partner_city_id"]
    partner_label = (
        str(city_to_province[partner_id])
        if city_to_province and partner_id in city_to_province
        else partner_id
    )
    return f"Chung ô lưới {info['grid_coord']} với {partner_label}"


def build_shared_grid_pairs_table(locations_df: pd.DataFrame) -> pd.DataFrame:
    """Bảng ba cặp tỉnh lân cận dùng chung tâm ô lưới khí tượng 0,25 độ."""
    by_id = locations_df.set_index("city_id")
    records: list[dict[str, Any]] = []
    for idx, (city_a, city_b) in enumerate(DUPLICATE_GRID_PAIRS, start=1):
        coord = DUPLICATE_GRID_COORDS[(city_a, city_b)]
        name_a = str(by_id.loc[city_a, "province_name"]) if city_a in by_id.index else city_a
        name_b = str(by_id.loc[city_b, "province_name"]) if city_b in by_id.index else city_b
        reg_a = str(by_id.loc[city_a, "region"]) if city_a in by_id.index else ""
        reg_b = str(by_id.loc[city_b, "region"]) if city_b in by_id.index else ""
        records.append(
            {
                "Thứ tự cặp": f"Cặp số {idx}",
                "Tọa độ tâm ô lưới 0,25 độ": coord,
                "Địa phương thứ nhất": name_a,
                "Địa phương thứ hai": name_b,
                "Vùng khí hậu": reg_a if reg_a == reg_b else f"{reg_a} và {reg_b}",
                "Ảnh hưởng tới dữ liệu": "Hai tỉnh cùng chia sẻ một chuỗi số liệu khí tượng đầu vào",
            }
        )
    return pd.DataFrame(records)


def _simplify_ring(ring: Sequence[Any], decimals: int = 4) -> list[list[float]]:
    out: list[list[float]] = []
    for pt in ring:
        if len(pt) >= 2:
            rpt = [round(float(pt[0]), decimals), round(float(pt[1]), decimals)]
            if not out or out[-1] != rpt:
                out.append(rpt)
    if len(out) < 4 and len(ring) >= 2:
        return [[round(float(p[0]), 5), round(float(p[1]), 5)] for p in ring if len(p) >= 2]
    if out and out[0] != out[-1]:
        out.append(out[0])
    return out


def _geometry_to_multipolygon_coords(geometry: Mapping[str, Any]) -> list[Any]:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    raw_polys: list[Any] = []
    if gtype == "Polygon":
        raw_polys = [coords]
    elif gtype == "MultiPolygon":
        raw_polys = list(coords)
    simplified: list[Any] = []
    for poly in raw_polys:
        if poly:
            simplified.append([_simplify_ring(ring) for ring in poly if ring])
    return simplified


def _extract_outline_lon_lat(multipoly_coords: Sequence[Any]) -> tuple[list[float | None], list[float | None]]:
    lons: list[float | None] = []
    lats: list[float | None] = []
    for poly in multipoly_coords:
        if not poly:
            continue
        exterior_ring = poly[0]
        for pt in exterior_ring:
            if len(pt) >= 2:
                lons.append(float(pt[0]))
                lats.append(float(pt[1]))
        lons.append(None)
        lats.append(None)
    return lons, lats


def prepare_vietnam_geojson(
    geojson_obj: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Gộp đa giác Quần đảo Hoàng Sa và Quần đảo Trường Sa vào Đà Nẵng và Khánh Hòa."""
    mainland_by_name: dict[str, dict[str, Any]] = {}
    island_features: list[dict[str, Any]] = []
    island_overlays: list[dict[str, Any]] = []

    for raw_feat in geojson_obj.get("features", []):
        feat = copy.deepcopy(raw_feat)
        props = feat.get("properties") or {}
        name = str(props.get("Name", "")).strip()
        note = props.get("Note")
        if note:
            island_features.append(feat)
            mp_coords = _geometry_to_multipolygon_coords(feat.get("geometry") or {})
            lons, lats = _extract_outline_lon_lat(mp_coords)
            valid_lons = [x for x in lons if x is not None]
            valid_lats = [y for y in lats if y is not None]
            island_overlays.append(
                {
                    "name": name,
                    "note": str(note),
                    "lons": lons,
                    "lats": lats,
                    "center_lon": float(np.mean(valid_lons)) if valid_lons else 112.0,
                    "center_lat": float(np.mean(valid_lats)) if valid_lats else 16.5,
                }
            )
        else:
            mp_coords = _geometry_to_multipolygon_coords(feat.get("geometry") or {})
            feat["geometry"] = {"type": "MultiPolygon", "coordinates": mp_coords}
            mainland_by_name[name] = feat

    for isl_feat in island_features:
        parent_name = str((isl_feat.get("properties") or {}).get("Name", "")).strip()
        isl_mp = _geometry_to_multipolygon_coords(isl_feat.get("geometry") or {})
        if parent_name in mainland_by_name and isl_mp:
            mainland_by_name[parent_name]["geometry"]["coordinates"].extend(isl_mp)

    merged_geojson: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": list(mainland_by_name.values()),
    }
    return merged_geojson, island_overlays


def add_sovereignty_traces(
    fig: go.Figure,
    island_overlays: Sequence[Mapping[str, Any]] | None = None,
) -> go.Figure:
    """Hiển thị Quần đảo Hoàng Sa thuộc Đà Nẵng và Quần đảo Trường Sa thuộc Khánh Hòa."""
    if island_overlays:
        all_lons: list[float | None] = []
        all_lats: list[float | None] = []
        for item in island_overlays:
            all_lons.extend(item["lons"])
            all_lats.extend(item["lats"])
        if all_lons:
            fig.add_trace(
                go.Scattergeo(
                    lon=all_lons,
                    lat=all_lats,
                    mode="lines",
                    line={"color": BI_BLUE, "width": 1.4},
                    name="Đường bờ hải đảo",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    arch_lons = [item["lon"] for item in SOVEREIGNTY_ARCHIPELAGOS]
    arch_lats = [item["lat"] for item in SOVEREIGNTY_ARCHIPELAGOS]
    arch_labels = [item["label"] for item in SOVEREIGNTY_ARCHIPELAGOS]
    arch_hover = [
        f"<b>{item['full_name']}</b><br>Tọa độ: {item['lat']:.2f} độ Bắc, {item['lon']:.2f} độ Đông"
        for item in SOVEREIGNTY_ARCHIPELAGOS
    ]

    fig.add_trace(
        go.Scattergeo(
            lon=arch_lons,
            lat=arch_lats,
            mode="markers+text",
            text=arch_labels,
            textposition=["top center", "bottom center"],
            textfont={"size": 14, "color": BI_NAVY, "family": FONT_STACK},
            marker={
                "size": 9,
                "symbol": "diamond",
                "color": BI_CORAL,
                "line": {"width": 1.6, "color": "#FFFFFF"},
            },
            hovertemplate="%{customdata}<extra></extra>",
            customdata=arch_hover,
            name="Quần đảo Hoàng Sa và Trường Sa",
            showlegend=True,
        )
    )

    fig.update_geos(
        projection_type="mercator",
        visible=True,
        lonaxis_range=VN_LON_RANGE,
        lataxis_range=VN_LAT_RANGE,
        showcoastlines=True,
        coastlinecolor="#B8C4D4",
        showland=True,
        landcolor="#F8FAFC",
        showocean=True,
        oceancolor="#F0F5FA",
        showcountries=True,
        countrycolor="#CBD5E1",
        showframe=True,
        framecolor=BI_BORDER,
    )
    return fig


def build_vietnam_choropleth_map(
    df: pd.DataFrame,
    merged_geojson: dict[str, Any],
    island_overlays: Sequence[Mapping[str, Any]],
    value_col: str,
    title: str,
    colorbar_title: str | None = None,
    is_categorical: bool = False,
    color_continuous_scale: str | Sequence[str] = "Blues",
    color_discrete_map: Mapping[str, str] | None = None,
    category_orders: Mapping[str, Sequence[Any]] | None = None,
    range_color: tuple[float, float] | None = None,
    value_format: str = ".2f",
    unit_suffix: str = "",
    extra_hover_cols: Sequence[tuple[str, str]] | None = None,
    mark_shared_grids: bool = True,
    height: int = 600,
) -> go.Figure:
    """Dựng bản đồ 63 tỉnh thành Việt Nam trên nền sáng phông Times New Roman."""
    plot_df = df.copy()
    city_to_prov = (
        dict(zip(plot_df["city_id"].astype(str), plot_df["province_name"].astype(str)))
        if "city_id" in plot_df.columns and "province_name" in plot_df.columns
        else {}
    )
    plot_df["_grid_note"] = plot_df["city_id"].astype(str).map(
        lambda cid: build_shared_grid_note(cid, city_to_prov)
    )

    if is_categorical:
        plot_df["_display_val"] = plot_df[value_col].astype(str)
    else:
        plot_df["_display_val"] = pd.to_numeric(plot_df[value_col], errors="coerce").map(
            lambda v: "Chưa có số liệu"
            if pd.isna(v)
            else f"{float(v):{value_format}}{(' ' + unit_suffix) if unit_suffix else ''}"
        )

    extra_lines: list[str] = []
    if extra_hover_cols:
        for col_name, col_label in extra_hover_cols:
            if col_name in plot_df.columns:
                extra_lines.append(
                    f"{strip_parenthetical_notes(col_label)}: " + plot_df[col_name].astype(str)
                )
    if extra_lines:
        extra_series = pd.Series(extra_lines[0], index=plot_df.index)
        for s in extra_lines[1:]:
            extra_series = extra_series + "<br>" + s
        plot_df["_extra_hover"] = "<br>" + extra_series
    else:
        plot_df["_extra_hover"] = ""

    val_label = strip_parenthetical_notes(colorbar_title or value_col)
    plot_df["_hover_html"] = (
        "<b>"
        + plot_df["province_name"].astype(str)
        + "</b> — Đô thị trung tâm: "
        + plot_df["display_name"].astype(str)
        + "<br>Vùng khí hậu: "
        + plot_df["region"].astype(str)
        + f"<br><b>{val_label}:</b> "
        + plot_df["_display_val"].astype(str)
        + "<br>Tọa độ: "
        + plot_df["latitude"].map(lambda x: f"{float(x):.2f} độ Bắc")
        + ", "
        + plot_df["longitude"].map(lambda x: f"{float(x):.2f} độ Đông")
        + " · Độ cao: "
        + plot_df["elevation"].map(lambda x: f"{float(x):.0f} m")
        + "<br>"
        + plot_df["_grid_note"].astype(str)
        + plot_df["_extra_hover"].astype(str)
    )

    clean_title = strip_parenthetical_notes(title)
    if is_categorical:
        plot_df[value_col] = plot_df[value_col].astype(str)
        fig = px.choropleth(
            plot_df,
            geojson=merged_geojson,
            locations="geojson_name",
            featureidkey="properties.Name",
            color=value_col,
            color_discrete_map=dict(color_discrete_map) if color_discrete_map else None,
            category_orders=dict(category_orders) if category_orders else None,
            color_discrete_sequence=list(BI_COLOR_SEQUENCE),
            custom_data=["_hover_html"],
        )
    else:
        fig = px.choropleth(
            plot_df,
            geojson=merged_geojson,
            locations="geojson_name",
            featureidkey="properties.Name",
            color=value_col,
            color_continuous_scale=color_continuous_scale,
            range_color=list(range_color) if range_color is not None else None,
            labels={value_col: val_label},
            custom_data=["_hover_html"],
        )

    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>",
        marker_line_color="#475569",
        marker_line_width=0.7,
    )

    if mark_shared_grids and "shares_era5_grid" in plot_df.columns:
        shared_rows = plot_df.loc[plot_df["shares_era5_grid"].astype(bool)]
        if len(shared_rows) > 0:
            fig.add_trace(
                go.Scattergeo(
                    lon=shared_rows["longitude"],
                    lat=shared_rows["latitude"],
                    mode="markers",
                    marker={
                        "size": 8,
                        "symbol": "circle-open",
                        "color": BI_AMBER,
                        "line": {"width": 2.0, "color": "#B45309"},
                    },
                    customdata=shared_rows["_hover_html"],
                    hovertemplate="%{customdata}<extra></extra>",
                    name="Tỉnh chung tâm ô lưới 0,25 độ",
                    showlegend=True,
                )
            )

    add_sovereignty_traces(fig, island_overlays)

    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        autosize=True,
        font={"family": FONT_STACK, "size": 15, "color": BI_TEXT},
        title={
            "text": f"<b>{clean_title}</b>",
            "x": 0.01,
            "font": {"family": FONT_STACK, "size": 20, "color": BI_NAVY},
        },
        height=height,
        margin={"l": 8, "r": 8, "t": 54, "b": 14},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.05,
            "xanchor": "left",
            "x": 0.0,
            "font": {"family": FONT_STACK, "size": 14, "color": BI_TEXT},
        },
        coloraxis_colorbar={
            "title": {"text": val_label, "font": {"family": FONT_STACK, "size": 15}},
            "tickfont": {"family": FONT_STACK, "size": 14},
            "thickness": 14,
            "len": 0.72,
        },
    )
    return fig


def build_probability_gauge_figure(
    prob_rain: float,
    threshold: float,
    uncertainty_band: tuple[float, float] = UNCERTAINTY_BAND,
    province_label: str = "",
    target_date_str: str = "",
) -> go.Figure:
    """Đồng hồ bán nguyệt xác suất mưa ngày kế tiếp."""
    low_u, high_u = uncertainty_band
    if low_u <= prob_rain <= high_u:
        arc_color = BI_AMBER
    elif prob_rain >= threshold:
        arc_color = BI_BLUE
    else:
        arc_color = BI_GREEN

    clean_prov = strip_parenthetical_notes(province_label)
    sub = (
        f"{clean_prov} · Ngày dự báo {target_date_str} · Ngưỡng quyết định {threshold * 100:.0f}%"
        if clean_prov
        else f"Ngưỡng quyết định {threshold * 100:.0f}%"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_rain * 100.0,
            title={
                "text": f"<b>Xác suất mưa ngày kế tiếp</b><br><span style='font-size:15px;color:{BI_MUTED}'>{sub}</span>",
                "font": {"family": FONT_STACK, "size": 20, "color": BI_NAVY},
            },
            number={
                "suffix": " %",
                "valueformat": ".2f",
                "font": {"family": FONT_STACK, "size": 36, "color": BI_NAVY},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 20, 36, 46, 56, 80, 100],
                    "ticktext": ["0%", "20%", "36%", "46%", "56%", "80%", "100%"],
                    "tickfont": {"family": FONT_STACK, "size": 14, "color": BI_TEXT},
                },
                "bar": {"color": arc_color, "thickness": 0.68},
                "bgcolor": BI_TRACK_GRAY,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, low_u * 100.0], "color": "#EDF2F7"},
                    {"range": [low_u * 100.0, high_u * 100.0], "color": "#FDECC8"},
                    {"range": [high_u * 100.0, 100], "color": "#E6EFF8"},
                ],
                "threshold": {
                    "line": {"color": BI_CORAL, "width": 3.5},
                    "thickness": 0.84,
                    "value": threshold * 100.0,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": FONT_STACK, "size": 16, "color": BI_TEXT},
        height=310,
        margin={"l": 24, "r": 24, "t": 76, "b": 18},
    )
    return fig


def build_8day_history_figure(history_8d_df: pd.DataFrame, province_label: str) -> go.Figure:
    """Biểu đồ kết hợp lượng mưa, nhiệt độ và độ ẩm 8 ngày liên tiếp đầu vào dự báo."""
    work = history_8d_df.copy()
    d_col = "date" if "date" in work.columns else "obs_date"
    work["_d_str"] = pd.to_datetime(work[d_col]).dt.strftime("%Y-%m-%d")
    clean_prov = strip_parenthetical_notes(province_label)

    fig = go.Figure()
    if "precipitation_sum" in work.columns:
        fig.add_trace(
            go.Bar(
                x=work["_d_str"],
                y=work["precipitation_sum"],
                name="Tổng lượng mưa ngày, mm",
                marker_color=BI_BLUE,
                yaxis="y1",
                hovertemplate="Ngày %{x}<br>Tổng lượng mưa: %{y:.2f} mm<extra></extra>",
            )
        )
    if "temperature_mean" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["_d_str"],
                y=work["temperature_mean"],
                mode="lines+markers",
                name="Nhiệt độ trung bình, °C",
                line={"color": BI_CORAL, "width": 2.6},
                marker={"size": 7, "color": BI_CORAL},
                yaxis="y2",
                hovertemplate="Ngày %{x}<br>Nhiệt độ trung bình: %{y:.2f} °C<extra></extra>",
            )
        )
    if "relative_humidity_mean" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["_d_str"],
                y=work["relative_humidity_mean"],
                mode="lines+markers",
                name="Độ ẩm tương đối, %",
                line={"color": BI_AMBER, "width": 2.4},
                marker={"size": 7, "color": BI_AMBER},
                yaxis="y2",
                hovertemplate="Ngày %{x}<br>Độ ẩm trung bình: %{y:.1f} %<extra></extra>",
            )
        )

    apply_bi_plotly_layout(
        fig,
        title=f"Diễn biến khí tượng 8 ngày liên tiếp tại {clean_prov}",
        height=370,
        margin={"l": 18, "r": 18, "t": 58, "b": 60},
    )
    fig.update_layout(
        xaxis={"title": "Chuỗi 8 ngày quan trắc khép sổ lúc 23 giờ", "type": "category"},
        yaxis={"title": "Tổng lượng mưa ngày, mm", "side": "left", "rangemode": "tozero"},
        yaxis2={
            "title": "Nhiệt độ °C và Độ ẩm %",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "tickfont": {"family": FONT_STACK, "size": 15, "color": BI_TEXT},
            "title_font": {"family": FONT_STACK, "size": 17, "color": BI_NAVY},
        },
        legend={"orientation": "h", "y": -0.24, "x": 0.0, "font": {"family": FONT_STACK, "size": 15}},
    )
    return fig


def build_confusion_matrix_figure(cm: Mapping[str, Any], threshold: float) -> go.Figure:
    """Ma trận nhầm lẫn sáng rõ trên nền trắng."""
    tn = int(cm.get("tn", 0))
    fp = int(cm.get("fp", 0))
    fn = int(cm.get("fn", 0))
    tp = int(cm.get("tp", 0))

    neg_total = max(tn + fp, 1)
    pos_total = max(fn + tp, 1)
    z_matrix = [[tn, fp], [fn, tp]]
    text_matrix = [
        [
            f"Dự báo đúng ngày khô\n{tn:,} ngày · {tn / neg_total:.1%}",
            f"Báo động mưa giả\n{fp:,} ngày · {fp / neg_total:.1%}",
        ],
        [
            f"Bỏ sót ngày mưa\n{fn:,} ngày · {fn / pos_total:.1%}",
            f"Dự báo đúng ngày mưa\n{tp:,} ngày · {tp / pos_total:.1%}",
        ],
    ]
    x_labels = ["Dự báo không mưa", "Dự báo có mưa"]
    y_labels = ["Thực tế không mưa dưới 1 mm", "Thực tế có mưa từ 1 mm"]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_matrix,
            x=x_labels,
            y=y_labels,
            text=text_matrix,
            texttemplate="%{text}",
            textfont={"size": 16, "family": FONT_STACK},
            colorscale=[[0.0, "#EDF3FA"], [0.5, "#7FA8CE"], [1.0, BI_NAVY]],
            showscale=True,
            hovertemplate="%{y}<br>%{x}<br>Số lượng: %{z:,} ngày<extra></extra>",
        )
    )
    apply_bi_plotly_layout(
        fig,
        title=f"Ma trận nhầm lẫn tại ngưỡng quyết định {threshold:.2f}",
        height=380,
        margin={"l": 18, "r": 18, "t": 56, "b": 30},
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def build_cluster_profile_chart(profiles_df: pd.DataFrame) -> go.Figure | None:
    """Biểu đồ cột nhóm đối chiếu đặc trưng chuẩn hóa giữa các cụm khí hậu."""
    excluded = {"cluster_id", "city_count", "n_cities", "count"}
    num_cols = [
        c
        for c in profiles_df.select_dtypes(include=[np.number]).columns
        if c not in excluded
    ]
    if not num_cols:
        return None

    work = profiles_df.copy()
    label_col = "cluster_label" if "cluster_label" in work.columns else "cluster_id"
    work["_cluster_display"] = work[label_col].astype(str).map(strip_parenthetical_notes)

    norm_records: list[dict[str, Any]] = []
    for col in num_cols[:10]:
        vals = pd.to_numeric(work[col], errors="coerce")
        std = float(vals.std(ddof=0)) if len(vals.dropna()) > 1 else 0.0
        mean = float(vals.mean()) if len(vals.dropna()) > 0 else 0.0
        z_vals = (vals - mean) / std if std > 1e-9 else vals * 0.0
        lbl, unit, _ = get_variable_label_and_unit(col)
        for idx, row in work.iterrows():
            raw_v = vals.loc[idx]
            norm_records.append(
                {
                    "Cụm khí hậu": str(row["_cluster_display"]),
                    "Đặc trưng khí hậu": lbl,
                    "Chỉ số chuẩn hóa Z": float(z_vals.loc[idx]) if pd.notna(z_vals.loc[idx]) else 0.0,
                    "Giá trị thực tế": f"{float(raw_v):.2f} {unit}" if pd.notna(raw_v) else "Không có",
                }
            )

    norm_df = pd.DataFrame(norm_records)
    fig = px.bar(
        norm_df,
        x="Đặc trưng khí hậu",
        y="Chỉ số chuẩn hóa Z",
        color="Cụm khí hậu",
        barmode="group",
        hover_data=["Giá trị thực tế"],
        color_discrete_sequence=list(BI_COLOR_SEQUENCE),
    )
    apply_bi_plotly_layout(
        fig,
        title="So sánh mức độ nổi bật của từng đặc trưng giữa các cụm khí hậu",
        height=430,
        margin={"l": 18, "r": 18, "t": 58, "b": 92},
    )
    fig.update_layout(
        xaxis_tickangle=-22,
        legend={"orientation": "h", "y": -0.28, "x": 0.0, "font": {"family": FONT_STACK, "size": 15}},
    )
    return fig


def render_figure_gallery(
    figure_paths: Sequence[Path],
    captions_map: Mapping[str, str] | None = None,
    cols: int = 2,
) -> None:
    """Hiển thị bộ biểu đồ đóng khung gọn theo từng hàng đều nhau, tuyệt đối không tràn viền."""
    if not figure_paths:
        st.markdown(
            '<div class="bi-notice-info">Chưa có biểu đồ tĩnh nào được nạp cho mục này.</div>',
            unsafe_allow_html=True,
        )
        return

    step = max(int(cols), 1)
    paths_list = list(figure_paths)
    for start in range(0, len(paths_list), step):
        row_items = paths_list[start : start + step]
        grid_cols = st.columns(step, gap="medium")
        for col_idx, fig_path in enumerate(row_items):
            caption = (
                captions_map.get(fig_path.name)
                if captions_map and fig_path.name in captions_map
                else strip_parenthetical_notes(fig_path.stem.replace("_", " "))
            )
            with grid_cols[col_idx]:
                st.image(str(fig_path), caption=caption, width="stretch")


__all__ = [
    "BI_AMBER",
    "BI_BLUE",
    "BI_COLOR_SEQUENCE",
    "BI_CORAL",
    "BI_GREEN",
    "BI_NAVY",
    "DQ_FIGURE_CAPTIONS",
    "EDA_FIGURE_CAPTIONS",
    "ERA5_ATTRIBUTION",
    "FONT_STACK",
    "PREDICTION_FIGURE_CAPTIONS",
    "REGION_COLOR_MAP",
    "SEASON_DISPLAY_NAMES_CLEAN",
    "SOVEREIGNTY_ARCHIPELAGOS",
    "VN_LAT_RANGE",
    "VN_LON_RANGE",
    "add_sovereignty_traces",
    "apply_bi_plotly_layout",
    "build_8day_history_figure",
    "build_bi_arc_gauge",
    "build_cluster_profile_chart",
    "build_confusion_matrix_figure",
    "build_probability_gauge_figure",
    "build_shared_grid_note",
    "build_shared_grid_pairs_table",
    "build_vietnam_choropleth_map",
    "format_centroid_distance",
    "get_page_theme",
    "get_variable_label_and_unit",
    "inject_custom_css",
    "inject_page_background",
    "prepare_vietnam_geojson",
    "render_bi_table",
    "render_demo_notice",
    "render_figure_gallery",
    "render_kpi_card",
    "render_page_hero",
    "render_section_heading",
    "render_top_right_vietnam_logo",
    "render_unavailable_notice",
    "strip_parenthetical_notes",
]
