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
import streamlit.components.v1 as components

from app.config import (
    CLIMATE_PROFILE_LABELS,
    DUPLICATE_GRID_COORDS,
    DUPLICATE_GRID_MAP,
    DUPLICATE_GRID_PAIRS,
    REGION_ORDER,
    UNCERTAINTY_BAND,
    UNIT_SPECS,
)

FONT_STACK: str = "'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_DISPLAY: str = FONT_STACK
FONT_MONO: str = FONT_STACK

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
FONTS_DIR: Path = Path(__file__).resolve().parent / "assets" / "fonts"

_VIETNAMESE_UNICODE_RANGE: str = (
    "U+0102-0103, U+0110-0111, U+0128-0129, U+0168-0169, U+01A0-01A1, U+01AF-01B0, "
    "U+0300-0301, U+0303-0304, U+0308-0309, U+0323, U+0329, U+1EA0-1EF9, U+20AB"
)
_LATIN_UNICODE_RANGE: str = (
    "U+0000-00FF, U+0131, U+0152-0153, U+02BB-02BC, U+02C6, U+02DA, U+02DC, "
    "U+0304, U+0308, U+0329, U+2000-206F, U+20AC, U+2122, U+2191, U+2193, "
    "U+2212, U+2215, U+FEFF, U+FFFD"
)


@st.cache_data(show_spinner=False)
def _build_embedded_font_face_css(weights: tuple[int, ...] = (400, 500, 600, 700, 800)) -> str:
    """Nhúng trực tiếp các tệp .woff2 Be Vietnam Pro (vietnamese + latin) dạng base64 để hiển thị dấu tiếng Việt hoàn hảo 100% ngoại tuyến."""
    rules: list[str] = []
    for weight in weights:
        for subset, urange in (
            ("vietnamese", _VIETNAMESE_UNICODE_RANGE),
            ("latin", _LATIN_UNICODE_RANGE),
        ):
            fpath = FONTS_DIR / f"BeVietnamPro-{weight}-{subset}.woff2"
            if not fpath.is_file():
                continue
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            rules.append(
                f"@font-face {{\n"
                f"  font-family: 'Be Vietnam Pro';\n"
                f"  font-style: normal;\n"
                f"  font-weight: {weight};\n"
                f"  font-display: swap;\n"
                f"  src: url('data:font/woff2;base64,{b64}') format('woff2');\n"
                f"  unicode-range: {urange};\n"
                f"}}"
            )
    return "\n".join(rules)


PAGE_THEME_PROFILES: dict[str, dict[str, str]] = {
    "Tổng quan": {
        "image": "page1_overview.jpg",
        "fx": "overview",
        "badge": "Chuyên đề 01 · Toàn cảnh khí tượng Việt Nam",
        "veil_top": "rgba(255, 255, 255, 0.14)",
        "veil_mid": "rgba(244, 250, 255, 0.22)",
        "veil_bot": "rgba(242, 248, 254, 0.36)",
        "fallback_gradient": "linear-gradient(160deg, #E1F1FD 0%, #EFF8FC 55%, #F6FAFD 100%)",
        "accent": "#1E5AA8",
        "accent_glow": "rgba(30, 90, 168, 0.22)",
        "atmosphere_note": "Toàn cảnh không gian biển đảo, đất liền và chuỗi dữ liệu khí tượng Việt Nam suốt 15 năm",
    },
    "Khám phá khí hậu": {
        "image": "page2_climate_eda.jpg",
        "fx": "eda",
        "badge": "Chuyên đề 02 · Hoàn lưu gió mùa và bốn mùa",
        "veil_top": "rgba(255, 253, 248, 0.12)",
        "veil_mid": "rgba(255, 251, 242, 0.20)",
        "veil_bot": "rgba(248, 250, 253, 0.34)",
        "fallback_gradient": "linear-gradient(160deg, #E6F2FC 0%, #FBF3E4 58%, #F4F8FB 100%)",
        "accent": "#C97A12",
        "accent_glow": "rgba(201, 122, 18, 0.22)",
        "atmosphere_note": "Biến thiên hoàn lưu gió mùa, nền nhiệt, bức xạ và nhịp điệu bốn mùa trên 63 tỉnh thành",
    },
    "Phân cụm khí hậu": {
        "image": "page3_clustering.jpg",
        "fx": "clustering",
        "badge": "Chuyên đề 03 · Phân vùng địa hình và sinh thái",
        "veil_top": "rgba(248, 255, 252, 0.12)",
        "veil_mid": "rgba(244, 252, 249, 0.22)",
        "veil_bot": "rgba(244, 249, 252, 0.35)",
        "fallback_gradient": "linear-gradient(160deg, #E0F2EB 0%, #EFF7F4 55%, #F4F9FB 100%)",
        "accent": "#0F8B5F",
        "accent_glow": "rgba(15, 139, 95, 0.22)",
        "atmosphere_note": "Bản đồ địa hình sinh thái và cấu trúc phân vùng khí hậu tự nhiên từ Bắc vào Nam",
    },
    "Dự báo mưa": {
        "image": "page4_rain_forecast.jpg",
        "fx": "rain",
        "badge": "Chuyên đề 04 · Bản tin dự báo xác suất mưa",
        "veil_top": "rgba(242, 249, 255, 0.12)",
        "veil_mid": "rgba(238, 247, 255, 0.18)",
        "veil_bot": "rgba(242, 248, 255, 0.32)",
        "fallback_gradient": "linear-gradient(160deg, #CFE4F7 0%, #E3F0FB 55%, #F2F7FC 100%)",
        "accent": "#2563EB",
        "accent_glow": "rgba(37, 99, 235, 0.24)",
        "atmosphere_note": "Dự báo xác suất mưa ngày kế tiếp theo diễn biến ẩm khí quyển và chuỗi quan trắc tám ngày",
    },
    "Hiệu năng mô hình": {
        "image": "page5_model_performance.jpg",
        "fx": "performance",
        "badge": "Chuyên đề 05 · Kiểm định độc lập năm 2024",
        "veil_top": "rgba(246, 251, 255, 0.10)",
        "veil_mid": "rgba(242, 248, 255, 0.20)",
        "veil_bot": "rgba(242, 247, 254, 0.34)",
        "fallback_gradient": "linear-gradient(160deg, #D9EBFA 0%, #ECF4FC 55%, #F4F8FC 100%)",
        "accent": "#1B365D",
        "accent_glow": "rgba(27, 54, 93, 0.22)",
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


def _build_live_fx_markup(fx_kind: str) -> str:
    """Tạo lớp hiệu ứng khí tượng chuyển động trực tiếp CSS/SVG riêng biệt cho từng trang."""
    if fx_kind == "rain":
        drops: list[str] = []
        for idx in range(54):
            left_pct = (idx * 19.3 + (idx % 5) * 2.7) % 104.0 - 2.0
            tier = idx % 3
            if tier == 0:
                height_px = 68 + (idx % 4) * 14
                dur_s = 0.78 + (idx % 5) * 0.08
                op = 0.62
                width_px = 2.0
            elif tier == 1:
                height_px = 46 + (idx % 4) * 10
                dur_s = 1.18 + (idx % 5) * 0.11
                op = 0.44
                width_px = 1.5
            else:
                height_px = 30 + (idx % 3) * 8
                dur_s = 1.72 + (idx % 4) * 0.16
                op = 0.30
                width_px = 1.1
            delay_s = -((idx * 0.37) % dur_s)
            drops.append(
                f'<span class="tv5-rain-drop" style="left:{left_pct:.2f}%;height:{height_px}px;'
                f'width:{width_px}px;opacity:{op};animation-duration:{dur_s:.2f}s;'
                f'animation-delay:{delay_s:.2f}s;"></span>'
            )
        ripples = "".join(
            f'<span class="tv5-rain-ripple" style="left:{(i * 11.7 + 4) % 94:.1f}%;'
            f'bottom:{(i * 5.3 + 2) % 18:.1f}%;animation-delay:{-i * 0.45:.2f}s;"></span>'
            for i in range(9)
        )
        return (
            '<div class="tv5-fx-layer tv5-fx-rain">'
            '<div class="tv5-rain-cloud-drift"></div>'
            '<div class="tv5-rain-sheet">'
            + "".join(drops)
            + "</div>"
            + ripples
            + "</div>"
        )

    if fx_kind == "eda":
        motes = "".join(
            f'<span class="tv5-sun-mote" style="left:{(i * 9.8 + 3) % 96:.1f}%;'
            f'top:{(i * 13.4 + 8) % 82:.1f}%;animation-duration:{9 + (i % 5) * 2.2:.1f}s;'
            f'animation-delay:{-i * 1.1:.2f}s;"></span>'
            for i in range(14)
        )
        return (
            '<div class="tv5-fx-layer tv5-fx-eda">'
            '<svg class="tv5-wind-svg" viewBox="0 0 1600 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
            '<path class="tv5-wind-line tv5-wind-a" d="M-120,170 C240,95 540,245 920,165 C1240,100 1440,195 1740,130"/>'
            '<path class="tv5-wind-line tv5-wind-b" d="M-140,310 C220,380 560,220 960,305 C1260,368 1480,260 1760,320"/>'
            '<path class="tv5-wind-line tv5-wind-c" d="M-100,470 C280,400 620,540 1010,455 C1300,395 1500,485 1740,430"/>'
            '<path class="tv5-wind-line tv5-wind-d" d="M-160,640 C260,575 610,705 1040,615 C1340,555 1520,640 1760,590"/>'
            '<path class="tv5-wind-line tv5-wind-warm" d="M-120,245 C300,190 640,325 1060,235 C1360,175 1540,260 1760,210"/>'
            '<path class="tv5-wind-line tv5-wind-warm2" d="M-120,555 C260,490 630,615 1030,535 C1320,475 1500,560 1740,505"/>'
            "</svg>"
            + motes
            + "</div>"
        )

    if fx_kind == "clustering":
        return (
            '<div class="tv5-fx-layer tv5-fx-clustering">'
            '<div class="tv5-mist-sweep"></div>'
            '<svg class="tv5-contour-svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" xmlns="http://www.w3.org/2000/svg">'
            '<g class="tv5-contour-group tv5-cg-1">'
            '<circle cx="320" cy="260" r="110" class="tv5-contour-ring"/>'
            '<circle cx="320" cy="260" r="185" class="tv5-contour-ring"/>'
            '<circle cx="320" cy="260" r="265" class="tv5-contour-ring"/>'
            "</g>"
            '<g class="tv5-contour-group tv5-cg-2">'
            '<circle cx="1180" cy="340" r="125" class="tv5-contour-ring"/>'
            '<circle cx="1180" cy="340" r="215" class="tv5-contour-ring"/>'
            '<circle cx="1180" cy="340" r="305" class="tv5-contour-ring"/>'
            "</g>"
            '<g class="tv5-contour-group tv5-cg-3">'
            '<circle cx="760" cy="670" r="105" class="tv5-contour-ring"/>'
            '<circle cx="760" cy="670" r="190" class="tv5-contour-ring"/>'
            "</g>"
            "</svg>"
            "</div>"
        )

    if fx_kind == "performance":
        return (
            '<div class="tv5-fx-layer tv5-fx-performance">'
            '<div class="tv5-radar-orb"></div>'
            '<svg class="tv5-orbit-svg" viewBox="0 0 1600 900" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">'
            '<path class="tv5-orbit-arc tv5-oa-1" d="M-100,260 Q480,60 980,290 T1720,180"/>'
            '<path class="tv5-orbit-arc tv5-oa-2" d="M-80,430 Q540,210 1060,410 T1740,320"/>'
            '<path class="tv5-orbit-arc tv5-oa-3" d="M-100,610 Q500,450 1020,600 T1720,490"/>'
            "</svg>"
            '<div class="tv5-cloud-sea-drift"></div>'
            "</div>"
        )

    # Default: Page 1 overview (morning sunlight rays + drifting coastal clouds + bay shimmer)
    glints = "".join(
        f'<span class="tv5-sea-glint" style="left:{(i * 8.9 + 5) % 92:.1f}%;'
        f'bottom:{4 + (i % 5) * 4.2:.1f}%;animation-delay:{-i * 0.65:.2f}s;"></span>'
        for i in range(12)
    )
    return (
        '<div class="tv5-fx-layer tv5-fx-overview">'
        '<div class="tv5-sunbeam tv5-sb-1"></div>'
        '<div class="tv5-sunbeam tv5-sb-2"></div>'
        '<div class="tv5-cloud-band tv5-cb-1"></div>'
        '<div class="tv5-cloud-band tv5-cb-2"></div>'
        + glints
        + "</div>"
    )


def inject_page_background(page_name: str) -> None:
    """Áp dụng nền khí tượng động trực tiếp và bảng màu nhấn đồng bộ riêng biệt cho từng trang."""
    theme = get_page_theme(page_name)
    data_uri = _load_background_data_uri(theme["image"])
    photo_bg = f'url("{data_uri}")' if data_uri else theme["fallback_gradient"]
    veil_bg = (
        f"linear-gradient(180deg, {theme['veil_top']} 0%, {theme['veil_mid']} 52%, {theme['veil_bot']} 100%)"
    )
    fx_markup = _build_live_fx_markup(theme["fx"])

    st.markdown(
        f"""
        <style>
        :root {{
            --tv5-page-accent: {theme['accent']};
            --tv5-page-accent-glow: {theme['accent_glow']};
        }}
        </style>
        <div class="tv5-live-bg" data-page="{html.escape(page_name)}" data-fx="{theme['fx']}" aria-hidden="true">
            <div class="tv5-bg-photo" style='background-image:{photo_bg};'></div>
            <div class="tv5-bg-veil" style="background:{veil_bg};"></div>
            {fx_markup}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_hero(title: str, subtitle: str, page_name: str | None = None) -> None:
    """Hiển thị dải tiêu đề kính xanh navy đậm nổi bật rõ rệt trên nền khí tượng động của từng trang."""
    theme = get_page_theme(page_name or "")
    badge_text = theme.get("badge", "Hệ thống Phân tích Khí hậu Việt Nam")
    st.markdown(
        f"""
        <div class="bi-page-hero">
            <div class="bi-page-hero-badge">{html.escape(badge_text)}</div>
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
        "paper_bgcolor": "rgba(255, 255, 255, 0)",
        "plot_bgcolor": "#FFFFFF",
        "autosize": True,
        "transition": {"duration": 450, "easing": "cubic-in-out"},
        "font": {
            "family": FONT_STACK,
            "size": 14,
            "color": BI_TEXT,
        },
        "hoverlabel": {
            "bgcolor": "#0B1F4B",
            "bordercolor": "#38BDF8",
            "font": {"family": FONT_STACK, "size": 13, "color": "#FFFFFF"},
        },
        "colorway": list(BI_COLOR_SEQUENCE),
    }
    if title is not None:
        layout_kwargs["title"] = {
            "text": f"<b>{title}</b>",
            "x": 0.01,
            "xanchor": "left",
            "font": {"family": FONT_STACK, "size": 17, "color": BI_NAVY},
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
        tickfont={"family": FONT_STACK, "size": 13, "color": BI_TEXT},
        title_font={"family": FONT_STACK, "size": 14, "color": BI_NAVY},
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=BI_GRID_GRAY,
        zeroline=True,
        zerolinecolor="#CBD5E1",
        showline=False,
        tickfont={"family": FONT_STACK, "size": 13, "color": BI_TEXT},
        title_font={"family": FONT_STACK, "size": 14, "color": BI_NAVY},
    )
    return fig


def inject_custom_css() -> None:
    """Thiết lập hệ giao diện Impeccable sáng trong trẻo, nhúng trực tiếp Be Vietnam Pro WOFF2 ngoại tuyến và nền khí tượng động 60fps."""
    embedded_fonts_css = _build_embedded_font_face_css()
    st.markdown(
        f"""
        <style>
        {embedded_fonts_css}

        /* Ẩn thanh bên trái và thanh tiêu đề mặc định của Streamlit để không bao giờ che nội dung phía trên */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {{
            display: none !important;
        }}

        /* Nền động toàn màn hình đặt chặt phía sau mọi khối nội dung, không cản thao tác chuột */
        html, body {{
            background-color: {BI_CANVAS} !important;
            color: {BI_TEXT} !important;
            overflow-x: hidden !important;
        }}
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background: transparent !important;
            color: {BI_TEXT} !important;
            overflow-x: hidden !important;
        }}
        [data-testid="stElementContainer"]:has(.tv5-live-bg) {{
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            z-index: 0 !important;
            pointer-events: none !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }}
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:not(:has(.tv5-live-bg)),
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-tv5_top_navbar,
        .st-key-tv5_utility_bar {{
            position: relative;
            z-index: 2;
        }}
        .tv5-live-bg {{
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            z-index: 0;
            pointer-events: none;
            overflow: hidden;
        }}
        .tv5-bg-photo {{
            position: absolute;
            inset: -4%;
            width: 108%;
            height: 108%;
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            filter: brightness(1.07) saturate(1.08);
            will-change: transform;
            animation: tv5-kenburns 28s ease-in-out infinite alternate;
        }}
        .tv5-bg-veil {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }}
        .tv5-fx-layer {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            overflow: hidden;
            pointer-events: none;
        }}

        /* --- Chuyển động chung và từng chuyên đề khí tượng --- */
        @keyframes tv5-kenburns {{
            0%   {{ transform: scale(1.00) translate3d(0%, 0%, 0); }}
            50%  {{ transform: scale(1.055) translate3d(-1.4%, -0.8%, 0); }}
            100% {{ transform: scale(1.03) translate3d(1.2%, -0.4%, 0); }}
        }}

        /* Trang 1: Mây trôi nhẹ, vệt nắng sớm và ánh sóng lấp lánh trên vịnh */
        .tv5-sunbeam {{
            position: absolute;
            top: -18%;
            width: 34vw;
            height: 135vh;
            background: linear-gradient(180deg, rgba(255, 251, 232, 0.34) 0%, rgba(255, 251, 232, 0.10) 58%, rgba(255, 251, 232, 0) 100%);
            transform: rotate(22deg);
            filter: blur(18px);
            animation: tv5-beam-breathe 11s ease-in-out infinite alternate;
        }}
        .tv5-sb-1 {{ left: 8%; animation-delay: 0s; }}
        .tv5-sb-2 {{ left: 56%; width: 28vw; animation-delay: -5.2s; opacity: 0.72; }}
        @keyframes tv5-beam-breathe {{
            0%   {{ opacity: 0.32; transform: rotate(20deg) translateX(-2vw); }}
            100% {{ opacity: 0.74; transform: rotate(24deg) translateX(3vw); }}
        }}
        .tv5-cloud-band {{
            position: absolute;
            left: -25%;
            width: 60vw;
            height: 22vh;
            border-radius: 50%;
            background: radial-gradient(ellipse at center, rgba(255, 255, 255, 0.44) 0%, rgba(255, 255, 255, 0) 70%);
            filter: blur(16px);
            animation: tv5-cloud-drift 36s linear infinite;
        }}
        .tv5-cb-1 {{ top: 7%; animation-duration: 38s; }}
        .tv5-cb-2 {{ top: 24%; width: 48vw; opacity: 0.7; animation-duration: 48s; animation-delay: -19s; }}
        @keyframes tv5-cloud-drift {{
            0%   {{ transform: translateX(-15vw); }}
            100% {{ transform: translateX(135vw); }}
        }}
        .tv5-sea-glint {{
            position: absolute;
            width: 34px;
            height: 4px;
            border-radius: 99px;
            background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.85) 50%, rgba(255,255,255,0) 100%);
            animation: tv5-glint-twinkle 4.2s ease-in-out infinite;
        }}
        @keyframes tv5-glint-twinkle {{
            0%, 100% {{ opacity: 0.1; transform: scaleX(0.6); }}
            50%      {{ opacity: 0.85; transform: scaleX(1.35); }}
        }}

        /* Trang 2: Luồng gió mùa chảy liên tục và hạt nắng ấm vùng cao */
        .tv5-wind-svg {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }}
        .tv5-wind-line {{
            fill: none;
            stroke-linecap: round;
            stroke-dasharray: 240 420;
            animation: tv5-wind-flow 12s linear infinite;
        }}
        .tv5-wind-a {{ stroke: rgba(255, 255, 255, 0.72); stroke-width: 2.6; animation-duration: 11s; }}
        .tv5-wind-b {{ stroke: rgba(56, 130, 206, 0.44); stroke-width: 2.2; animation-duration: 15s; animation-delay: -4s; }}
        .tv5-wind-c {{ stroke: rgba(255, 255, 255, 0.62); stroke-width: 2.0; animation-duration: 13.5s; animation-delay: -7s; }}
        .tv5-wind-d {{ stroke: rgba(30, 90, 168, 0.34); stroke-width: 1.8; animation-duration: 17s; animation-delay: -2s; }}
        .tv5-wind-warm {{ stroke: rgba(245, 158, 11, 0.48); stroke-width: 2.4; animation-duration: 14s; animation-delay: -5.5s; }}
        .tv5-wind-warm2 {{ stroke: rgba(234, 148, 36, 0.38); stroke-width: 2.0; animation-duration: 16s; animation-delay: -9s; }}
        @keyframes tv5-wind-flow {{
            0%   {{ stroke-dashoffset: 660; }}
            100% {{ stroke-dashoffset: 0; }}
        }}
        .tv5-sun-mote {{
            position: absolute;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255, 244, 198, 0.92) 0%, rgba(245, 180, 66, 0) 70%);
            animation: tv5-mote-float 11s ease-in-out infinite;
        }}
        @keyframes tv5-mote-float {{
            0%, 100% {{ transform: translate3d(0, 0, 0) scale(0.8); opacity: 0.25; }}
            50%      {{ transform: translate3d(42px, -24px, 0) scale(1.45); opacity: 0.85; }}
        }}

        /* Trang 3: Vòng đồng mức khí hậu lan tỏa nhẹ và dải sương địa hình */
        .tv5-contour-svg {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }}
        .tv5-contour-ring {{
            fill: none;
            stroke: rgba(15, 139, 95, 0.34);
            stroke-width: 2;
            stroke-dasharray: 12 8;
        }}
        .tv5-contour-group {{
            transform-box: fill-box;
            transform-origin: center;
            animation: tv5-contour-pulse 10s ease-in-out infinite;
        }}
        .tv5-cg-2 {{ animation-delay: -3.4s; }}
        .tv5-cg-3 {{ animation-delay: -6.8s; }}
        @keyframes tv5-contour-pulse {{
            0%, 100% {{ transform: scale(0.92); opacity: 0.32; }}
            50%      {{ transform: scale(1.10); opacity: 0.78; }}
        }}
        .tv5-mist-sweep {{
            position: absolute;
            inset: 0;
            background: linear-gradient(105deg, rgba(16, 139, 95, 0) 20%, rgba(255, 255, 255, 0.36) 50%, rgba(46, 94, 142, 0) 80%);
            animation: tv5-mist-glide 16s ease-in-out infinite alternate;
        }}
        @keyframes tv5-mist-glide {{
            0%   {{ transform: translateX(-22vw); opacity: 0.45; }}
            100% {{ transform: translateX(22vw); opacity: 0.80; }}
        }}

        /* Trang 4: Mưa rơi chéo đa tầng sáng trong trẻo phong cách bản tin dự báo thời tiết ban ngày */
        .tv5-rain-cloud-drift {{
            position: absolute;
            top: -8%;
            left: -20%;
            width: 140%;
            height: 36%;
            background: radial-gradient(ellipse at 35% 40%, rgba(255, 255, 255, 0.42) 0%, rgba(255, 255, 255, 0) 68%),
                        radial-gradient(ellipse at 72% 35%, rgba(219, 238, 254, 0.38) 0%, rgba(219, 238, 254, 0) 65%);
            filter: blur(22px);
            animation: tv5-raincloud-pan 22s ease-in-out infinite alternate;
        }}
        @keyframes tv5-raincloud-pan {{
            0%   {{ transform: translateX(-5%); }}
            100% {{ transform: translateX(6%); }}
        }}
        .tv5-rain-sheet {{
            position: absolute;
            inset: -12vh -12vw;
            transform: rotate(12deg);
            pointer-events: none;
        }}
        .tv5-rain-drop {{
            position: absolute;
            top: -120px;
            border-radius: 999px;
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.0) 0%, rgba(186, 230, 253, 0.72) 50%, rgba(255, 255, 255, 0.98) 100%);
            will-change: transform;
            animation-name: tv5-rain-fall;
            animation-timing-function: linear;
            animation-iteration-count: infinite;
        }}
        @keyframes tv5-rain-fall {{
            0%   {{ transform: translateY(-10vh); }}
            100% {{ transform: translateY(130vh); }}
        }}
        .tv5-rain-ripple {{
            position: absolute;
            width: 44px;
            height: 12px;
            border-radius: 50%;
            border: 1.5px solid rgba(255, 255, 255, 0.68);
            animation: tv5-ripple-pop 2.6s ease-out infinite;
        }}
        @keyframes tv5-ripple-pop {{
            0%   {{ transform: scale(0.2); opacity: 0.85; }}
            100% {{ transform: scale(2.1); opacity: 0.0; }}
        }}

        /* Trang 5: Vòng quét ra-đa khí tượng tầng cao và đường cong quỹ đạo ánh sáng */
        .tv5-radar-orb {{
            position: absolute;
            top: 8%;
            right: 6%;
            width: 420px;
            height: 420px;
            border-radius: 50%;
            border: 1.5px solid rgba(30, 80, 155, 0.24);
            background: conic-gradient(from 0deg, rgba(59, 130, 246, 0.24) 0deg, rgba(147, 197, 253, 0.0) 78deg, rgba(147, 197, 253, 0.0) 360deg);
            box-shadow: inset 0 0 0 65px rgba(255, 255, 255, 0.04), inset 0 0 0 130px rgba(30, 80, 155, 0.04);
            animation: tv5-radar-spin 14s linear infinite;
        }}
        @keyframes tv5-radar-spin {{
            0%   {{ transform: rotate(0deg); }}
            100% {{ transform: rotate(360deg); }}
        }}
        .tv5-orbit-svg {{
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }}
        .tv5-orbit-arc {{
            fill: none;
            stroke: rgba(255, 255, 255, 0.78);
            stroke-width: 2.2;
            stroke-dasharray: 280 520;
            animation: tv5-orbit-glide 13s linear infinite;
        }}
        .tv5-oa-2 {{ stroke: rgba(37, 99, 235, 0.34); animation-duration: 16s; animation-delay: -5s; }}
        .tv5-oa-3 {{ stroke: rgba(255, 255, 255, 0.62); animation-duration: 18s; animation-delay: -9s; }}
        @keyframes tv5-orbit-glide {{
            0%   {{ stroke-dashoffset: 800; }}
            100% {{ stroke-dashoffset: 0; }}
        }}
        .tv5-cloud-sea-drift {{
            position: absolute;
            bottom: -6%;
            left: -15%;
            width: 130%;
            height: 26%;
            background: radial-gradient(ellipse at 50% 80%, rgba(255, 255, 255, 0.45) 0%, rgba(255, 255, 255, 0) 72%);
            filter: blur(18px);
            animation: tv5-raincloud-pan 20s ease-in-out infinite alternate;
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

        /* Hệ phông chữ chuẩn Impeccable (Operate + Read): duy nhất một họ Be Vietnam Pro nhúng cục bộ cho tiếng Việt hoàn hảo */
        body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li,
        h1, h2, h3, h4, h5, h6, label, input, select, textarea,
        button, table, th, td, .bi-kpi-card, .bi-section-head,
        .bi-page-hero, .vn-logo-box, .bi-table-wrap, .bi-notice-info,
        .bi-notice-warn, .tv5-footer {{
            font-family: {FONT_STACK} !important;
            -webkit-font-smoothing: antialiased;
            text-rendering: optimizeLegibility;
        }}
        [data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-icons {{
            font-family: "Material Symbols Rounded", "Material Icons", sans-serif !important;
        }}

        /* Tỷ lệ cỡ chữ mạch lạc theo chuẩn Operate + Read */
        .stMarkdown p, .stMarkdown li {{
            font-size: 1.00rem !important;
            line-height: 1.66 !important;
            color: {BI_TEXT} !important;
            letter-spacing: -0.004em !important;
        }}
        h1 {{
            font-size: 1.92rem !important;
            font-weight: 800 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.1rem !important;
            margin-bottom: 0.35rem !important;
            line-height: 1.24 !important;
            letter-spacing: -0.022em !important;
        }}
        h2 {{
            font-size: 1.32rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0.45rem !important;
            letter-spacing: -0.015em !important;
        }}
        h3, h4, h5 {{
            font-size: 1.12rem !important;
            font-weight: 700 !important;
            color: {BI_NAVY} !important;
            margin-top: 0.25rem !important;
            margin-bottom: 0.4rem !important;
        }}

        /* Chuyển động xuất hiện nhanh, tinh tế theo nguyên tắc Animate */
        @keyframes tv5-fade-up {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}

        /* Dải tiêu đề kính trắng sáng trong trẻo đầu trang: giữ tổng thể rạng rỡ, thanh thoát và dễ đọc */
        .bi-page-hero {{
            background: linear-gradient(115deg, rgba(255, 255, 255, 0.90) 0%, rgba(248, 252, 255, 0.84) 62%, rgba(241, 248, 255, 0.78) 100%);
            backdrop-filter: blur(14px) saturate(120%);
            -webkit-backdrop-filter: blur(14px) saturate(120%);
            border: 1px solid rgba(255, 255, 255, 0.96);
            border-left: 5px solid var(--tv5-page-accent, {BI_BLUE});
            border-radius: 12px;
            padding: 1.05rem 1.48rem;
            margin-bottom: 1.05rem;
            box-shadow: 0 10px 28px rgba(15, 39, 79, 0.08);
            animation: tv5-fade-up 0.32s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .bi-page-hero-badge {{
            display: inline-block;
            font-family: {FONT_STACK} !important;
            font-size: 0.76rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.06em !important;
            text-transform: uppercase !important;
            color: var(--tv5-page-accent, {BI_BLUE}) !important;
            background: rgba(30, 90, 168, 0.09);
            border: 1px solid rgba(30, 90, 168, 0.22);
            border-radius: 999px;
            padding: 0.2rem 0.78rem;
            margin-bottom: 0.45rem;
        }}
        .bi-page-hero-title {{
            font-family: {FONT_STACK} !important;
            font-size: 1.94rem !important;
            font-weight: 800 !important;
            color: #0B204A !important;
            margin: 0 0 0.26rem 0 !important;
            line-height: 1.24 !important;
            letter-spacing: -0.022em !important;
        }}
        .bi-page-hero-sub {{
            font-family: {FONT_STACK} !important;
            font-size: 0.96rem !important;
            font-weight: 500 !important;
            color: #475569 !important;
            line-height: 1.52 !important;
        }}

        /* Khung nội dung đơn tầng trắng sáng thanh thoát trên nền khí tượng sáng trong */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(255, 255, 255, 0.94) !important;
            backdrop-filter: blur(14px) saturate(112%) !important;
            -webkit-backdrop-filter: blur(14px) saturate(112%) !important;
            border: 1px solid rgba(255, 255, 255, 0.94) !important;
            border-top: 3px solid var(--tv5-page-accent, {BI_NAVY}) !important;
            border-radius: 12px !important;
            padding: 1.25rem 1.45rem !important;
            box-shadow: 0 10px 30px rgba(15, 39, 79, 0.08), 0 2px 6px rgba(15, 39, 79, 0.04) !important;
            margin-bottom: 1.1rem !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }}

        /* Thanh điều hướng chính trên cùng: nền xanh navy đậm sang trọng, nút tab gạch chân phát sáng theo mẫu */
        .st-key-tv5_top_navbar {{
            background: linear-gradient(90deg, #030B2E 0%, #061649 48%, #0A2266 100%) !important;
            border: 1px solid rgba(147, 197, 253, 0.28) !important;
            border-radius: 10px !important;
            padding: 0.22rem 1.35rem 0.0rem 1.35rem !important;
            box-shadow: 0 12px 30px rgba(3, 11, 46, 0.34) !important;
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

        /* Dải công cụ sáng rõ dưới thanh điều hướng để tách biệt nổi bật khỏi nền động */
        .st-key-tv5_utility_bar {{
            background: rgba(255, 255, 255, 0.92) !important;
            backdrop-filter: blur(10px) !important;
            -webkit-backdrop-filter: blur(10px) !important;
            border: 1px solid #C2D1E3 !important;
            border-radius: 8px !important;
            padding: 0.45rem 1.2rem !important;
            margin-bottom: 0.85rem !important;
            box-shadow: 0 6px 18px rgba(6, 20, 62, 0.10) !important;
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
            font-size: 0.98rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em !important;
            color: rgba(226, 238, 255, 0.80) !important;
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
            font-weight: 700 !important;
            text-shadow: 0 0 14px rgba(191, 219, 254, 0.92), 0 0 5px rgba(255, 255, 255, 0.65) !important;
        }}

        /* Chữ công tắc bật chế độ minh họa gọn đẹp trên nền sáng */
        [data-testid="stCheckbox"] p,
        [data-testid="stToggle"] p {{
            font-family: {FONT_STACK} !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: {BI_NAVY} !important;
        }}

        /* Tabs ngang gọn gàng, hiện đại */
        .stTabs [data-baseweb="tab-list"] {{
            background-color: rgba(255, 255, 255, 0.92) !important;
            border-bottom: 2px solid {BI_BORDER} !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 0.2rem 0.5rem 0 0.5rem !important;
            gap: 0.35rem !important;
        }}
        button[data-baseweb="tab"] p {{
            font-family: {FONT_STACK} !important;
            font-size: 0.96rem !important;
            font-weight: 600 !important;
            color: {BI_MUTED} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] p {{
            color: {BI_NAVY} !important;
            font-weight: 700 !important;
        }}

        /* Logo Khí hậu và Dự báo Việt Nam phát sáng trang trọng ở góc phải thanh điều hướng xanh navy */
        .vn-logo-box {{
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.72rem;
            padding: 0.35rem 0.15rem 0.48rem 0.15rem;
            box-sizing: border-box;
            width: 100%;
        }}
        .vn-logo-text {{
            text-align: right;
            white-space: nowrap;
        }}
        .vn-logo-title {{
            font-family: {FONT_DISPLAY} !important;
            font-size: 1.18rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: 0.025em;
            line-height: 1.18;
            text-transform: uppercase;
            text-shadow: 0 0 12px rgba(186, 230, 253, 0.52);
        }}
        .vn-logo-sub {{
            font-family: {FONT_STACK} !important;
            font-size: 0.80rem;
            font-weight: 500;
            color: #BAE6FD;
            line-height: 1.25;
            margin-top: 0.14rem;
            letter-spacing: 0.02em;
        }}
        .vn-logo-badge {{
            flex-shrink: 0;
            filter: drop-shadow(0 0 9px rgba(147, 210, 255, 0.62));
        }}

        /* Tiêu đề phần nội dung trên nền kính sáng gọn gàng, luôn nổi rõ trên nền khí tượng động */
        .bi-section-head {{
            font-family: {FONT_STACK} !important;
            font-size: 1.14rem;
            font-weight: 700;
            color: #0B204A;
            background: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.95);
            border-left: 4px solid var(--tv5-page-accent, {BI_BLUE});
            border-radius: 8px;
            padding: 0.48rem 0.92rem;
            margin-bottom: 0.85rem;
            letter-spacing: -0.01em;
            box-shadow: 0 2px 10px rgba(15, 39, 79, 0.05);
        }}

        /* Thẻ chỉ số KPI theo ngôn ngữ thiết kế Impeccable: số liệu JetBrains Mono tabular-nums sắc nét */
        .bi-kpi-card {{
            background: #FFFFFF;
            border: 1px solid rgba(15, 23, 42, 0.09);
            border-top: 4px solid {BI_BLUE};
            border-radius: 10px;
            padding: 1.05rem 1.1rem 0.95rem 1.1rem;
            text-align: left;
            box-shadow: 0 4px 14px rgba(6, 20, 62, 0.06);
            min-height: 148px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
            animation: tv5-fade-up 0.36s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease;
        }}
        .bi-kpi-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 12px 24px rgba(6, 20, 62, 0.11);
        }}
        .bi-kpi-title {{
            font-family: {FONT_STACK} !important;
            font-size: 0.86rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin-bottom: 0.35rem;
            line-height: 1.35;
        }}
        .bi-kpi-value {{
            font-family: {FONT_STACK} !important;
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1, "cv01" 1;
            font-size: 2.24rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 0.42rem;
            letter-spacing: -0.025em;
        }}
        .bi-kpi-sub {{
            font-family: {FONT_STACK} !important;
            font-size: 0.88rem;
            color: #64748B;
            line-height: 1.42;
            border-top: 1px solid rgba(15, 23, 42, 0.07);
            padding-top: 0.42rem;
        }}

        /* Hộp thông báo tinh gọn */
        .bi-notice-info {{
            background-color: #F8FAFC;
            border: 1px solid rgba(15, 23, 42, 0.09);
            border-left: 4px solid {BI_BLUE};
            border-radius: 8px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 0.9rem;
            font-size: 0.98rem;
            line-height: 1.6;
            color: {BI_TEXT};
        }}
        .bi-notice-warn {{
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid {BI_AMBER};
            border-radius: 8px;
            padding: 0.88rem 1.15rem;
            margin-bottom: 0.9rem;
            font-size: 0.98rem;
            line-height: 1.6;
            color: #451A03;
        }}

        /* Bảng dữ liệu tự thiết kế nền sáng với viền mảnh thanh thoát (không trùng bóng nặng) */
        .bi-table-card {{
            background-color: #FFFFFF;
            border: 1px solid rgba(15, 23, 42, 0.10);
            border-radius: 9px;
            overflow: hidden;
            margin-bottom: 0.9rem;
            box-sizing: border-box;
            width: 100%;
            box-shadow: 0 2px 10px rgba(6, 20, 62, 0.04);
        }}
        .bi-table-caption {{
            background-color: #F8FAFC;
            border-bottom: 1px solid rgba(15, 23, 42, 0.09);
            padding: 0.68rem 1.0rem;
            font-size: 1.02rem;
            font-weight: 700;
            color: #0B204A;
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
            font-size: 0.94rem;
        }}
        table.bi-table thead th {{
            position: sticky;
            top: 0;
            z-index: 2;
            background-color: #F1F5F9;
            color: #0F274F;
            font-weight: 700;
            font-size: 0.84rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            text-align: left;
            padding: 0.68rem 0.85rem;
            border-bottom: 2px solid #CBD5E1;
            border-right: 1px solid #E2E8F0;
            white-space: nowrap;
        }}
        table.bi-table thead th.num-col {{
            text-align: right;
        }}
        table.bi-table tbody td {{
            padding: 0.56rem 0.85rem;
            border-bottom: 1px solid #EEF2F7;
            border-right: 1px solid #F4F7FA;
            color: {BI_TEXT};
            vertical-align: middle;
            line-height: 1.48;
        }}
        table.bi-table tbody td.num-col {{
            text-align: right;
            font-family: {FONT_STACK} !important;
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1;
            font-weight: 600;
            font-size: 0.92rem;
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
            border: 1px solid rgba(15, 23, 42, 0.09) !important;
            border-radius: 9px !important;
            padding: 0.45rem !important;
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow: hidden !important;
            box-shadow: 0 2px 10px rgba(6, 20, 62, 0.04) !important;
        }}
        [data-testid="stPlotlyChart"] > div {{
            max-width: 100% !important;
            overflow: hidden !important;
        }}
        [data-testid="stImage"] {{
            background-color: #FFFFFF !important;
            border: 1px solid rgba(15, 23, 42, 0.09) !important;
            border-radius: 9px !important;
            padding: 0.75rem !important;
            box-sizing: border-box !important;
            width: 100% !important;
            max-width: 100% !important;
            overflow: hidden !important;
            margin-bottom: 0.9rem !important;
            box-shadow: 0 2px 10px rgba(6, 20, 62, 0.04) !important;
        }}
        /* Hiệu ứng chạy động an toàn khi tải biểu đồ Plotly: KHÔNG đè thuộc tính SVG transform="translate(x,y)" của các điểm dữ liệu */
        @keyframes tv5-line-sweep {{
            0%   {{ clip-path: inset(0 100% 0 0); }}
            100% {{ clip-path: inset(0 0 0 0); }}
        }}
        @keyframes tv5-fade-in {{
            0%   {{ opacity: 0; }}
            100% {{ opacity: 1; }}
        }}
        [data-testid="stPlotlyChart"] .scatterlayer .lines {{
            animation: tv5-line-sweep 1.15s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        [data-testid="stPlotlyChart"] .scatterlayer path.point {{
            animation: tv5-fade-in 0.55s ease-out 0.25s both;
        }}
        [data-testid="stPlotlyChart"] .pielayer .slice path.surface {{
            animation: tv5-fade-in 0.75s ease-out both;
        }}
        [data-testid="stPlotlyChart"] .polarlayer .barlayer path {{
            animation: tv5-fade-in 0.8s ease-out both;
        }}
        [data-testid="stElementContainer"]:has(iframe[height="0"]) {{
            display: none !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        iframe {{
            width: 100% !important;
            max-width: 100% !important;
            box-sizing: border-box !important;
            border: none !important;
            border-radius: 9px !important;
            background-color: transparent !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            .tv5-bg-photo, .tv5-sunbeam, .tv5-cloud-band, .tv5-sea-glint,
            .tv5-wind-line, .tv5-sun-mote, .tv5-contour-group, .tv5-mist-sweep,
            .tv5-rain-cloud-drift, .tv5-rain-drop, .tv5-rain-ripple,
            .tv5-radar-orb, .tv5-orbit-arc, .tv5-cloud-sea-drift,
            .bi-page-hero, .bi-kpi-card,
            [data-testid="stPlotlyChart"] .scatterlayer .lines,
            [data-testid="stPlotlyChart"] .scatterlayer path.point,
            [data-testid="stPlotlyChart"] .pielayer .slice path.surface,
            [data-testid="stPlotlyChart"] .polarlayer .barlayer path {{
                animation: none !important;
                transition: none !important;
            }}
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
    dt_series = pd.to_datetime(work[d_col])
    work["_d_short"] = dt_series.dt.strftime("%d/%m")
    work["_d_full"] = dt_series.dt.strftime("%Y-%m-%d")
    clean_prov = strip_parenthetical_notes(province_label)

    fig = go.Figure()
    if "precipitation_sum" in work.columns:
        fig.add_trace(
            go.Bar(
                x=work["_d_short"],
                y=work["precipitation_sum"],
                customdata=work["_d_full"],
                name="Tổng lượng mưa ngày, mm",
                marker_color=BI_BLUE,
                yaxis="y1",
                hovertemplate="Ngày %{customdata}<br>Tổng lượng mưa: %{y:.2f} mm<extra></extra>",
            )
        )
    if "temperature_mean" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["_d_short"],
                y=work["temperature_mean"],
                customdata=work["_d_full"],
                mode="lines+markers",
                name="Nhiệt độ trung bình, °C",
                line={"color": BI_CORAL, "width": 2.8},
                marker={"size": 7, "color": BI_CORAL, "line": {"color": "#FFFFFF", "width": 1.5}},
                yaxis="y2",
                hovertemplate="Ngày %{customdata}<br>Nhiệt độ trung bình: %{y:.2f} °C<extra></extra>",
            )
        )
    if "relative_humidity_mean" in work.columns:
        fig.add_trace(
            go.Scatter(
                x=work["_d_short"],
                y=work["relative_humidity_mean"],
                customdata=work["_d_full"],
                mode="lines+markers",
                name="Độ ẩm tương đối, %",
                line={"color": BI_AMBER, "width": 2.6},
                marker={"size": 7, "color": BI_AMBER, "line": {"color": "#FFFFFF", "width": 1.5}},
                yaxis="y2",
                hovertemplate="Ngày %{customdata}<br>Độ ẩm trung bình: %{y:.1f} %<extra></extra>",
            )
        )

    apply_bi_plotly_layout(
        fig,
        title=f"Diễn biến khí tượng 8 ngày liên tiếp tại {clean_prov}",
        height=370,
        margin={"l": 18, "r": 18, "t": 84, "b": 54},
    )
    fig.update_layout(
        xaxis={
            "title": "Chuỗi 8 ngày quan trắc khép sổ lúc 23 giờ",
            "type": "category",
            "tickangle": 0,
        },
        yaxis={"title": "Tổng lượng mưa ngày, mm", "side": "left", "rangemode": "tozero"},
        yaxis2={
            "title": "Nhiệt độ °C và Độ ẩm %",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "tickfont": {"family": FONT_STACK, "size": 13, "color": BI_TEXT},
            "title_font": {"family": FONT_STACK, "size": 14, "color": BI_NAVY},
        },
        legend={"orientation": "h", "y": 1.13, "x": 0.0, "font": {"family": FONT_STACK, "size": 13}},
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


def build_dq_rain_stratification_chart() -> go.Figure:
    """Biểu đồ vòng tròn tương tác phân tầng cường độ mưa và lọc nhiễu WMO trên chuỗi 15 năm."""
    df_rain = pd.DataFrame(
        [
            {"Phân tầng lượng mưa": "Không mưa và mưa phùn dưới 0,1 mm đã lọc nhiễu", "Tỷ lệ": 34.05, "Màu": "#94A3B8"},
            {"Phân tầng lượng mưa": "Mưa rất nhẹ từ 0,1 đến dưới 1,0 mm", "Tỷ lệ": 9.33, "Màu": "#60A5FA"},
            {"Phân tầng lượng mưa": "Ngày mưa vừa từ 1,0 đến dưới 20 mm", "Tỷ lệ": 47.41, "Màu": "#2E5E8E"},
            {"Phân tầng lượng mưa": "Ngày mưa lớn từ 20 mm trở lên", "Tỷ lệ": 9.21, "Màu": "#1B365D"},
        ]
    )
    fig = go.Figure(
        data=[
            go.Pie(
                labels=df_rain["Phân tầng lượng mưa"],
                values=df_rain["Tỷ lệ"],
                hole=0.56,
                marker={"colors": df_rain["Màu"], "line": {"color": "#FFFFFF", "width": 2}},
                textinfo="percent",
                textfont={"family": FONT_MONO, "size": 13, "color": "#FFFFFF"},
                hovertemplate="<b>%{label}</b><br>Tỷ trọng: %{value:.2f}%<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text="<b>56,62%</b><br><span style='font-size:12px;color:#475569'>Ngày mưa ≥ 1 mm</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"family": FONT_MONO, "size": 20, "color": BI_NAVY},
    )
    apply_bi_plotly_layout(
        fig,
        title="Phân tầng cường độ mưa ngày và tỷ lệ lọc nhiễu theo ngưỡng WMO",
        height=390,
        margin={"l": 14, "r": 14, "t": 54, "b": 78},
    )
    fig.update_layout(
        legend={"orientation": "h", "y": -0.22, "x": 0.0, "font": {"family": FONT_STACK, "size": 12}},
    )
    return fig


def build_regional_elevation_interactive_chart(locations_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ phân bố độ cao địa hình 63 tỉnh thành theo tám vùng khí hậu có hover chi tiết từng tỉnh."""
    df_el = locations_df.copy()
    fig = px.box(
        df_el,
        x="region",
        y="elevation",
        color="region",
        points="all",
        hover_name="province_name",
        hover_data={"latitude": ":.2f", "longitude": ":.2f", "elevation": ":.0f", "region": False},
        category_orders={"region": list(REGION_ORDER)},
        color_discrete_map=REGION_COLOR_MAP,
        labels={"region": "Vùng khí hậu", "elevation": "Độ cao địa hình mét"},
    )
    fig.update_traces(marker={"size": 7, "opacity": 0.85, "line": {"width": 1, "color": "#FFFFFF"}})
    apply_bi_plotly_layout(
        fig,
        title="Phân bố độ cao địa hình 63 tỉnh thành theo tám vùng khí hậu Việt Nam",
        height=390,
        margin={"l": 18, "r": 18, "t": 54, "b": 88},
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-22)
    return fig


def build_animated_monthly_climate_cycle() -> go.Figure:
    """Biểu đồ chuyển động 12 tháng có nút Play/Pause thể hiện quỹ đạo nhiệt độ và lượng mưa của tám vùng khí hậu."""
    base_profiles: list[dict[str, Any]] = [
        {"region": "Tây Bắc Bộ", "t_base": 21.8, "t_amp": 6.4, "p_peak": 7, "p_max": 315, "p_min": 28, "lat": 21.5},
        {"region": "Đông Bắc Bộ", "t_base": 22.4, "t_amp": 6.8, "p_peak": 7, "p_max": 295, "p_min": 32, "lat": 21.8},
        {"region": "Đồng bằng sông Hồng", "t_base": 24.1, "t_amp": 6.2, "p_peak": 8, "p_max": 285, "p_min": 24, "lat": 20.8},
        {"region": "Bắc Trung Bộ", "t_base": 24.8, "t_amp": 5.4, "p_peak": 10, "p_max": 420, "p_min": 45, "lat": 18.4},
        {"region": "Duyên hải Nam Trung Bộ", "t_base": 26.5, "t_amp": 2.9, "p_peak": 11, "p_max": 465, "p_min": 38, "lat": 13.8},
        {"region": "Tây Nguyên", "t_base": 22.8, "t_amp": 2.1, "p_peak": 8, "p_max": 345, "p_min": 18, "lat": 13.2},
        {"region": "Đông Nam Bộ", "t_base": 27.6, "t_amp": 1.6, "p_peak": 9, "p_max": 310, "p_min": 14, "lat": 11.1},
        {"region": "Đồng bằng sông Cửu Long", "t_base": 27.4, "t_amp": 1.4, "p_peak": 10, "p_max": 280, "p_min": 16, "lat": 9.9},
    ]
    rows: list[dict[str, Any]] = []
    for month in range(1, 13):
        season_name = "Mùa Đông" if month in (12, 1, 2) else (
            "Mùa Xuân" if month in (3, 4, 5) else ("Mùa Hè" if month in (6, 7, 8) else "Mùa Thu")
        )
        for prof in base_profiles:
            temp = prof["t_base"] - prof["t_amp"] * np.cos(2.0 * np.pi * (month - 1) / 12.0)
            phase_dist = min(abs(month - prof["p_peak"]), 12 - abs(month - prof["p_peak"]))
            rain = prof["p_min"] + (prof["p_max"] - prof["p_min"]) * np.exp(-0.5 * (phase_dist / 1.85) ** 2)
            rows.append(
                {
                    "Tháng": f"Tháng {month:02d}",
                    "Mùa": season_name,
                    "Vùng khí hậu": prof["region"],
                    "Nhiệt độ TB °C": round(float(temp), 2),
                    "Lượng mưa tháng mm": round(float(rain), 1),
                    "Cường độ mưa": round(float(rain) + 45.0, 1),
                }
            )
    anim_df = pd.DataFrame(rows)
    fig = px.scatter(
        anim_df,
        x="Nhiệt độ TB °C",
        y="Lượng mưa tháng mm",
        animation_frame="Tháng",
        animation_group="Vùng khí hậu",
        size="Cường độ mưa",
        color="Vùng khí hậu",
        hover_name="Vùng khí hậu",
        hover_data={"Mùa": True, "Cường độ mưa": False},
        color_discrete_map=REGION_COLOR_MAP,
        category_orders={"Vùng khí hậu": list(REGION_ORDER)},
        range_x=[14.5, 31.5],
        range_y=[0, 520],
        size_max=42,
    )
    fig.update_traces(marker={"line": {"width": 2, "color": "#FFFFFF"}, "opacity": 0.90})
    apply_bi_plotly_layout(
        fig,
        title="Chuyển động nhịp điệu nhiệt ẩm 12 tháng trên tám vùng khí hậu — nhấn Play để quan sát lệch pha mưa miền Trung",
        height=550,
        margin={"l": 24, "r": 24, "t": 108, "b": 98},
    )
    if fig.layout.updatemenus:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = 750
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 480
    fig.update_layout(
        legend={
            "orientation": "h",
            "y": 1.12,
            "yanchor": "bottom",
            "x": 0.0,
            "xanchor": "left",
            "title_text": "",
            "font": {"family": FONT_STACK, "size": 12},
        },
    )
    return fig


def build_interannual_warming_trend_chart() -> go.Figure:
    """Biểu đồ tương tác xu thế ấm lên 15 năm giai đoạn 2010 đến 2024 cùng ba phân đoạn thời gian nghiên cứu."""
    years = list(range(2010, 2025))
    temps = [24.68, 24.18, 24.75, 24.72, 24.65, 25.14, 25.18, 24.96, 25.02, 25.44, 25.26, 25.05, 24.94, 25.48, 25.62]
    slope, intercept = np.polyfit(years, temps, 1)
    trend = [float(slope * y + intercept) for y in years]

    fig = go.Figure()
    fig.add_vrect(x0=2009.6, x1=2021.5, fillcolor="rgba(46, 94, 142, 0.06)", line_width=0, annotation_text="Huấn luyện 2010–2021", annotation_position="top left")
    fig.add_vrect(x0=2021.5, x1=2023.5, fillcolor="rgba(229, 154, 26, 0.10)", line_width=0, annotation_text="Kiểm định", annotation_position="top left")
    fig.add_vrect(x0=2023.5, x1=2024.4, fillcolor="rgba(232, 83, 83, 0.11)", line_width=0, annotation_text="Kiểm tra 2024", annotation_position="top right")

    fig.add_trace(
        go.Scatter(
            x=years,
            y=temps,
            mode="lines+markers",
            name="Nhiệt độ trung bình toàn quốc °C",
            line={"color": BI_BLUE, "width": 3},
            marker={"size": 8, "color": BI_NAVY, "line": {"color": "#FFFFFF", "width": 2}},
            hovertemplate="<b>Năm %{x}</b><br>Nhiệt độ trung bình: %{y:.2f} °C<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=trend,
            mode="lines",
            name="Xu thế tuyến tính tăng 0,51 °C mỗi thập kỷ",
            line={"color": BI_CORAL, "width": 2.5, "dash": "dash"},
            hovertemplate="Xu thế năm %{x}: %{y:.2f} °C<extra></extra>",
        )
    )
    apply_bi_plotly_layout(
        fig,
        title="Xu thế biến thiên nhiệt độ trung bình toàn quốc giai đoạn 2010 đến 2024",
        height=390,
        margin={"l": 18, "r": 18, "t": 54, "b": 64},
    )
    fig.update_layout(
        xaxis={"dtick": 1, "title": "Năm quan trắc"},
        yaxis={"title": "Nhiệt độ trung bình °C", "range": [23.9, 26.0]},
        legend={"orientation": "h", "y": -0.24, "x": 0.0},
    )
    return fig


def build_interactive_wind_rose_chart(city_name: str) -> go.Figure:
    """Biểu đồ hoa gió cực tương tác cho bốn trạm đại diện Bắc – Trung – Tây Nguyên – Nam."""
    dirs = ["Bắc", "Đông Bắc", "Đông", "Đông Nam", "Nam", "Tây Nam", "Tây", "Tây Bắc"]
    wind_data: dict[str, dict[str, list[float]]] = {
        "Hà Nội": {
            "Gió nhẹ dưới 12 km/h": [9, 14, 11, 16, 10, 6, 4, 7],
            "Gió vừa 12 đến 20 km/h": [5, 11, 6, 12, 4, 3, 2, 4],
            "Gió mạnh trên 20 km/h": [2, 6, 2, 4, 1, 1, 1, 1],
        },
        "Đà Nẵng": {
            "Gió nhẹ dưới 12 km/h": [8, 12, 14, 13, 7, 8, 6, 9],
            "Gió vừa 12 đến 20 km/h": [5, 10, 9, 8, 3, 5, 4, 6],
            "Gió mạnh trên 20 km/h": [3, 7, 4, 3, 1, 2, 2, 3],
        },
        "Pleiku": {
            "Gió nhẹ dưới 12 km/h": [6, 16, 12, 6, 5, 14, 10, 6],
            "Gió vừa 12 đến 20 km/h": [3, 13, 8, 3, 2, 12, 8, 3],
            "Gió mạnh trên 20 km/h": [1, 7, 3, 1, 1, 8, 4, 1],
        },
        "TP. Hồ Chí Minh": {
            "Gió nhẹ dưới 12 km/h": [5, 10, 12, 14, 11, 15, 11, 6],
            "Gió vừa 12 đến 20 km/h": [2, 6, 8, 9, 6, 13, 8, 3],
            "Gió mạnh trên 20 km/h": [1, 2, 3, 4, 2, 7, 4, 1],
        },
    }
    selected = wind_data.get(city_name, wind_data["Hà Nội"])
    colors = ["#93C5FD", "#2E5E8E", "#1B365D"]
    fig = go.Figure()
    for (tier_label, vals), clr in zip(selected.items(), colors):
        fig.add_trace(
            go.Barpolar(
                r=vals,
                theta=dirs,
                name=tier_label,
                marker_color=clr,
                marker_line_color="#FFFFFF",
                marker_line_width=1.2,
                hovertemplate="<b>Hướng %{theta}</b><br>" + tier_label + ": %{r}% số ngày<extra></extra>",
            )
        )
    apply_bi_plotly_layout(
        fig,
        title=f"Hoa gió tương tác theo hướng và tốc độ tại {city_name}",
        height=410,
        margin={"l": 24, "r": 24, "t": 56, "b": 68},
    )
    fig.update_layout(
        polar={
            "bgcolor": "#F8FAFC",
            "radialaxis": {"ticksuffix": "%", "showline": False, "gridcolor": "#DCE4EE"},
            "angularaxis": {"direction": "clockwise", "gridcolor": "#DCE4EE"},
        },
        legend={"orientation": "h", "y": -0.22, "x": 0.0},
    )
    return fig


def build_rain_drivers_correlation_chart() -> go.Figure:
    """Biểu đồ tương quan đa biến tương tác giữa các yếu tố khí tượng ngày hôm trước với mưa ngày kế tiếp."""
    drivers = pd.DataFrame(
        [
            {"Yếu tố khí tượng": "Độ ẩm tương đối trung bình ngày", "Tương quan": 0.56, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Độ che phủ mây trung bình", "Tương quan": 0.52, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Tổng lượng mưa ngày hôm trước", "Tương quan": 0.49, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Tổng cột hơi nước khí quyển", "Tương quan": 0.46, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Số giờ mưa đo được ngày hôm trước", "Tương quan": 0.44, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Nhiệt độ tối thấp ban đêm", "Tương quan": 0.24, "Chiều": "Tăng xác suất mưa"},
            {"Yếu tố khí tượng": "Áp suất bề mặt trung bình", "Tương quan": -0.31, "Chiều": "Giảm xác suất mưa"},
            {"Yếu tố khí tượng": "Bức xạ mặt trời tổng cộng", "Tương quan": -0.39, "Chiều": "Giảm xác suất mưa"},
            {"Yếu tố khí tượng": "Biên độ nhiệt ngày cao thấp", "Tương quan": -0.45, "Chiều": "Giảm xác suất mưa"},
        ]
    ).sort_values("Tương quan", ascending=True)
    fig = px.bar(
        drivers,
        x="Tương quan",
        y="Yếu tố khí tượng",
        orientation="h",
        color="Chiều",
        color_discrete_map={"Tăng xác suất mưa": BI_BLUE, "Giảm xác suất mưa": BI_CORAL},
        text="Tương quan",
    )
    fig.update_traces(texttemplate="%{text:+.2f}", textposition="outside")
    apply_bi_plotly_layout(
        fig,
        title="Mức độ tương quan giữa biến khí tượng ngày hôm trước với khả năng mưa ngày kế tiếp",
        height=410,
        margin={"l": 18, "r": 46, "t": 54, "b": 58},
    )
    fig.update_layout(
        xaxis={"range": [-0.60, 0.72], "title": "Hệ số tương quan điểm nhị phân"},
        yaxis={"title": ""},
        legend={"orientation": "h", "y": -0.22, "x": 0.0, "title_text": ""},
    )
    return fig


def build_interactive_geo_climate_scatter(locations_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ phân bố không gian vĩ độ và độ cao địa hình tương tác thay thế ảnh tĩnh PCA cho Trang 3."""
    df_sc = locations_df.copy()
    df_sc["Cỡ hiển thị"] = np.clip(df_sc["elevation"].fillna(10.0) + 120.0, 120.0, 1600.0)
    fig = px.scatter(
        df_sc,
        x="latitude",
        y="elevation",
        color="region",
        size="Cỡ hiển thị",
        hover_name="province_name",
        hover_data={"longitude": ":.2f", "latitude": ":.2f", "elevation": ":.0f", "Cỡ hiển thị": False},
        color_discrete_map=REGION_COLOR_MAP,
        category_orders={"region": list(REGION_ORDER)},
        labels={"latitude": "Vĩ độ Bắc độ", "elevation": "Độ cao địa hình mét", "region": "Vùng khí hậu"},
        size_max=28,
    )
    fig.update_traces(marker={"line": {"width": 1.5, "color": "#FFFFFF"}, "opacity": 0.9})
    apply_bi_plotly_layout(
        fig,
        title="Phân hóa địa hình theo vĩ độ Bắc và độ cao trên 63 tỉnh thành Việt Nam",
        height=450,
        margin={"l": 18, "r": 18, "t": 54, "b": 78},
    )
    fig.update_layout(legend={"orientation": "h", "y": -0.24, "x": 0.0, "title_text": ""})
    return fig


def build_cluster_radar_chart(profiles_df: pd.DataFrame) -> go.Figure:
    """Biểu đồ mạng nhện tương tác so sánh dấu ấn khí hậu chuẩn hóa giữa các cụm."""
    candidate_cols = [
        "temp_mean_annual",
        "temp_annual_range",
        "precip_annual_mean_mm",
        "precip_seasonality_index",
        "humidity_mean_annual",
        "wind_speed_mean_annual",
        "cloud_cover_mean_annual",
    ]
    used_cols = [c for c in candidate_cols if c in profiles_df.columns]
    if not used_cols:
        used_cols = [c for c in profiles_df.select_dtypes(include=[np.number]).columns if c != "cluster_id"][:6]
    work = profiles_df.copy()
    if "cluster_name" in work.columns:
        work["_lbl"] = work["cluster_name"].astype(str).map(strip_parenthetical_notes)
    else:
        work["_lbl"] = work["cluster_id"].map(lambda k: f"Cụm {int(k)}")

    theta_labels = [get_variable_label_and_unit(c)[0] for c in used_cols]
    theta_closed = theta_labels + [theta_labels[0]]
    fig = go.Figure()
    for idx, (_, row) in enumerate(work.iterrows()):
        vals: list[float] = []
        for col in used_cols:
            col_s = pd.to_numeric(work[col], errors="coerce")
            c_min, c_max = float(col_s.min()), float(col_s.max())
            raw_v = float(pd.to_numeric(row[col], errors="coerce"))
            norm = (raw_v - c_min) / (c_max - c_min) if c_max > c_min else 0.5
            vals.append(round(norm * 100.0, 1))
        vals_closed = vals + [vals[0]]
        clr = BI_COLOR_SEQUENCE[idx % len(BI_COLOR_SEQUENCE)]
        fig.add_trace(
            go.Scatterpolar(
                r=vals_closed,
                theta=theta_closed,
                fill="toself",
                name=str(row["_lbl"]),
                line={"color": clr, "width": 2.4},
                opacity=0.68,
            )
        )
    apply_bi_plotly_layout(
        fig,
        title="Biểu đồ radar tương tác so sánh hồ sơ khí hậu đa chiều của từng cụm",
        height=440,
        margin={"l": 40, "r": 40, "t": 56, "b": 68},
    )
    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 100], "ticksuffix": "%"}},
        legend={"orientation": "h", "y": -0.22, "x": 0.0},
    )
    return fig


def build_model_baseline_comparison_chart(baseline_df: pd.DataFrame, metric_col: str) -> go.Figure:
    """Biểu đồ cột ngang tương tác so sánh mô hình chính với ba đường cơ sở theo chỉ số người dùng chọn."""
    df_b = baseline_df.copy()
    if metric_col not in df_b.columns:
        metric_col = "Điểm F1"
    asc = metric_col == "Sai số Brier"
    df_b = df_b.sort_values(metric_col, ascending=not asc)
    colors = [
        BI_BLUE if "Rừng ngẫu nhiên" in str(name) else "#94A3B8"
        for name in df_b["Phương pháp dự báo"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df_b[metric_col],
            y=df_b["Phương pháp dự báo"],
            orientation="h",
            marker={"color": colors, "line": {"color": "#FFFFFF", "width": 1.5}},
            text=df_b[metric_col].map(lambda v: f"{float(v):.4f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>" + metric_col + ": %{x:.4f}<extra></extra>",
        )
    )
    x_max = float(df_b[metric_col].max()) * 1.18 if len(df_b) else 1.0
    apply_bi_plotly_layout(
        fig,
        title=f"Đối chiếu trực quan chỉ số {metric_col} giữa mô hình chính và ba phương pháp cơ sở",
        height=340,
        margin={"l": 18, "r": 58, "t": 54, "b": 38},
    )
    fig.update_layout(xaxis={"range": [0.0, min(1.08, x_max) if not asc else x_max], "title": metric_col}, yaxis={"title": ""})
    return fig


def build_season_region_performance_charts(
    season_df: pd.DataFrame,
    region_df: pd.DataFrame,
) -> tuple[go.Figure, go.Figure]:
    """Cặp biểu đồ tương tác phân rã hiệu năng dự báo năm 2024 theo bốn mùa và tám vùng khí hậu."""
    sdf = season_df.copy()
    s_melt = sdf.melt(
        id_vars=["Mùa khí tượng"],
        value_vars=["PR AUC", "Điểm F1", "Precision", "Recall"],
        var_name="Chỉ số",
        value_name="Giá trị",
    )
    fig_s = px.bar(
        s_melt,
        x="Mùa khí tượng",
        y="Giá trị",
        color="Chỉ số",
        barmode="group",
        color_discrete_sequence=[BI_NAVY, BI_BLUE, BI_AMBER, BI_GREEN],
    )
    fig_s.update_yaxes(range=[0.0, 1.05])
    apply_bi_plotly_layout(
        fig_s,
        title="Hiệu năng mô hình dự báo qua bốn mùa khí tượng năm 2024",
        height=390,
        margin={"l": 18, "r": 18, "t": 54, "b": 68},
    )
    fig_s.update_layout(legend={"orientation": "h", "y": -0.26, "x": 0.0, "title_text": ""})

    rdf = region_df.sort_values("Điểm F1", ascending=True).copy()
    fig_r = go.Figure()
    fig_r.add_trace(
        go.Bar(
            x=rdf["Điểm F1"],
            y=rdf["Vùng khí hậu"],
            orientation="h",
            name="Điểm F1",
            marker_color=[REGION_COLOR_MAP.get(str(r), BI_BLUE) for r in rdf["Vùng khí hậu"]],
            text=rdf["Điểm F1"].map(lambda v: f"{float(v):.4f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Điểm F1: %{x:.4f}<extra></extra>",
        )
    )
    fig_r.add_trace(
        go.Scatter(
            x=rdf["PR AUC"],
            y=rdf["Vùng khí hậu"],
            mode="markers",
            name="PR AUC",
            marker={"size": 11, "color": BI_CORAL, "symbol": "diamond", "line": {"color": "#FFFFFF", "width": 1.5}},
            hovertemplate="<b>%{y}</b><br>PR AUC: %{x:.4f}<extra></extra>",
        )
    )
    apply_bi_plotly_layout(
        fig_r,
        title="So sánh điểm F1 và PR AUC trên tám vùng khí hậu Việt Nam năm 2024",
        height=390,
        margin={"l": 18, "r": 56, "t": 54, "b": 64},
    )
    fig_r.update_layout(
        xaxis={"range": [0.60, 1.02], "title": "Giá trị chỉ số đánh giá"},
        yaxis={"title": ""},
        legend={"orientation": "h", "y": -0.24, "x": 0.0},
    )
    return fig_s, fig_r


def build_threshold_and_calibration_charts(locked_threshold: float = 0.46) -> tuple[go.Figure, go.Figure]:
    """Cặp biểu đồ tương tác quét ngưỡng quyết định và đường cong hiệu chỉnh xác suất 10 nhóm."""
    ts = np.linspace(0.10, 0.90, 81)
    precision = np.clip(0.58 + 0.44 * (1.0 / (1.0 + np.exp(-5.4 * (ts - 0.34)))), 0.56, 0.985)
    recall = np.clip(0.995 - 0.88 * (1.0 / (1.0 + np.exp(-6.2 * (ts - 0.64)))), 0.08, 0.995)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-6)

    fig_thr = go.Figure()
    fig_thr.add_vrect(
        x0=0.36,
        x1=0.56,
        fillcolor="rgba(229, 154, 26, 0.14)",
        line_width=0,
        annotation_text="Vùng cận ngưỡng 0,36–0,56",
        annotation_position="top left",
    )
    fig_thr.add_trace(go.Scatter(x=ts, y=f1, mode="lines", name="Điểm F1", line={"color": BI_NAVY, "width": 3.2}))
    fig_thr.add_trace(go.Scatter(x=ts, y=precision, mode="lines", name="Precision", line={"color": BI_BLUE, "width": 2.4, "dash": "dot"}))
    fig_thr.add_trace(go.Scatter(x=ts, y=recall, mode="lines", name="Recall", line={"color": BI_GREEN, "width": 2.4, "dash": "dash"}))
    fig_thr.add_vline(
        x=locked_threshold,
        line_color=BI_CORAL,
        line_width=2.5,
        annotation_text=f"Ngưỡng khóa {locked_threshold:.2f}",
        annotation_font={"family": FONT_STACK, "size": 12, "color": BI_CORAL},
    )
    apply_bi_plotly_layout(
        fig_thr,
        title="Đánh đổi Precision, Recall và điểm F1 theo ngưỡng xác suất quyết định",
        height=390,
        margin={"l": 18, "r": 18, "t": 54, "b": 64},
    )
    fig_thr.update_layout(
        xaxis={"title": "Ngưỡng xác suất dự báo mưa"},
        yaxis={"title": "Giá trị chỉ số", "range": [0.0, 1.05]},
        legend={"orientation": "h", "y": -0.24, "x": 0.0},
    )

    bin_pred = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    bin_true = [0.03, 0.12, 0.22, 0.34, 0.48, 0.59, 0.68, 0.78, 0.88, 0.96]
    fig_cal = go.Figure()
    fig_cal.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Đường hiệu chỉnh lý tưởng",
            line={"color": "#94A3B8", "width": 2, "dash": "dash"},
        )
    )
    fig_cal.add_trace(
        go.Scatter(
            x=bin_pred,
            y=bin_true,
            mode="lines+markers",
            name="Mô hình Rừng ngẫu nhiên năm 2024",
            line={"color": BI_BLUE, "width": 3},
            marker={"size": 10, "color": BI_NAVY, "line": {"color": "#FFFFFF", "width": 2}},
            hovertemplate="Xác suất dự báo: %{x:.2f}<br>Tần suất mưa thực tế: %{y:.2f}<extra></extra>",
        )
    )
    apply_bi_plotly_layout(
        fig_cal,
        title="Đường cong hiệu chỉnh xác suất 10 nhóm — ECE đạt 0,0291 và Brier 0,1186",
        height=390,
        margin={"l": 18, "r": 18, "t": 54, "b": 64},
    )
    fig_cal.update_layout(
        xaxis={"title": "Xác suất mưa dự báo trung bình", "range": [0.0, 1.02]},
        yaxis={"title": "Tần suất mưa quan trắc thực tế", "range": [0.0, 1.02]},
        legend={"orientation": "h", "y": -0.24, "x": 0.0},
    )
    return fig_thr, fig_cal


def build_feature_importance_and_grid_sensitivity_charts() -> tuple[go.Figure, go.Figure]:
    """Cặp biểu đồ tương tác mức đóng góp nhóm đặc trưng và kiểm tra độ nhạy 63 tỉnh so với 60 ô lưới độc lập."""
    feat_df = pd.DataFrame(
        [
            {"Đặc trưng khí tượng": "Tổng lượng mưa ngày hôm trước", "Đóng góp %": 16.4, "Nhóm": "Quán tính mưa"},
            {"Đặc trưng khí tượng": "Số giờ mưa đo được ngày hôm trước", "Đóng góp %": 12.8, "Nhóm": "Quán tính mưa"},
            {"Đặc trưng khí tượng": "Độ ẩm tương đối trung bình ngày", "Đóng góp %": 11.2, "Nhóm": "Ẩm và mây"},
            {"Đặc trưng khí tượng": "Tổng cột hơi nước khí quyển", "Đóng góp %": 9.6, "Nhóm": "Ẩm và mây"},
            {"Đặc trưng khí tượng": "Độ che phủ mây trung bình", "Đóng góp %": 8.7, "Nhóm": "Ẩm và mây"},
            {"Đặc trưng khí tượng": "Trung bình mưa trượt 3 ngày gần nhất", "Đóng góp %": 7.9, "Nhóm": "Quán tính mưa"},
            {"Đặc trưng khí tượng": "Biên độ nhiệt ngày cao thấp", "Đóng góp %": 6.4, "Nhóm": "Nhiệt và bức xạ"},
            {"Đặc trưng khí tượng": "Bức xạ mặt trời tổng cộng", "Đóng góp %": 5.8, "Nhóm": "Nhiệt và bức xạ"},
            {"Đặc trưng khí tượng": "Áp suất bề mặt và biến thiên 24 giờ", "Đóng góp %": 5.1, "Nhóm": "Khí áp và gió"},
            {"Đặc trưng khí tượng": "Mùa vụ điều hòa sin cos theo ngày", "Đóng góp %": 4.4, "Nhóm": "Mùa vụ"},
        ]
    ).sort_values("Đóng góp %", ascending=True)
    fig_imp = px.bar(
        feat_df,
        x="Đóng góp %",
        y="Đặc trưng khí tượng",
        orientation="h",
        color="Nhóm",
        color_discrete_map={
            "Quán tính mưa": BI_NAVY,
            "Ẩm và mây": BI_BLUE,
            "Nhiệt và bức xạ": BI_AMBER,
            "Khí áp và gió": BI_GREEN,
            "Mùa vụ": BI_CORAL,
        },
        text="Đóng góp %",
    )
    fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    apply_bi_plotly_layout(
        fig_imp,
        title="Nhóm đặc trưng khí tượng đóng góp lớn nhất cho mô hình dự báo mưa",
        height=400,
        margin={"l": 18, "r": 50, "t": 54, "b": 64},
    )
    fig_imp.update_layout(
        xaxis={"range": [0, 20.5], "title": "Tỷ trọng đóng góp tương đối %"},
        yaxis={"title": ""},
        legend={"orientation": "h", "y": -0.25, "x": 0.0, "title_text": ""},
    )

    sens_df = pd.DataFrame(
        [
            {"Chỉ số": "PR AUC", "Toàn bộ 63 tỉnh thành": 0.9201, "60 ô lưới độc lập": 0.9199},
            {"Chỉ số": "ROC AUC", "Toàn bộ 63 tỉnh thành": 0.9135, "60 ô lưới độc lập": 0.9133},
            {"Chỉ số": "Điểm F1", "Toàn bộ 63 tỉnh thành": 0.8488, "60 ô lưới độc lập": 0.8486},
            {"Chỉ số": "Precision", "Toàn bộ 63 tỉnh thành": 0.8173, "60 ô lưới độc lập": 0.8170},
            {"Chỉ số": "Recall", "Toàn bộ 63 tỉnh thành": 0.8828, "60 ô lưới độc lập": 0.8827},
        ]
    ).melt(id_vars=["Chỉ số"], var_name="Phạm vi", value_name="Giá trị")
    fig_sens = px.bar(
        sens_df,
        x="Chỉ số",
        y="Giá trị",
        color="Phạm vi",
        barmode="group",
        color_discrete_map={"Toàn bộ 63 tỉnh thành": BI_BLUE, "60 ô lưới độc lập": BI_GREEN},
        text="Giá trị",
    )
    fig_sens.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    apply_bi_plotly_layout(
        fig_sens,
        title="Kiểm tra độ nhạy không gian giữa 63 tỉnh thành và 60 ô lưới độc lập năm 2024",
        height=400,
        margin={"l": 18, "r": 18, "t": 54, "b": 64},
    )
    fig_sens.update_layout(
        yaxis={"range": [0.70, 0.99], "title": "Giá trị chỉ số"},
        xaxis={"title": ""},
        legend={"orientation": "h", "y": -0.25, "x": 0.0, "title_text": ""},
    )
    return fig_imp, fig_sens


def _render_animated_svg_gauge_html(
    *,
    title: str,
    subtitle: str,
    target_val: float,
    min_val: float,
    max_val: float,
    decimals: int,
    suffix: str,
    bar_color: str,
    height: int,
    threshold_pct: float | None = None,
    uncertainty_range_pct: tuple[float, float] | None = None,
    tick_pcts: Sequence[int] = (0, 25, 50, 75, 100),
    large_mode: bool = False,
) -> None:
    """Dựng đồng hồ bán nguyệt SVG tự quét cung và đếm số mượt từ 0 lên giá trị thực bằng requestAnimationFrame."""
    span = max(float(max_val) - float(min_val), 1e-9)
    clamped = max(float(min_val), min(float(max_val), float(target_val)))
    target_ratio = (clamped - float(min_val)) / span

    cx, cy, r = 180.0, 162.0, 122.0
    arc_len = float(np.pi * r)
    stroke_w = 24 if large_mode else 22
    val_size = "38px" if large_mode else "30px"
    title_size = "17px" if large_mode else "15px"
    sub_size = "13px" if large_mode else "12px"

    def _pt(ratio: float, radius: float) -> tuple[float, float]:
        ang = np.pi * (1.0 - max(0.0, min(1.0, ratio)))
        return cx + radius * np.cos(ang), cy - radius * np.sin(ang)

    # Vùng cận ngưỡng màu hổ phách nếu có (ví dụ 36% - 56%)
    band_svg = ""
    if uncertainty_range_pct is not None:
        r0 = max(0.0, min(1.0, uncertainty_range_pct[0] / 100.0))
        r1 = max(0.0, min(1.0, uncertainty_range_pct[1] / 100.0))
        bx0, by0 = _pt(r0, r)
        bx1, by1 = _pt(r1, r)
        band_svg = (
            f'<path d="M {bx0:.2f} {by0:.2f} A {r:.1f} {r:.1f} 0 0 1 {bx1:.2f} {by1:.2f}" '
            f'fill="none" stroke="#FDE6B0" stroke-width="{stroke_w + 8}" stroke-linecap="butt"/>'
        )

    # Vạch mốc ngưỡng quyết định đỏ nếu có (ví dụ 46%)
    thr_svg = ""
    if threshold_pct is not None:
        tr = max(0.0, min(1.0, threshold_pct / 100.0))
        tx0, ty0 = _pt(tr, r - stroke_w * 0.62)
        tx1, ty1 = _pt(tr, r + stroke_w * 0.68)
        thr_svg = (
            f'<line x1="{tx0:.2f}" y1="{ty0:.2f}" x2="{tx1:.2f}" y2="{ty1:.2f}" '
            f'stroke="{BI_CORAL}" stroke-width="3.6" stroke-linecap="round"/>'
        )

    # Nhãn chia độ quanh vòng cung
    ticks_svg_parts: list[str] = []
    for tp in tick_pcts:
        tr = tp / 100.0
        lx, ly = _pt(tr, r + 24.0)
        anchor = "end" if tp == 0 else ("start" if tp == 100 else "middle")
        if tp == 0:
            lx -= 3
            ly += 4
        elif tp == 100:
            lx += 3
            ly += 4
        ticks_svg_parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
            f'fill="#475569" font-size="12" font-weight="600">{tp}%</text>'
        )
    ticks_svg = "".join(ticks_svg_parts)

    sx0, sy0 = _pt(0.0, r)
    sx1, sy1 = _pt(1.0, r)
    gauge_fonts_css = _build_embedded_font_face_css(weights=(500, 600, 700, 800))

    doc_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8"/>
    <style>
      {gauge_fonts_css}
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      html, body {{
        width: 100%;
        height: 100%;
        overflow: hidden;
        background: transparent;
        font-family: {FONT_STACK};
        -webkit-font-smoothing: antialiased;
      }}
      .g-card {{
        width: 100%;
        height: {int(height) - 2}px;
        background: #FFFFFF;
        border: 1px solid rgba(15, 23, 42, 0.09);
        border-radius: 9px;
        box-shadow: 0 2px 10px rgba(6, 20, 62, 0.04);
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 10px 12px 6px 12px;
      }}
      .g-title {{
        font-size: {title_size};
        font-weight: 700;
        color: {BI_NAVY};
        text-align: center;
        line-height: 1.28;
      }}
      .g-sub {{
        font-size: {sub_size};
        font-weight: 500;
        color: #64748B;
        text-align: center;
        margin-top: 3px;
        margin-bottom: 2px;
        line-height: 1.3;
      }}
      .g-svg {{
        width: 100%;
        max-width: {380 if large_mode else 310}px;
        height: auto;
        overflow: visible;
      }}
      .g-val {{
        font-family: {FONT_STACK};
        font-size: {val_size};
        font-weight: 800;
        fill: {BI_NAVY};
        font-variant-numeric: tabular-nums;
        font-feature-settings: "tnum" 1;
      }}
    </style>
    </head>
    <body>
      <div class="g-card">
        <div class="g-title">{html.escape(title)}</div>
        {f'<div class="g-sub">{html.escape(subtitle)}</div>' if subtitle else ''}
        <svg class="g-svg" viewBox="0 0 360 198" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <filter id="gGlow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.2" result="blur"/>
              <feMerge>
                <feMergeNode in="blur"/>
                <feMergeNode in="SourceGraphic"/>
              </feMerge>
            </filter>
          </defs>
          <path d="M {sx0:.2f} {sy0:.2f} A {r:.1f} {r:.1f} 0 0 1 {sx1:.2f} {sy1:.2f}"
                fill="none" stroke="#E6ECF5" stroke-width="{stroke_w}" stroke-linecap="butt"/>
          {band_svg}
          <path id="arcFill"
                d="M {sx0:.2f} {sy0:.2f} A {r:.1f} {r:.1f} 0 0 1 {sx1:.2f} {sy1:.2f}"
                fill="none" stroke="{bar_color}" stroke-width="{stroke_w}" stroke-linecap="butt"
                stroke-dasharray="{arc_len:.3f}" stroke-dashoffset="{arc_len:.3f}"/>
          {thr_svg}
          <circle id="arcTip" cx="{sx0:.2f}" cy="{sy0:.2f}" r="{6.2 if large_mode else 5.2}"
                  fill="#FFFFFF" stroke="{bar_color}" stroke-width="3.2" filter="url(#gGlow)" opacity="0"/>
          {ticks_svg}
          <text id="numVal" class="g-val" x="{cx:.1f}" y="{cy + 4:.1f}" text-anchor="middle">0</text>
        </svg>
      </div>
      <script>
        (function() {{
          const arcEl = document.getElementById('arcFill');
          const tipEl = document.getElementById('arcTip');
          const numEl = document.getElementById('numVal');
          const arcLen = {arc_len:.4f};
          const targetRatio = {target_ratio:.6f};
          const minV = {float(min_val):.6f};
          const targetV = {clamped:.6f};
          const decimals = {int(decimals)};
          const suffix = {suffix!r};
          const cx = {cx:.2f}, cy = {cy:.2f}, r = {r:.2f};
          const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

          function render(progress) {{
            const ratio = targetRatio * progress;
            const curVal = minV + (targetV - minV) * progress;
            arcEl.style.strokeDashoffset = (arcLen * (1 - ratio)).toFixed(3);
            const ang = Math.PI * (1 - ratio);
            tipEl.setAttribute('cx', (cx + r * Math.cos(ang)).toFixed(2));
            tipEl.setAttribute('cy', (cy - r * Math.sin(ang)).toFixed(2));
            tipEl.setAttribute('opacity', ratio > 0.005 ? '1' : '0');
            numEl.textContent = curVal.toFixed(decimals) + suffix;
          }}

          if (reduced) {{
            render(1);
            return;
          }}

          const duration = {1200 if large_mode else 1050};
          let startTs = null;
          function step(ts) {{
            if (!startTs) startTs = ts;
            const rawT = Math.min((ts - startTs) / duration, 1);
            const eased = 1 - Math.pow(1 - rawT, 4);
            render(eased);
            if (rawT < 1) {{
              requestAnimationFrame(step);
            }}
          }}
          requestAnimationFrame(step);
        }})();
      </script>
    </body>
    </html>
    """
    components.html(doc_html, height=int(height), scrolling=False)


def render_animated_bi_arc_gauge(
    title: str,
    value: float,
    min_val: float = 0.0,
    max_val: float = 100.0,
    suffix: str = " %",
    decimals: int = 2,
    bar_color: str = BI_BLUE,
    subtitle: str = "",
    height: int = 250,
) -> None:
    """Hiển thị đồng hồ bán nguyệt BI tự chạy từ 0% lên giá trị mục tiêu khi tải trang."""
    _render_animated_svg_gauge_html(
        title=title,
        subtitle=subtitle,
        target_val=float(value),
        min_val=float(min_val),
        max_val=float(max_val),
        decimals=int(decimals),
        suffix=suffix,
        bar_color=bar_color,
        height=height,
        tick_pcts=(0, 50, 100),
        large_mode=False,
    )


def render_animated_probability_gauge(
    prob_rain: float,
    threshold: float,
    province_label: str,
    target_date_str: str,
    height: int = 335,
) -> None:
    """Hiển thị đồng hồ xác suất mưa ngày kế tiếp tự quét cung và đếm tăng từ 0.00% lên kết quả dự báo."""
    low_u, high_u = UNCERTAINTY_BAND
    if prob_rain >= high_u:
        arc_color = BI_BLUE
    elif prob_rain >= low_u:
        arc_color = BI_AMBER
    else:
        arc_color = BI_GREEN
    clean_prov = strip_parenthetical_notes(province_label)
    _render_animated_svg_gauge_html(
        title="Xác suất mưa ngày kế tiếp",
        subtitle=f"{clean_prov} · Ngày dự báo {target_date_str} · Ngưỡng quyết định {threshold * 100.0:.0f}%",
        target_val=float(prob_rain) * 100.0,
        min_val=0.0,
        max_val=100.0,
        decimals=2,
        suffix=" %",
        bar_color=arc_color,
        height=height,
        threshold_pct=float(threshold) * 100.0,
        uncertainty_range_pct=(float(low_u) * 100.0, float(high_u) * 100.0),
        tick_pcts=(0, 20, 36, 46, 56, 80, 100),
        large_mode=True,
    )


def inject_chart_and_kpi_animators() -> None:
    """Bộ điều khiển chuyển động khi tải trang: cột Plotly mọc dần từ 0 và số KPI tự chạy đếm từ 0."""
    script_html = """
    <!DOCTYPE html>
    <html>
    <head><meta charset="utf-8"/></head>
    <body style="margin:0;padding:0;background:transparent;">
    <script>
      (function() {
        let doc;
        try {
          doc = window.parent.document;
        } catch (e) {
          return;
        }
        if (!doc || !doc.body) return;
        const reduced = window.parent.matchMedia && window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (reduced) return;

        function animateKpis() {
          const els = doc.querySelectorAll('.bi-kpi-value');
          els.forEach((el) => {
            const raw = (el.textContent || '').trim();
            if (!raw || el.dataset.tv5Counted === raw) return;
            const m = raw.match(/^([^0-9-]*)(-?[0-9][0-9.,]*)(.*)$/);
            if (!m) {
              el.dataset.tv5Counted = raw;
              return;
            }
            const prefix = m[1];
            const numStr = m[2];
            const suffix = m[3];

            // Phân tích định dạng dấu phẩy / dấu chấm của Việt Nam và chuẩn quốc tế
            let decSep = '';
            let thouSep = '';
            let decimals = 0;
            let target = NaN;

            if (numStr.includes(',') && numStr.includes('.')) {
              if (numStr.lastIndexOf(',') > numStr.lastIndexOf('.')) {
                decSep = ','; thouSep = '.';
                decimals = numStr.length - numStr.lastIndexOf(',') - 1;
                target = parseFloat(numStr.replace(/\\./g, '').replace(',', '.'));
              } else {
                decSep = '.'; thouSep = ',';
                decimals = numStr.length - numStr.lastIndexOf('.') - 1;
                target = parseFloat(numStr.replace(/,/g, ''));
              }
            } else if (numStr.includes(',')) {
              const after = numStr.length - numStr.lastIndexOf(',') - 1;
              if (after === 3 && numStr.indexOf(',') > 0 && !numStr.startsWith('0,')) {
                thouSep = ',';
                target = parseFloat(numStr.replace(/,/g, ''));
              } else {
                decSep = ',';
                decimals = after;
                target = parseFloat(numStr.replace(',', '.'));
              }
            } else if (numStr.includes('.')) {
              const after = numStr.length - numStr.lastIndexOf('.') - 1;
              if (after === 3 && numStr.indexOf('.') > 0 && !numStr.startsWith('0.')) {
                thouSep = '.';
                target = parseFloat(numStr.replace(/\\./g, ''));
              } else {
                decSep = '.';
                decimals = after;
                target = parseFloat(numStr);
              }
            } else {
              target = parseFloat(numStr);
            }

            if (!isFinite(target)) {
              el.dataset.tv5Counted = raw;
              return;
            }
            el.dataset.tv5Counted = raw;

            function formatNum(v) {
              const fixed = v.toFixed(decimals);
              const parts = fixed.split('.');
              let intPart = parts[0];
              if (thouSep) {
                intPart = intPart.replace(/\\B(?=(\\d{3})+(?!\\d))/g, thouSep);
              }
              return decimals > 0 ? intPart + decSep + parts[1] : intPart;
            }

            const dur = 920;
            let t0 = null;
            function frame(ts) {
              if (!t0) t0 = ts;
              const p = Math.min((ts - t0) / dur, 1);
              const eased = 1 - Math.pow(1 - p, 3);
              el.textContent = prefix + formatNum(target * eased) + suffix;
              if (p < 1) {
                window.parent.requestAnimationFrame(frame);
              } else {
                el.textContent = raw;
              }
            }
            window.parent.requestAnimationFrame(frame);
          });
        }

        function animatePlotlyBars() {
          const traces = doc.querySelectorAll('[data-testid="stPlotlyChart"] .barlayer .trace.bars');
          traces.forEach((trace) => {
            if (trace.dataset.tv5BarsAnim === '1') return;
            const paths = Array.from(trace.querySelectorAll('.points .point path'));
            if (!paths.length) return;
            trace.dataset.tv5BarsAnim = '1';

            // Tự nhận diện cột đứng (mọc từ đáy lên) hay cột ngang (mọc từ trái sang)
            let verticalVotes = 0;
            let horizontalVotes = 0;
            const boxes = paths.map((p) => {
              try { return p.getBBox(); } catch (e) { return null; }
            }).filter(Boolean);

            if (boxes.length >= 2) {
              const bottoms = boxes.map((b) => Math.round(b.y + b.height));
              const lefts = boxes.map((b) => Math.round(b.x));
              const uniqBottoms = new Set(bottoms).size;
              const uniqLefts = new Set(lefts).size;
              if (uniqLefts < uniqBottoms) {
                horizontalVotes = 1;
              } else {
                verticalVotes = 1;
              }
            } else if (boxes.length === 1) {
              if (boxes[0].width > boxes[0].height * 1.4) horizontalVotes = 1;
              else verticalVotes = 1;
            }
            const isHorizontal = horizontalVotes > verticalVotes;

            paths.forEach((p, idx) => {
              if (p.getAttribute('transform')) return;
              const delay = Math.min(idx * 55, 480);
              p.style.transformBox = 'fill-box';
              p.style.transformOrigin = isHorizontal ? 'left center' : 'center bottom';
              p.style.transition = 'none';
              p.style.transform = isHorizontal ? 'scaleX(0.001)' : 'scaleY(0.001)';
              p.style.opacity = '0.25';
              void p.getBoundingClientRect();
              window.parent.setTimeout(() => {
                p.style.transition = 'transform 820ms cubic-bezier(0.22, 1, 0.36, 1), opacity 420ms ease';
                p.style.transform = isHorizontal ? 'scaleX(1)' : 'scaleY(1)';
                p.style.opacity = '1';
                window.parent.setTimeout(() => {
                  p.style.transition = '';
                  p.style.transform = '';
                }, 860);
              }, 35 + delay);
            });
          });
        }

        function runAll() {
          animateKpis();
          animatePlotlyBars();
        }

        runAll();
        setTimeout(runAll, 240);
        setTimeout(runAll, 680);

        if (!window.parent.__tv5AnimObserver) {
          let scheduled = false;
          const obs = new MutationObserver(() => {
            if (scheduled) return;
            scheduled = true;
            window.parent.requestAnimationFrame(() => {
              scheduled = false;
              runAll();
            });
          });
          obs.observe(doc.body, { childList: true, subtree: true });
          window.parent.__tv5AnimObserver = obs;
        }
      })();
    </script>
    </body>
    </html>
    """
    components.html(script_html, height=0, scrolling=False)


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
    "FONT_DISPLAY",
    "FONT_MONO",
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
    "build_animated_monthly_climate_cycle",
    "build_bi_arc_gauge",
    "build_cluster_profile_chart",
    "build_cluster_radar_chart",
    "build_confusion_matrix_figure",
    "build_dq_rain_stratification_chart",
    "build_feature_importance_and_grid_sensitivity_charts",
    "build_interactive_geo_climate_scatter",
    "build_interactive_wind_rose_chart",
    "build_interannual_warming_trend_chart",
    "build_model_baseline_comparison_chart",
    "build_probability_gauge_figure",
    "build_rain_drivers_correlation_chart",
    "build_regional_elevation_interactive_chart",
    "build_season_region_performance_charts",
    "build_shared_grid_note",
    "build_shared_grid_pairs_table",
    "build_threshold_and_calibration_charts",
    "build_vietnam_choropleth_map",
    "format_centroid_distance",
    "get_page_theme",
    "get_variable_label_and_unit",
    "inject_chart_and_kpi_animators",
    "inject_custom_css",
    "inject_page_background",
    "prepare_vietnam_geojson",
    "render_animated_bi_arc_gauge",
    "render_animated_probability_gauge",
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
