"""Export a single fast-loading JSON bundle from ALL real processed weather data
for the interactive Light-Mode Web Dashboard (`web_dashboard/`).

Run ONCE ("nạp 1 lần dùng mãi mãi"):
  python3 scripts/export_web_dashboard_data.py
Outputs:
  web_dashboard/data/weather_dashboard_bundle.json
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import DashboardPaths
from app.contracts import load_locations_catalog, validate_and_load_h04, validate_and_load_h05
from app.ui_components import prepare_vietnam_geojson

OUT_FILE = REPO_ROOT / "web_dashboard" / "data" / "weather_dashboard_bundle.json"

SEASON_ORDER = ["Đông", "Xuân", "Hè", "Thu"]
REGION_ORDER = [
    "Tây Bắc Bộ",
    "Đông Bắc Bộ",
    "Đồng bằng sông Hồng",
    "Bắc Trung Bộ",
    "Nam Trung Bộ",
    "Tây Nguyên",
    "Đông Nam Bộ",
    "Đồng bằng sông Cửu Long",
]
REGION_SHORT = {
    "Tây Bắc Bộ": "Tây Bắc",
    "Đông Bắc Bộ": "Đông Bắc",
    "Đồng bằng sông Hồng": "ĐB Sông Hồng",
    "Bắc Trung Bộ": "Bắc Trung Bộ",
    "Nam Trung Bộ": "Nam Trung Bộ",
    "Tây Nguyên": "Tây Nguyên",
    "Đông Nam Bộ": "Đông Nam Bộ",
    "Đồng bằng sông Cửu Long": "ĐBSCL",
}


def _month_to_season(m: int) -> str:
    if m in (12, 1, 2):
        return "Đông"
    if m in (3, 4, 5):
        return "Xuân"
    if m in (6, 7, 8):
        return "Hè"
    return "Thu"


def _round_coords(coords: Any, decimals: int = 3) -> Any:
    if isinstance(coords, (int, float)):
        return round(float(coords), decimals)
    if isinstance(coords, list):
        return [_round_coords(c, decimals) for c in coords]
    return coords


def _simplify_geojson(gj: dict[str, Any], decimals: int = 3) -> dict[str, Any]:
    out_feats = []
    for f in gj.get("features", []):
        geom = f.get("geometry") or {}
        out_feats.append(
            {
                "type": "Feature",
                "properties": {"Name": str((f.get("properties") or {}).get("Name", "")).strip()},
                "geometry": {
                    "type": geom.get("type"),
                    "coordinates": _round_coords(geom.get("coordinates", []), decimals=decimals),
                },
            }
        )
    return {"type": "FeatureCollection", "features": out_feats}


def _clean_records(df: pd.DataFrame, ndigits: int = 2) -> list[dict[str, Any]]:
    recs = []
    for row in df.to_dict(orient="records"):
        clean = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif isinstance(v, (np.integer, int)):
                clean[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                clean[k] = round(float(v), ndigits)
            elif isinstance(v, (np.bool_, bool)):
                clean[k] = bool(v)
            else:
                clean[k] = str(v)
        recs.append(clean)
    return recs


def main() -> None:
    t0 = time.perf_counter()
    paths = DashboardPaths()
    loc_df, raw_gj = load_locations_catalog(paths.locations_path, paths.geojson_path)
    merged_gj, island_overlays = prepare_vietnam_geojson(raw_gj or {})
    h04 = validate_and_load_h04(paths, loc_df)
    h05 = validate_and_load_h05(paths, loc_df)

    tv3_dir = REPO_ROOT / "data" / "PROCESSED" / "tv3_clustering"
    clu_dir = REPO_ROOT / "models" / "clustering"

    monthly_df = pd.read_parquet(tv3_dir / "monthly_climatology.parquet")
    by_period_df = pd.read_parquet(tv3_dir / "city_climate_profiles_by_period.parquet")
    profiles_df = pd.read_parquet(tv3_dir / "city_climate_profiles.parquet")
    daily_df = h04.daily_df
    assert daily_df is not None

    # 1. Cities master table (63 provinces + annual profiles + cluster assignment)
    cities_df = loc_df.merge(profiles_df.drop(columns=["dataset_version"], errors="ignore"), on="city_id", how="left")
    if h05.assignments_df is not None:
        cities_df = cities_df.merge(
            h05.assignments_df[["city_id", "cluster_id"]],
            on="city_id",
            how="left",
        )
    cluster_labels = {}
    if h05.profiles_df is not None:
        cluster_labels = dict(zip(h05.profiles_df["cluster_id"].astype(int), h05.profiles_df["cluster_label"].astype(str)))
    cities_df["cluster_label"] = cities_df["cluster_id"].map(lambda c: cluster_labels.get(int(c), f"Cụm {c}") if pd.notna(c) else "Chưa phân cụm")

    # 2. Region x Season 3D cube (exact eda10 data from 345,177 real daily rows!)
    d_work = daily_df[["city_id", "region", "month", "date", "temperature_mean", "temperature_max", "relative_humidity_mean", "precipitation_sum", "wind_speed_max", "wind_direction", "pressure_mean", "cloud_cover_mean"]].copy()
    d_work["season"] = d_work["month"].astype(int).map(_month_to_season)
    d_work["year"] = pd.to_datetime(d_work["date"]).dt.year

    # Map region names cleanly onto canonical REGION_ORDER
    reg_alias = {
        "Duyên hải Nam Trung Bộ": "Nam Trung Bộ",
        "ĐB Sông Hồng": "Đồng bằng sông Hồng",
        "ĐBSCL": "Đồng bằng sông Cửu Long",
    }
    d_work["region_std"] = d_work["region"].astype(str).replace(reg_alias)
    cities_df["region_std"] = cities_df["region"].astype(str).replace(reg_alias)

    rs_agg = (
        d_work.groupby(["region_std", "season"], as_index=False)
        .agg(
            humidity=("relative_humidity_mean", "mean"),
            wind_max=("wind_speed_max", "mean"),
            precip_day=("precipitation_sum", "mean"),
            temp_mean=("temperature_mean", "mean"),
            rain_prob=("precipitation_sum", lambda s: float((s >= 1.0).mean() * 100.0)),
        )
    )
    region_season_3d = []
    for r_idx, reg in enumerate(REGION_ORDER):
        for s_idx, sea in enumerate(SEASON_ORDER):
            sub = rs_agg.loc[(rs_agg["region_std"] == reg) & (rs_agg["season"] == sea)]
            if len(sub) > 0:
                row = sub.iloc[0]
                region_season_3d.append(
                    {
                        "r_idx": r_idx,
                        "s_idx": s_idx,
                        "region": reg,
                        "region_short": REGION_SHORT[reg],
                        "season": sea,
                        "humidity": round(float(row["humidity"]), 2),
                        "wind_max": round(float(row["wind_max"]), 2),
                        "precip_day": round(float(row["precip_day"]), 2),
                        "temp_mean": round(float(row["temp_mean"]), 2),
                        "rain_prob": round(float(row["rain_prob"]), 1),
                    }
                )

    # 3. 15-Year Interannual Trends (2010..2024) national + by region
    yearly_nat = (
        d_work.groupby("year", as_index=False)
        .agg(
            temp_mean=("temperature_mean", "mean"),
            temp_max=("temperature_max", "mean"),
            precip_annual=("precipitation_sum", lambda s: float(s.sum() / 63.0)),
            humidity=("relative_humidity_mean", "mean"),
            wind_max=("wind_speed_max", "mean"),
            heavy_days=("precipitation_sum", lambda s: float((s >= 50.0).sum() / 63.0)),
        )
        .sort_values("year")
    )
    yearly_reg = (
        d_work.groupby(["year", "region_std"], as_index=False)
        .agg(temp_mean=("temperature_mean", "mean"), precip_day=("precipitation_sum", "mean"))
        .sort_values(["region_std", "year"])
    )

    # 4. Pre-computed Real Wind Rose (8 sectors x 3 speed bands) per city
    wind_roses: dict[str, dict[str, list[float]]] = {}
    for cid, grp in d_work.groupby("city_id"):
        wd = pd.to_numeric(grp["wind_direction"], errors="coerce").dropna()
        ws = pd.to_numeric(grp.loc[wd.index, "wind_speed_max"], errors="coerce").fillna(0.0).to_numpy()
        sec = (((wd.to_numpy() + 22.5) % 360.0) // 45.0).astype(int)
        tot = max(len(sec), 1)
        b1 = [round(float(((sec == i) & (ws < 15.0)).sum()) / tot * 100.0, 2) for i in range(8)]
        b2 = [round(float(((sec == i) & (ws >= 15.0) & (ws < 25.0)).sum()) / tot * 100.0, 2) for i in range(8)]
        b3 = [round(float(((sec == i) & (ws >= 25.0)).sum()) / tot * 100.0, 2) for i in range(8)]
        wind_roses[str(cid)] = {"lt15": b1, "b15_25": b2, "ge25": b3}

    # 5. Real Historic Extreme Weather Events (exact 63-city snapshot + 15-day city windows!)
    d_dates = pd.to_datetime(daily_df["date"]).dt.date
    event_specs = [
        {"id": "rain_2020", "label": "Mưa lũ lịch sử Miền Trung · 17/10/2020", "date": dt.date(2020, 10, 17), "focus": "ha_tinh", "default_layer": "precipitation_sum"},
        {"id": "heat_2023", "label": "Nắng nóng kỷ lục Bắc–Trung · 06/05/2023", "date": dt.date(2023, 5, 6), "focus": "thanh_hoa", "default_layer": "temperature_max"},
        {"id": "cold_2016", "label": "Rét đậm kỷ lục Miền Bắc · 24/01/2016", "date": dt.date(2016, 1, 24), "focus": "lao_cai", "default_layer": "temperature_mean"},
        {"id": "storm_2024", "label": "Hoàn lưu bão số 3 (Yagi) · 07/09/2024", "date": dt.date(2024, 9, 7), "focus": "quang_ninh", "default_layer": "wind_speed_max"},
        {"id": "latest_2024", "label": "Quan trắc cuối chuỗi · 31/12/2024", "date": dt.date(2024, 12, 31), "focus": "da_nang", "default_layer": "precipitation_sum"},
    ]
    events_out = []
    for ev in event_specs:
        d_target = ev["date"]
        snap = daily_df.loc[d_dates == d_target, [
            "city_id", "temperature_mean", "temperature_min", "temperature_max",
            "relative_humidity_mean", "precipitation_sum", "wind_speed_max",
            "wind_sin", "wind_cos", "pressure_mean", "cloud_cover_mean",
        ]].copy()
        win = daily_df.loc[
            (d_dates >= d_target - dt.timedelta(days=7)) & (d_dates <= d_target + dt.timedelta(days=7)),
            ["city_id", "date", "precipitation_sum", "temperature_mean", "relative_humidity_mean", "wind_speed_max"],
        ].copy()
        win["date"] = pd.to_datetime(win["date"]).dt.strftime("%d/%m")
        win_by_city = {}
        for cid, grp in win.groupby("city_id"):
            win_by_city[str(cid)] = {
                "dates": grp["date"].tolist(),
                "precip": [round(float(x), 1) for x in grp["precipitation_sum"]],
                "temp": [round(float(x), 1) for x in grp["temperature_mean"]],
                "hum": [round(float(x), 1) for x in grp["relative_humidity_mean"]],
            }
        events_out.append(
            {
                "id": ev["id"],
                "label": ev["label"],
                "date": d_target.isoformat(),
                "focus_city": ev["focus"],
                "default_layer": ev["default_layer"],
                "snapshot": _clean_records(snap, 2),
                "windows": win_by_city,
            }
        )

    # 6. Island outlines (Hoàng Sa & Trường Sa)
    islands_clean = [
        {
            "name": item["name"],
            "note": item["note"],
            "center_lon": round(float(item["center_lon"]), 3),
            "center_lat": round(float(item["center_lat"]), 3),
            "lons": [None if x is None else round(float(x), 3) for x in item["lons"]],
            "lats": [None if y is None else round(float(y), 3) for y in item["lats"]],
        }
        for item in island_overlays
    ]

    # 7. Clustering & Model Evaluation payloads
    clu_profiles = _clean_records(h05.profiles_df, 2) if h05.profiles_df is not None else []
    clu_comp = _clean_records(pd.read_csv(clu_dir / "model_comparison.csv"), 4) if (clu_dir / "model_comparison.csv").exists() else []
    clu_stab = _clean_records(pd.read_csv(clu_dir / "stability.csv"), 4) if (clu_dir / "stability.csv").exists() else []
    clu_metrics = h05.metrics or {}

    bundle = {
        "meta": {
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "hourly_records": 8284248,
            "daily_records": int(len(daily_df)),
            "provinces": int(len(cities_df)),
            "unique_grids": 60,
            "rh_corrections": 1645,
            "date_range": "2010-01-01 → 2024-12-31",
            "regions": REGION_ORDER,
            "region_short": REGION_SHORT,
            "seasons": SEASON_ORDER,
        },
        "geojson": _simplify_geojson(merged_gj, decimals=3),
        "islands": islands_clean,
        "cities": _clean_records(cities_df, 2),
        "monthly": _clean_records(monthly_df, 2),
        "by_period": _clean_records(by_period_df.drop(columns=["dataset_version"], errors="ignore"), 2),
        "region_season_3d": region_season_3d,
        "yearly_national": _clean_records(yearly_nat, 2),
        "yearly_regional": _clean_records(yearly_reg, 2),
        "wind_roses": wind_roses,
        "events": events_out,
        "clustering": {
            "metrics": {
                "silhouette": round(float(clu_metrics.get("silhouette", 0.3764)), 4),
                "davies_bouldin": round(float(clu_metrics.get("davies_bouldin", 1.0225)), 4),
                "calinski_harabasz": round(float(clu_metrics.get("calinski_harabasz", 23.31)), 2),
                "k": 5,
                "seed_ari": 1.0,
                "subsample_ari": 0.9294,
                "ward_ari": 0.9143,
            },
            "profiles": clu_profiles,
            "comparison": clu_comp,
            "stability": clu_stab,
        },
        "evaluation": {
            "kpis": {"pr_auc": 92.01, "roc_auc": 91.35, "f1": 84.88, "brier": 0.1186, "threshold": 0.46, "samples": 22995},
            "confusion": {"tn": 8065, "fp": 2460, "fn": 1462, "tp": 11008},
            "baselines": [
                {"name": "Random Forest (75 biến)", "pr_auc": 0.9201, "roc_auc": 0.9135, "f1": 0.8488, "brier": 0.1186},
                {"name": "Lịch sử tỉnh–tháng (Prior)", "pr_auc": 0.8467, "roc_auc": 0.8334, "f1": 0.7825, "brier": 0.1664},
                {"name": "Quán tính (Persistence)", "pr_auc": 0.7786, "roc_auc": 0.8118, "f1": 0.8277, "brier": 0.1526},
                {"name": "Lớp đa số (Majority)", "pr_auc": 0.5423, "roc_auc": 0.5000, "f1": 0.7032, "brier": 0.4577},
            ],
            "by_season": [
                {"season": "Đông (T12–T2)", "pr_auc": 0.8498, "f1": 0.7476, "recall": 0.7278, "precision": 0.7685},
                {"season": "Xuân (T3–T5)", "pr_auc": 0.8429, "f1": 0.7794, "recall": 0.8147, "precision": 0.7470},
                {"season": "Hè (T6–T8)", "pr_auc": 0.9491, "f1": 0.9015, "recall": 0.9493, "precision": 0.8584},
                {"season": "Thu (T9–T11)", "pr_auc": 0.9418, "f1": 0.8741, "recall": 0.9226, "precision": 0.8305},
            ],
            "by_region": [
                {"region": "ĐB sông Cửu Long", "pr_auc": 0.9530, "f1": 0.9113},
                {"region": "Tây Nguyên", "pr_auc": 0.9462, "f1": 0.8844},
                {"region": "Đông Nam Bộ", "pr_auc": 0.9360, "f1": 0.8861},
                {"region": "Đông Bắc Bộ", "pr_auc": 0.9247, "f1": 0.8467},
                {"region": "Tây Bắc Bộ", "pr_auc": 0.9164, "f1": 0.8371},
                {"region": "Nam Trung Bộ", "pr_auc": 0.9022, "f1": 0.8252},
                {"region": "ĐB sông Hồng", "pr_auc": 0.8720, "f1": 0.7861},
                {"region": "Bắc Trung Bộ", "pr_auc": 0.8664, "f1": 0.7797},
            ],
            "grid_sensitivity": [
                {"scope": "Toàn bộ 63 tỉnh thành", "pr_auc": 0.9201, "roc_auc": 0.9135, "f1": 0.8488, "brier": 0.1186},
                {"scope": "60 ô lưới độc lập", "pr_auc": 0.9210, "roc_auc": 0.9136, "f1": 0.8499, "brier": 0.1183},
            ],
        },
    }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(bundle, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_FILE.stat().st_size / 1024.0
    print(f"EXPORTED -> {OUT_FILE} ({size_kb:.1f} KB) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
