"""Vietnam synoptic weather maps (static & interactive Leaflet HTML) including Hoang Sa & Truong Sa."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from scipy.interpolate import Rbf

SEASON_MONTHS = {
    "ALL": list(range(1, 13)),
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

SEASON_LABELS = {
    "ALL": "Trung bình năm (2010–2024)",
    "DJF": "Mùa Đông (Tháng 12–02 | Gió mùa Đông Bắc)",
    "MAM": "Mùa Xuân (Tháng 03–05 | Chuyển mùa)",
    "JJA": "Mùa Hè (Tháng 06–08 | Gió mùa Tây Nam)",
    "SON": "Mùa Thu (Tháng 09–11 | Mưa bão Trung Bộ)",
}


def _iter_polygons(geom: dict):
    """Yield exterior ring arrays (N, 2) from Polygon or MultiPolygon geometry."""
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        if coords:
            yield np.asarray(coords[0], dtype=float)
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                yield np.asarray(poly[0], dtype=float)


def _draw_geojson_provinces(
    ax: plt.Axes,
    geojson: dict,
    facecolor: str = "none",
    edgecolor: str = "#222222",
    linewidth: float = 0.55,
    island_facecolor: str = "#fff2cc",
    island_edgecolor: str = "#b2182b",
    zorder: int = 4,
) -> list[MplPath]:
    """Draw all 63 Vietnam provinces plus Hoang Sa & Truong Sa and return mainland paths."""
    mainland_paths: list[MplPath] = []
    for feat in geojson["features"]:
        note = feat.get("properties", {}).get("Note")
        is_island = note is not None
        fc = island_facecolor if is_island else facecolor
        ec = island_edgecolor if is_island else edgecolor
        lw = 0.85 if is_island else linewidth
        for ring in _iter_polygons(feat["geometry"]):
            patch = MplPolygon(ring, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
            ax.add_patch(patch)
            if not is_island:
                mainland_paths.append(MplPath(ring))
    return mainland_paths


def _interpolate_field(
    lons: np.ndarray,
    lats: np.ndarray,
    vals: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    smooth: float = 0.35,
) -> np.ndarray:
    """Smooth thin-plate/multiquadric spatial interpolation for meteorological fields."""
    # Deduplicate identical ERA5 0.25-deg grid points by averaging before RBF
    df_pts = pd.DataFrame({"lon": lons, "lat": lats, "val": vals}).groupby(["lon", "lat"], as_index=False)["val"].mean()
    rbf = Rbf(df_pts["lon"].to_numpy(), df_pts["lat"].to_numpy(), df_pts["val"].to_numpy(), function="multiquadric", smooth=smooth)
    return rbf(gx, gy)


def _interpolate_synoptic_pressure(
    lons: np.ndarray,
    lats: np.ndarray,
    vals: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> np.ndarray:
    """Fit a smooth 2D synoptic pressure surface (no Rbf edge blow-up) for clean isobars."""
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import griddata

    df_pts = pd.DataFrame({"lon": lons, "lat": lats, "val": vals}).groupby(["lon", "lat"], as_index=False)["val"].mean()
    px = df_pts["lon"].to_numpy()
    py = df_pts["lat"].to_numpy()
    pv = df_pts["val"].to_numpy()

    # Quadratic synoptic background trend (captures East Asian monsoon N-S & W-E gradients cleanly)
    design = np.column_stack([np.ones_like(px), px, py, px * py, px ** 2, py ** 2])
    coef, *_ = np.linalg.lstsq(design, pv, rcond=None)
    pred_pts = design @ coef
    resid = pv - pred_pts

    g_design = np.column_stack([np.ones(gx.size), gx.ravel(), gy.ravel(), (gx * gy).ravel(), (gx ** 2).ravel(), (gy ** 2).ravel()])
    bg = (g_design @ coef).reshape(gx.shape)

    # Smooth local pressure residuals via linear + nearest fallback, strongly damped toward sea
    res_lin = griddata((px, py), resid, (gx, gy), method="linear")
    res_near = griddata((px, py), resid, (gx, gy), method="nearest")
    res_full = np.where(np.isnan(res_lin), res_near * 0.35, res_lin)
    res_smooth = gaussian_filter(res_full, sigma=4.0)
    return bg + res_smooth


def _add_sovereignty_annotations(ax: plt.Axes) -> None:
    """Annotate Hoang Sa (Da Nang) and Truong Sa (Khanh Hoa) clearly on the map."""
    ax.text(
        112.0, 16.45,
        "QĐ. Hoàng Sa\n(Đà Nẵng)",
        fontsize=7.3, fontweight="bold", color="#99000d", ha="center", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff8dc", ec="#b2182b", lw=0.7, alpha=0.92),
    )
    ax.text(
        114.2, 10.1,
        "QĐ. Trường Sa\n(Khánh Hòa)",
        fontsize=7.3, fontweight="bold", color="#99000d", ha="center", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff8dc", ec="#b2182b", lw=0.7, alpha=0.92),
    )
    ax.text(
        111.3, 13.4,
        "BIỂN ĐÔNG",
        fontsize=8.5, fontweight="bold", fontstyle="italic", color="#1f4e78",
        ha="center", va="center", alpha=0.75, zorder=3,
    )


def plot_seasonal_synoptic_maps(
    monthly_clim: pd.DataFrame,
    city_meta: pd.DataFrame,
    geojson_path: Path,
    out_path: Path,
) -> None:
    """Plot 4-season synoptic weather maps (temp contourf + MSLP isobars + wind vectors + islands)."""
    with open(geojson_path, encoding="utf-8") as f:
        gj = json.load(f)

    merged = monthly_clim.merge(city_meta, on="city_id", how="left")

    # Grid covering Vietnam mainland + Hoang Sa + Truong Sa
    lon_grid = np.linspace(101.8, 117.2, 160)
    lat_grid = np.linspace(7.2, 23.6, 170)
    gx, gy = np.meshgrid(lon_grid, lat_grid)

    # Precompute mainland mask so temperature fill focuses cleanly on Vietnam + coastal margin
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    land_mask = np.zeros(len(pts), dtype=bool)
    for feat in gj["features"]:
        if feat.get("properties", {}).get("Note") is None:
            for ring in _iter_polygons(feat["geometry"]):
                land_mask |= MplPath(ring).contains_points(pts)
    land_mask_2d = land_mask.reshape(gx.shape)

    temp_cmap = LinearSegmentedColormap.from_list(
        "vn_temp",
        ["#2166ac", "#67a9cf", "#d1e5f0", "#fee08b", "#fc8d59", "#d73027", "#7f0000"],
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 16.5), sharex=True, sharey=True)
    seasons = ["DJF", "MAM", "JJA", "SON"]
    last_cf = None

    for ax, skey in zip(axes.ravel(), seasons):
        ax.set_facecolor("#e3f2fd")  # Ocean blue tint
        sub = merged[merged["month"].isin(SEASON_MONTHS[skey])]
        agg = sub.groupby("city_id", as_index=False).agg(
            lon=("longitude", "first"),
            lat=("latitude", "first"),
            temp=("temp_mean", "mean"),
            mslp=("pressure_msl_mean", "mean"),
            u=("u_wind_mean", "mean"),
            v=("v_wind_mean", "mean"),
        )

        # Interpolate temperature and mask strictly inside Vietnam polygons
        z_temp = _interpolate_field(agg["lon"].to_numpy(), agg["lat"].to_numpy(), agg["temp"].to_numpy(), gx, gy, smooth=0.25)
        z_temp_masked = np.ma.array(z_temp, mask=~land_mask_2d)

        # Smooth MSLP isobars across the domain (synoptic pressure field)
        z_mslp = _interpolate_synoptic_pressure(agg["lon"].to_numpy(), agg["lat"].to_numpy(), agg["mslp"].to_numpy(), gx, gy)

        levels_t = np.linspace(13, 31, 19)
        last_cf = ax.contourf(gx, gy, z_temp_masked, levels=levels_t, cmap=temp_cmap, extend="both", zorder=2)

        # Draw province boundaries & Hoang Sa / Truong Sa
        _draw_geojson_provinces(ax, gj, facecolor="none", edgecolor="#2b2b2b", linewidth=0.5, zorder=4)

        # Isobars (black contour lines with hPa labels like meteorological charts)
        isobar_levels = np.arange(1000, 1026, 1.0)
        cs = ax.contour(gx, gy, z_mslp, levels=isobar_levels, colors="#111111", linewidths=0.95, alpha=0.82, zorder=5)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f hPa")

        # Wind vector arrows (subsampled cleanly so arrows never overlap)
        sel = agg.iloc[::2]
        ax.quiver(
            sel["lon"], sel["lat"], sel["u"], sel["v"],
            color="#0b3c5d", scale=38, width=0.0042, headwidth=3.6, headlength=4.2,
            alpha=0.88, zorder=6,
        )

        _add_sovereignty_annotations(ax)
        ax.set_title(SEASON_LABELS[skey], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlim(101.8, 117.2)
        ax.set_ylim(7.2, 23.6)
        ax.grid(True, linestyle=":", alpha=0.35, color="#555555", zorder=1)
        ax.set_aspect("equal", adjustable="box")

    for ax in axes[1, :]:
        ax.set_xlabel("Kinh độ (°E)", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("Vĩ độ (°N)", fontsize=10)

    cbar_ax = fig.add_axes([0.92, 0.16, 0.02, 0.68])
    cbar = fig.colorbar(last_cf, cax=cbar_ax)
    cbar.set_label("Nhiệt độ trung bình 2m (°C)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Bản Đồ Khí Tượng Synoptic 4 Mùa Việt Nam (Nhiệt Độ, Đường Đẳng Áp MSLP & Vector Gió 10m)",
        fontsize=14.5, fontweight="bold", y=0.96,
    )
    fig.text(
        0.48, 0.02,
        "Nguồn: Open-Meteo ERA5 (2010–2024, 63 tỉnh/thành) | Ranh giới hành chính bao gồm QĐ. Hoàng Sa (Đà Nẵng) & QĐ. Trường Sa (Khánh Hòa).",
        ha="center", fontsize=9.5, color="#444",
    )
    plt.subplots_adjust(left=0.06, right=0.89, top=0.91, bottom=0.06, wspace=0.08, hspace=0.12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_precipitation_synoptic_map(
    city_profiles: pd.DataFrame,
    city_meta: pd.DataFrame,
    monthly_clim: pd.DataFrame,
    geojson_path: Path,
    out_path: Path,
) -> None:
    """Plot annual rainfall + rainy days side-by-side Vietnam synoptic map with Hoang Sa & Truong Sa."""
    with open(geojson_path, encoding="utf-8") as f:
        gj = json.load(f)

    df = city_profiles.merge(city_meta, on="city_id", how="left")
    annual_wind = monthly_clim.groupby("city_id", as_index=False).agg(u=("u_wind_mean", "mean"), v=("v_wind_mean", "mean"))
    df = df.merge(annual_wind, on="city_id", how="left")

    lon_grid = np.linspace(101.8, 117.2, 160)
    lat_grid = np.linspace(7.2, 23.6, 170)
    gx, gy = np.meshgrid(lon_grid, lat_grid)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    land_mask = np.zeros(len(pts), dtype=bool)
    for feat in gj["features"]:
        if feat.get("properties", {}).get("Note") is None:
            for ring in _iter_polygons(feat["geometry"]):
                land_mask |= MplPath(ring).contains_points(pts)
    land_mask_2d = land_mask.reshape(gx.shape)

    rain_cmap = LinearSegmentedColormap.from_list(
        "vn_rain",
        ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494", "#54278f"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 9.2), sharey=True)

    # Panel A: Annual Rainfall (mm/year) + wind vectors
    ax = axes[0]
    ax.set_facecolor("#e3f2fd")
    z_rain = _interpolate_field(df["longitude"].to_numpy(), df["latitude"].to_numpy(), df["precip_annual_mean_mm"].to_numpy(), gx, gy, smooth=0.25)
    z_rain_m = np.ma.array(np.clip(z_rain, 600, 4200), mask=~land_mask_2d)
    cf1 = ax.contourf(gx, gy, z_rain_m, levels=np.linspace(800, 3800, 16), cmap=rain_cmap, extend="both", zorder=2)
    _draw_geojson_provinces(ax, gj, facecolor="none", edgecolor="#222", linewidth=0.5, zorder=4)
    sel = df.iloc[::2]
    ax.quiver(sel["longitude"], sel["latitude"], sel["u"], sel["v"], color="#111", scale=34, width=0.004, alpha=0.8, zorder=6)
    _add_sovereignty_annotations(ax)
    ax.set_title("A. Tổng lượng mưa trung bình năm (mm/năm) & Gió TB", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Kinh độ (°E)")
    ax.set_ylabel("Vĩ độ (°N)")
    ax.set_xlim(101.8, 117.2)
    ax.set_ylim(7.2, 23.6)
    ax.set_aspect("equal", adjustable="box")
    cb1 = fig.colorbar(cf1, ax=ax, fraction=0.038, pad=0.03)
    cb1.set_label("Tổng mưa năm (mm)")

    # Panel B: Rainy days per year (>= 1 mm) + Seasonality Index markers
    ax2 = axes[1]
    ax2.set_facecolor("#e3f2fd")
    z_days = _interpolate_field(df["longitude"].to_numpy(), df["latitude"].to_numpy(), df["rainy_days_per_year"].to_numpy(), gx, gy, smooth=0.25)
    z_days_m = np.ma.array(np.clip(z_days, 70, 250), mask=~land_mask_2d)
    cf2 = ax2.contourf(gx, gy, z_days_m, levels=np.linspace(80, 240, 17), cmap="PuBuGn", extend="both", zorder=2)
    _draw_geojson_provinces(ax2, gj, facecolor="none", edgecolor="#222", linewidth=0.5, zorder=4)
    sc = ax2.scatter(
        df["longitude"], df["latitude"],
        s=30 + 60 * df["precip_seasonality_index"],
        c=df["precip_seasonality_index"], cmap="YlOrRd", edgecolor="#111", linewidth=0.5, alpha=0.9, zorder=6,
    )
    _add_sovereignty_annotations(ax2)
    ax2.set_title("B. Số ngày mưa/năm (≥ 1 mm) & Chỉ số mùa vụ mưa (SI)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Kinh độ (°E)")
    ax2.set_xlim(101.8, 117.2)
    ax2.set_ylim(7.2, 23.6)
    ax2.set_aspect("equal", adjustable="box")
    cb2 = fig.colorbar(cf2, ax=ax2, fraction=0.038, pad=0.03)
    cb2.set_label("Số ngày mưa / năm (ngày)")

    fig.suptitle("Phân Bố Mưa & Tính Mùa Vụ Khí Hậu Việt Nam (2010–2024)", fontsize=14, fontweight="bold", y=0.96)
    fig.text(0.5, 0.02, "Nguồn: Open-Meteo ERA5 (63 tỉnh/thành) | Đầy đủ ranh giới QĐ. Hoàng Sa & QĐ. Trường Sa.", ha="center", fontsize=9, color="#444")
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _compute_isobar_geojson(
    lons: np.ndarray,
    lats: np.ndarray,
    mslp: np.ndarray,
) -> dict:
    """Compute smooth MSLP isobar contour lines as GeoJSON FeatureCollection."""
    lon_g = np.linspace(101.5, 117.5, 85)
    lat_g = np.linspace(7.0, 23.8, 90)
    gx, gy = np.meshgrid(lon_g, lat_g)
    z = _interpolate_synoptic_pressure(lons, lats, mslp, gx, gy)

    fig, ax = plt.subplots()
    levels = np.arange(1000.0, 1026.0, 1.0)
    cs = ax.contour(gx, gy, z, levels=levels)
    features = []
    for level_val, segs in zip(cs.levels, cs.allsegs):
        for seg in segs:
            if len(seg) < 4:
                continue
            coords = [[round(float(x), 3), round(float(y), 3)] for x, y in seg]
            features.append(
                {
                    "type": "Feature",
                    "properties": {"pressure_hpa": round(float(level_val), 1)},
                    "geometry": {"type": "LineString", "coordinates": coords},
                }
            )
    plt.close(fig)
    return {"type": "FeatureCollection", "features": features}


def build_interactive_vietnam_weather_map(
    monthly_clim: pd.DataFrame,
    city_profiles: pd.DataFrame,
    city_meta: pd.DataFrame,
    geojson_path: Path,
    out_html_path: Path,
) -> Path:
    """Create a standalone zoomable Leaflet interactive Vietnam weather map (63 provinces + Hoang Sa + Truong Sa)."""
    with open(geojson_path, encoding="utf-8") as f:
        gj = json.load(f)

    # Round GeoJSON coordinates to 3 decimals (~110m precision) to keep HTML light & super fast
    def _round_coords(c):
        if isinstance(c[0], (int, float)):
            return [round(c[0], 3), round(c[1], 3)]
        return [_round_coords(sub) for sub in c]

    slim_features = []
    for feat in gj["features"]:
        slim_features.append(
            {
                "type": "Feature",
                "properties": feat["properties"],
                "geometry": {
                    "type": feat["geometry"]["type"],
                    "coordinates": _round_coords(feat["geometry"]["coordinates"]),
                },
            }
        )
    slim_gj = {"type": "FeatureCollection", "features": slim_features}

    merged = monthly_clim.merge(city_meta, on="city_id", how="left")

    # Build period payloads: ALL, DJF, MAM, JJA, SON, M1..M12
    periods: list[tuple[str, str, list[int]]] = [
        ("ALL", "Trung bình năm", list(range(1, 13))),
        ("DJF", "Mùa Đông (12–02)", [12, 1, 2]),
        ("MAM", "Mùa Xuân (03–05)", [3, 4, 5]),
        ("JJA", "Mùa Hè (06–08)", [6, 7, 8]),
        ("SON", "Mùa Thu (09–11)", [9, 10, 11]),
    ] + [(f"M{m:02d}", f"Tháng {m:02d}", [m]) for m in range(1, 13)]

    weather_by_period = {}
    isobars_by_period = {}

    for pkey, plabel, months in periods:
        sub = merged[merged["month"].isin(months)]
        # For rainfall: annual/seasonal sum across the selected months
        agg = sub.groupby("city_id", as_index=False).agg(
            geojson_name=("geojson_name", "first"),
            province_name=("province_name", "first"),
            display_name=("display_name", "first"),
            region=("region", "first"),
            elevation=("elevation", "first"),
            lat=("latitude", "first"),
            lon=("longitude", "first"),
            temp_mean=("temp_mean", "mean"),
            temp_min=("temp_min", "mean"),
            temp_max=("temp_max", "mean"),
            precip_mm=("precip_mm", "sum"),
            rain_days=("rain_days", "sum"),
            humidity_mean=("humidity_mean", "mean"),
            wind_speed_max=("wind_speed_max", "mean"),
            wind_speed_mean=("wind_speed_mean", "mean"),
            u=("u_wind_mean", "mean"),
            v=("v_wind_mean", "mean"),
            pressure_msl=("pressure_msl_mean", "mean"),
            cloud_cover=("cloud_cover_mean", "mean"),
        )
        # Meteorological wind direction from u, v
        wdir = np.mod(np.degrees(np.arctan2(-agg["u"], -agg["v"])), 360.0)
        agg["wind_dir"] = wdir

        by_gname = {}
        for _, r in agg.iterrows():
            by_gname[r["geojson_name"]] = {
                "city_id": r["city_id"],
                "province": r["province_name"],
                "city": r["display_name"],
                "region": r["region"],
                "elevation": round(float(r["elevation"]), 1),
                "lat": round(float(r["lat"]), 2),
                "lon": round(float(r["lon"]), 2),
                "temp_mean": round(float(r["temp_mean"]), 2),
                "temp_min": round(float(r["temp_min"]), 2),
                "temp_max": round(float(r["temp_max"]), 2),
                "precip_mm": round(float(r["precip_mm"]), 1),
                "rain_days": round(float(r["rain_days"]), 1),
                "humidity": round(float(r["humidity_mean"]), 1),
                "wind_max": round(float(r["wind_speed_max"]), 1),
                "wind_mean": round(float(r["wind_speed_mean"]), 1),
                "wind_dir": round(float(r["wind_dir"]), 1),
                "u": round(float(r["u"]), 2),
                "v": round(float(r["v"]), 2),
                "pressure_msl": round(float(r["pressure_msl"]), 1),
                "cloud_cover": round(float(r["cloud_cover"]), 1),
            }
        weather_by_period[pkey] = {
            "label": plabel,
            "provinces": by_gname,
        }
        isobars_by_period[pkey] = _compute_isobar_geojson(
            agg["lon"].to_numpy(), agg["lat"].to_numpy(), agg["pressure_msl"].to_numpy()
        )

    period_options_html = "\n".join(
        f'<option value="{pkey}">{plabel}</option>' for pkey, plabel, _ in periods
    )

    html_content = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bản Đồ Thời Tiết Việt Nam (ERA5 2010–2024) — Hoàng Sa & Trường Sa</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; padding: 0; height: 100%; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #dbeafe; }}
    #map {{ width: 100%; height: 100%; background: linear-gradient(180deg, #dbeafe 0%, #bfdbfe 100%); }}
    .control-panel {{
      position: absolute; top: 12px; left: 54px; z-index: 1000;
      background: rgba(255, 255, 255, 0.95); backdrop-filter: blur(8px);
      border-radius: 10px; padding: 12px 14px; width: 310px;
      box-shadow: 0 6px 22px rgba(15, 23, 42, 0.18); border: 1px solid #cbd5e1;
    }}
    .control-panel h2 {{ margin: 0 0 6px; font-size: 14px; color: #0f172a; }}
    .control-panel .sub {{ font-size: 11px; color: #475569; margin-bottom: 10px; }}
    .ctrl-group {{ margin-bottom: 8px; }}
    .ctrl-group label {{ display: block; font-size: 11px; font-weight: 600; color: #334155; margin-bottom: 3px; }}
    .ctrl-group select {{
      width: 100%; padding: 6px 8px; border-radius: 6px; border: 1px solid #94a3b8;
      font-size: 12px; background: #fff;
    }}
    .toggles {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: #1e293b; margin-top: 6px; }}
    .toggles label {{ display: flex; align-items: center; gap: 6px; cursor: pointer; }}
    .info-box {{
      position: absolute; top: 12px; right: 12px; z-index: 1000;
      background: rgba(255, 255, 255, 0.96); backdrop-filter: blur(8px);
      border-radius: 10px; padding: 12px 14px; width: 290px;
      box-shadow: 0 6px 22px rgba(15, 23, 42, 0.18); border: 1px solid #cbd5e1;
      font-size: 12px; color: #1e293b;
    }}
    .info-box h3 {{ margin: 0 0 4px; font-size: 14px; color: #0f172a; }}
    .info-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px; margin-top: 8px; }}
    .stat-card {{ background: #f8fafc; border-radius: 6px; padding: 5px 7px; border: 1px solid #e2e8f0; }}
    .stat-card .k {{ font-size: 10px; color: #64748b; }}
    .stat-card .v {{ font-size: 12.5px; font-weight: 700; color: #0f172a; }}
    .legend {{
      position: absolute; bottom: 20px; right: 12px; z-index: 1000;
      background: rgba(255, 255, 255, 0.95); border-radius: 8px; padding: 10px 12px;
      box-shadow: 0 4px 14px rgba(15, 23, 42, 0.15); border: 1px solid #cbd5e1;
      font-size: 11px; min-width: 210px;
    }}
    .legend-bar {{ height: 12px; border-radius: 4px; margin: 5px 0; border: 1px solid #94a3b8; }}
    .legend-labels {{ display: flex; justify-content: space-between; font-weight: 600; color: #334155; }}
    .island-badge {{
      background: #fff8dc; border: 1.5px solid #b91c1c; color: #991b1b;
      font-weight: 700; font-size: 11px; padding: 2px 6px; border-radius: 5px;
      white-space: nowrap; box-shadow: 0 2px 6px rgba(0,0,0,0.18);
    }}
    .isobar-lbl {{
      background: rgba(255,255,255,0.75); color: #111827; font-size: 10px; font-weight: 700;
      padding: 0 3px; border-radius: 3px; border: 1px solid rgba(0,0,0,0.2);
    }}
  </style>
</head>
<body>
  <div id="map"></div>

  <div class="control-panel">
    <h2>Bản Đồ Khí Tượng Việt Nam</h2>
    <div class="sub">ERA5 2010–2024 • 63 tỉnh/thành • Hoàng Sa &amp; Trường Sa</div>
    <div class="ctrl-group">
      <label for="metricSelect">Biến khí tượng hiển thị:</label>
      <select id="metricSelect">
        <option value="temp_mean">Nhiệt độ trung bình (°C)</option>
        <option value="precip_mm">Lượng mưa (mm)</option>
        <option value="rain_days">Số ngày mưa ≥ 1mm (ngày)</option>
        <option value="humidity">Độ ẩm tương đối (%)</option>
        <option value="wind_max">Tốc độ gió cực đại TB (km/h)</option>
        <option value="pressure_msl">Áp suất mực biển MSLP (hPa)</option>
        <option value="cloud_cover">Độ che phủ mây (%)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label for="periodSelect">Giai đoạn / Mùa:</label>
      <select id="periodSelect">
        {period_options_html}
      </select>
    </div>
    <div class="toggles">
      <label><input type="checkbox" id="toggleIsobars" checked /> Đường đẳng áp (Isobars hPa)</label>
      <label><input type="checkbox" id="toggleWind" checked /> Vector hướng gió (10m)</label>
      <label><input type="checkbox" id="toggleTiles" checked /> Bản đồ nền (OSM / Carto)</label>
    </div>
  </div>

  <div class="info-box" id="infoBox">
    <h3>Di chuột hoặc bấm vào tỉnh</h3>
    <div style="color:#64748b;">Zoom/kéo tự do để xem chi tiết từng tỉnh thành, đường đẳng áp, hướng gió và hai quần đảo Hoàng Sa, Trường Sa.</div>
  </div>

  <div class="legend" id="legendBox">
    <div id="legendTitle" style="font-weight:700;color:#0f172a;">Nhiệt độ TB (°C)</div>
    <div id="legendBar" class="legend-bar"></div>
    <div class="legend-labels"><span id="legMin">-</span><span id="legMid">-</span><span id="legMax">-</span></div>
  </div>

  <script>
    const GEOJSON_DATA = {json.dumps(slim_gj, ensure_ascii=False)};
    const WEATHER_DATA = {json.dumps(weather_by_period, ensure_ascii=False)};
    const ISOBAR_DATA = {json.dumps(isobars_by_period, ensure_ascii=False)};

    const METRIC_META = {{
      temp_mean: {{ label: "Nhiệt độ trung bình (°C)", unit: "°C", colors: ["#2166ac", "#67a9cf", "#fee08b", "#fc8d59", "#d73027"] }},
      precip_mm: {{ label: "Tổng lượng mưa (mm)", unit: "mm", colors: ["#ffffcc", "#a1dab4", "#41b6c4", "#225ea8", "#4a1486"] }},
      rain_days: {{ label: "Số ngày mưa ≥ 1mm", unit: "ngày", colors: ["#f7fbff", "#9ecae1", "#4292c6", "#08519c", "#08306b"] }},
      humidity: {{ label: "Độ ẩm trung bình (%)", unit: "%", colors: ["#fef0d9", "#bae4bc", "#7bccc4", "#43a2ca", "#0868ac"] }},
      wind_max: {{ label: "Gió cực đại TB (km/h)", unit: "km/h", colors: ["#f7fcf5", "#addd8e", "#feb24c", "#f03b20", "#800026"] }},
      pressure_msl: {{ label: "Áp suất MSLP (hPa)", unit: "hPa", colors: ["#2b83ba", "#abdda4", "#ffffbf", "#fdae61", "#d7191c"] }},
      cloud_cover: {{ label: "Độ che phủ mây (%)", unit: "%", colors: ["#fff7bc", "#d9d9d9", "#969696", "#525252", "#252525"] }}
    }};

    function hexToRgb(h) {{
      const n = parseInt(h.slice(1), 16);
      return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }}
    function interpolateColor(colors, t) {{
      t = Math.max(0, Math.min(1, t));
      const idx = t * (colors.length - 1);
      const i = Math.floor(idx);
      const f = idx - i;
      if (i >= colors.length - 1) return colors[colors.length - 1];
      const c1 = hexToRgb(colors[i]), c2 = hexToRgb(colors[i + 1]);
      const r = Math.round(c1[0] + f * (c2[0] - c1[0]));
      const g = Math.round(c1[1] + f * (c2[1] - c1[1]));
      const b = Math.round(c1[2] + f * (c2[2] - c1[2]));
      return `rgb(${{r}},${{g}},${{b}})`;
    }}
    function compassDir(deg) {{
      const dirs = ["Bắc (N)", "Đông Bắc (NE)", "Đông (E)", "Đông Nam (SE)", "Nam (S)", "Tây Nam (SW)", "Tây (W)", "Tây Bắc (NW)"];
      return dirs[Math.round(deg / 45) % 8];
    }}

    const map = L.map("map", {{ zoomControl: true, minZoom: 4, maxZoom: 12 }}).setView([15.8, 108.6], 6);
    const tileLayer = L.tileLayer("https://{{s}}.basemaps.cartocdn.com/light_nolabels/{{z}}/{{x}}/{{y}}{{r}}.png", {{
      attribution: "&copy; OpenStreetMap &copy; CARTO | ERA5 Weather Analysis",
      opacity: 0.72
    }}).addTo(map);

    let provinceLayer = null;
    let isobarLayer = L.layerGroup().addTo(map);
    let windLayer = L.layerGroup().addTo(map);
    let islandLabels = L.layerGroup().addTo(map);

    // Fixed sovereignty labels for Hoang Sa & Truong Sa
    L.marker([16.5, 112.0], {{
      icon: L.divIcon({{ className: "", html: '<div class="island-badge">QĐ. Hoàng Sa (Đà Nẵng)</div>', iconSize: [145, 22] }})
    }}).bindPopup("<b>Quần đảo Hoàng Sa</b><br/>Trực thuộc TP. Đà Nẵng, Việt Nam").addTo(islandLabels);

    L.marker([10.0, 114.2], {{
      icon: L.divIcon({{ className: "", html: '<div class="island-badge">QĐ. Trường Sa (Khánh Hòa)</div>', iconSize: [155, 22] }})
    }}).bindPopup("<b>Quần đảo Trường Sa</b><br/>Trực thuộc tỉnh Khánh Hòa, Việt Nam").addTo(islandLabels);

    function renderInfo(d) {{
      if (!d) return;
      document.getElementById("infoBox").innerHTML = `
        <h3>${{d.province}} (${{d.city}})</h3>
        <div style="font-size:11px;color:#475569;">Vùng: <b>${{d.region}}</b> • Độ cao: <b>${{d.elevation}} m</b></div>
        <div class="info-grid">
          <div class="stat-card"><div class="k">Nhiệt độ TB</div><div class="v">${{d.temp_mean}} °C</div></div>
          <div class="stat-card"><div class="k">Biên nhiệt T_min–T_max</div><div class="v">${{d.temp_min}} – ${{d.temp_max}} °C</div></div>
          <div class="stat-card"><div class="k">Lượng mưa</div><div class="v">${{d.precip_mm}} mm</div></div>
          <div class="stat-card"><div class="k">Số ngày mưa ≥ 1mm</div><div class="v">${{d.rain_days}} ngày</div></div>
          <div class="stat-card"><div class="k">Độ ẩm TB</div><div class="v">${{d.humidity}} %</div></div>
          <div class="stat-card"><div class="k">Gió cực đại TB</div><div class="v">${{d.wind_max}} km/h</div></div>
          <div class="stat-card"><div class="k">Hướng gió thịnh hành</div><div class="v">${{d.wind_dir}}° ${{compassDir(d.wind_dir)}}</div></div>
          <div class="stat-card"><div class="k">Áp suất / Mây</div><div class="v">${{d.pressure_msl}} hPa / ${{d.cloud_cover}}%</div></div>
        </div>
      `;
    }}

    function updateMap() {{
      const metric = document.getElementById("metricSelect").value;
      const period = document.getElementById("periodSelect").value;
      const showIso = document.getElementById("toggleIsobars").checked;
      const showWind = document.getElementById("toggleWind").checked;

      const pdata = WEATHER_DATA[period].provinces;
      const meta = METRIC_META[metric];
      const vals = Object.values(pdata).map(d => d[metric]);
      const vmin = Math.min(...vals);
      const vmax = Math.max(...vals);
      const vmid = (vmin + vmax) / 2;

      document.getElementById("legendTitle").textContent = `${{meta.label}} — ${{WEATHER_DATA[period].label}}`;
      document.getElementById("legendBar").style.background = `linear-gradient(90deg, ${{meta.colors.join(",")}})`;
      document.getElementById("legMin").textContent = vmin.toFixed(1);
      document.getElementById("legMid").textContent = vmid.toFixed(1);
      document.getElementById("legMax").textContent = vmax.toFixed(1);

      if (provinceLayer) map.removeLayer(provinceLayer);
      provinceLayer = L.geoJSON(GEOJSON_DATA, {{
        style: function(feat) {{
          const props = feat.properties || {{}};
          if (props.Note) {{
            return {{ fillColor: "#fde68a", color: "#b91c1c", weight: 1.5, fillOpacity: 0.78 }};
          }}
          const d = pdata[props.Name];
          const val = d ? d[metric] : vmin;
          const t = vmax > vmin ? (val - vmin) / (vmax - vmin) : 0.5;
          return {{ fillColor: interpolateColor(meta.colors, t), color: "#1e293b", weight: 0.9, fillOpacity: 0.82 }};
        }},
        onEachFeature: function(feat, layer) {{
          const props = feat.properties || {{}};
          if (props.Note) {{
            layer.bindTooltip(props.Note, {{ sticky: true }});
            return;
          }}
          const d = pdata[props.Name];
          if (d) {{
            layer.bindTooltip(`<b>${{d.province}}</b>: ${{d[metric]}} ${{meta.unit}}`, {{ sticky: true }});
            layer.on("mouseover", () => {{ layer.setStyle({{ weight: 2.2, color: "#000" }}); renderInfo(d); }});
            layer.on("mouseout", () => {{ provinceLayer.resetStyle(layer); }});
            layer.on("click", () => renderInfo(d));
          }}
        }}
      }}).addTo(map);

      // Update Isobars
      isobarLayer.clearLayers();
      if (showIso) {{
        const iso = ISOBAR_DATA[period];
        L.geoJSON(iso, {{
          style: {{ color: "#111827", weight: 1.3, opacity: 0.78, dashArray: "4 2" }},
          onEachFeature: function(feat, layer) {{
            const coords = feat.geometry.coordinates;
            if (coords.length > 4) {{
              const mid = coords[Math.floor(coords.length / 2)];
              L.marker([mid[1], mid[0]], {{
                interactive: false,
                icon: L.divIcon({{ className: "", html: `<span class="isobar-lbl">${{feat.properties.pressure_hpa}}</span>` }})
              }}).addTo(isobarLayer);
            }}
          }}
        }}).addTo(isobarLayer);
      }}

      // Update Wind vectors (rotated SVG arrows proportional to wind direction)
      windLayer.clearLayers();
      if (showWind) {{
        Object.values(pdata).forEach(d => {{
          // Meteorological wind_dir = FROM direction; arrow points TO direction = wind_dir + 180
          const arrowRot = (d.wind_dir + 180) % 360;
          const svg = `<svg width="20" height="20" viewBox="0 0 20 20" style="transform:rotate(${{arrowRot}}deg);">
            <line x1="10" y1="17" x2="10" y2="4" stroke="#0f172a" stroke-width="1.8" stroke-linecap="round"/>
            <polygon points="10,2 6.5,7.5 13.5,7.5" fill="#0f172a"/>
          </svg>`;
          L.marker([d.lat, d.lon], {{
            interactive: false,
            icon: L.divIcon({{ className: "", html: svg, iconSize: [20, 20], iconAnchor: [10, 10] }})
          }}).addTo(windLayer);
        }});
      }}
    }}

    document.getElementById("metricSelect").addEventListener("change", updateMap);
    document.getElementById("periodSelect").addEventListener("change", updateMap);
    document.getElementById("toggleIsobars").addEventListener("change", updateMap);
    document.getElementById("toggleWind").addEventListener("change", updateMap);
    document.getElementById("toggleTiles").addEventListener("change", (e) => {{
      if (e.target.checked) tileLayer.addTo(map);
      else map.removeLayer(tileLayer);
    }});

    updateMap();
  </script>
</body>
</html>
"""
    out_html_path.parent.mkdir(parents=True, exist_ok=True)
    out_html_path.write_text(html_content, encoding="utf-8")
    return out_html_path
