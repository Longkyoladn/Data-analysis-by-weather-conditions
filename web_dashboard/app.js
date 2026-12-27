/* Interactive Light-Mode Operational Weather Dashboard
 * Loads real processed ERA5 bundle ONCE (~2 MB) -> 60 FPS WebGL GIS + Animated Wind + 3D ECharts-GL
 */

const VN_BOUNDS = [[100.2, 5.8], [119.2, 24.6]];
const VN_CENTER = [108.9, 15.65];
const VN_ZOOM = 4.75;

const REGION_VIEWS = {
  "Tây Bắc Bộ": { center: [104.0, 21.55], zoom: 6.8 },
  "Đông Bắc Bộ": { center: [106.1, 21.95], zoom: 6.8 },
  "Đồng bằng sông Hồng": { center: [106.0, 20.85], zoom: 7.5 },
  "Bắc Trung Bộ": { center: [106.2, 18.25], zoom: 6.6 },
  "Nam Trung Bộ": { center: [109.4, 13.75], zoom: 6.4 },
  "Tây Nguyên": { center: [108.1, 13.40], zoom: 6.8 },
  "Đông Nam Bộ": { center: [106.9, 11.15], zoom: 7.4 },
  "Đồng bằng sông Cửu Long": { center: [105.7, 10.00], zoom: 7.2 },
};

const SEASON_TEXT = {
  12: "Mùa Đông · Gió mùa Đông Bắc", 1: "Mùa Đông · Gió mùa Đông Bắc", 2: "Mùa Đông · Mưa phùn Bắc Bộ",
  3: "Mùa Xuân · Chuyển mùa", 4: "Mùa Xuân · Nắng nóng dần", 5: "Mùa Xuân · Bắt đầu mưa Nam Bộ",
  6: "Mùa Hè · Gió mùa Tây Nam", 7: "Mùa Hè · Cao điểm nắng nóng", 8: "Mùa Hè · Mưa dông diện rộng",
  9: "Mùa Thu · Khởi đầu mưa Trung Bộ", 10: "Mùa Thu · Cao điểm mưa bão Trung Bộ", 11: "Mùa Thu · Mưa lớn Nam Trung Bộ",
};

// Scientific Light-Mode Color Ramps matching EDA figures (eda01 & eda10!)
const SCALES = {
  precip: ["#f0f9ff", "#bae6fd", "#38bdf8", "#0284c7", "#1d4ed8", "#7c3aed"],
  temp: ["#1d4ed8", "#60a5fa", "#fde68a", "#fb923c", "#ea580c", "#b91c1c"],
  humidity: ["#f0f7ff", "#bfdbfe", "#60a5fa", "#2563eb", "#1e40af", "#172554"],
  wind: ["#f5f5dc", "#fde68a", "#f59e0b", "#ea580c", "#b91c1c", "#7f1d1d"],
  pressure: ["#4338ca", "#3b82f6", "#38bdf8", "#a7f3d0", "#fde68a", "#f59e0b"],
  cloud: ["#f8fafc", "#cbd5e1", "#94a3b8", "#64748b", "#334155"],
  delta: ["#1d4ed8", "#60a5fa", "#f8fafc", "#fb923c", "#dc2626"],
};

const CLUSTER_COLORS = {
  0: "#0284c7",
  1: "#d97706",
  2: "#6366f1",
  3: "#0d9488",
  4: "#e11d48",
};

const LAYER_CONFIGS = {
  monthly: [
    { key: "precip_mm", label: "Lượng mưa tháng", unit: "mm", scale: "precip" },
    { key: "temp_mean", label: "Nhiệt độ trung bình", unit: "°C", scale: "temp" },
    { key: "temp_max", label: "Nhiệt độ cao nhất", unit: "°C", scale: "temp" },
    { key: "humidity_mean", label: "Độ ẩm tương đối", unit: "%", scale: "humidity" },
    { key: "wind_speed_max", label: "Tốc độ gió cực đại", unit: "m/s", scale: "wind" },
    { key: "pressure_msl_mean", label: "Áp suất mực biển", unit: "hPa", scale: "pressure" },
    { key: "cloud_cover_mean", label: "Độ che phủ mây", unit: "%", scale: "cloud" },
    { key: "rain_days", label: "Số ngày mưa / tháng", unit: "ngày", scale: "precip" },
  ],
  event: [
    { key: "precipitation_sum", label: "Lượng mưa ngày", unit: "mm", scale: "precip" },
    { key: "temperature_mean", label: "Nhiệt độ trung bình", unit: "°C", scale: "temp" },
    { key: "temperature_max", label: "Nhiệt độ cao nhất", unit: "°C", scale: "temp" },
    { key: "relative_humidity_mean", label: "Độ ẩm tương đối", unit: "%", scale: "humidity" },
    { key: "wind_speed_max", label: "Tốc độ gió cực đại", unit: "km/h", scale: "wind" },
    { key: "pressure_mean", label: "Khí áp bề mặt", unit: "hPa", scale: "pressure" },
    { key: "cloud_cover_mean", label: "Độ che phủ mây", unit: "%", scale: "cloud" },
  ],
  period: [
    { key: "precip_annual_mean_mm", label: "Lượng mưa năm", unit: "mm/năm", scale: "precip" },
    { key: "temp_mean_annual", label: "Nhiệt độ TB năm", unit: "°C", scale: "temp" },
    { key: "humidity_mean_annual", label: "Độ ẩm TB năm", unit: "%", scale: "humidity" },
    { key: "heavy_rain_days_per_year", label: "Số ngày mưa lớn", unit: "ngày", scale: "precip" },
    { key: "wind_speed_max_mean", label: "Tốc độ gió cực đại TB", unit: "km/h", scale: "wind" },
    { key: "solar_radiation_daily_mean_mj", label: "Bức xạ mặt trời", unit: "MJ/m²", scale: "temp" },
  ],
  cluster: [
    { key: "cluster_id", label: "5 Cụm khí hậu tự nhiên", unit: "", scale: "cluster" },
  ],
};

// Global Application State
let DATA = null;
let CITY_BY_ID = {};
let CITY_BY_GEO = {};
let MONTHLY_BY_KEY = {};
let PERIOD_BY_KEY = {};
let EVENT_BY_ID = {};

const STATE = {
  theme: "weather", // "weather" (soft Apple-Weather slate blue) | "light"
  tab: "map",
  mode: "monthly",
  layer: "precip_mm",
  month: 10,
  eventId: "storm_2024",
  period: "2020-2024",
  opacity: 0.80,
  showWindFlow: true,
  showStations: true,
  showAlerts: true,
  selectedCity: "da_nang",
  subInspector: "wind",
  playing: false,
  playTimer: null,
  autoRotate3D: false,
  cmpCities: ["ha_noi", "da_nang", "tp_hcm", "lam_dong"],
};

let map = null;
let mapReady = false;
let windAnimId = null;
let windParticles = [];
let windFieldPoints = [];
let windGrid = null; // Pre-computed 36x36 O(1) lookup grid -> ~0% CPU!
const WIND_GRID_N = 36;
const WIND_LON_MIN = 100.5, WIND_LON_MAX = 118.5;
const WIND_LAT_MIN = 6.5, WIND_LAT_MAX = 24.0;
const CHARTS = {};

// ---------------------------------------------------------------------------
// Color Interpolation Utilities
// ---------------------------------------------------------------------------

function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

function interpColor(scaleArr, t) {
  const clamped = Math.max(0, Math.min(1, t));
  const n = scaleArr.length - 1;
  const pos = clamped * n;
  const idx = Math.min(n - 1, Math.floor(pos));
  const frac = pos - idx;
  const c1 = hexToRgb(scaleArr[idx]);
  const c2 = hexToRgb(scaleArr[idx + 1]);
  const r = Math.round(c1[0] + (c2[0] - c1[0]) * frac);
  const g = Math.round(c1[1] + (c2[1] - c1[1]) * frac);
  const b = Math.round(c1[2] + (c2[2] - c1[2]) * frac);
  return `rgb(${r},${g},${b})`;
}

function getChartTheme() {
  const dark = STATE.theme === "weather";
  return {
    dark,
    text: dark ? "#e2edf8" : "#334155",
    strong: dark ? "#f8fafc" : "#0f172a",
    muted: dark ? "#b4cde6" : "#64748b",
    axisLine: dark ? "rgba(196,224,255,0.32)" : "#cbd5e1",
    gridLine: dark ? "rgba(196,224,255,0.14)" : "#eef2f6",
    polarLine: dark ? "rgba(196,224,255,0.22)" : "#e2e8f0",
    tooltipBg: dark ? "rgba(18, 34, 56, 0.94)" : "#ffffff",
    tooltipBorder: dark ? "rgba(125, 211, 252, 0.38)" : "#cbd5e1",
    bg3d: dark ? "rgba(20, 37, 60, 0.0)" : "#ffffff",
    radarSplit: dark ? ["rgba(255,255,255,0.04)", "rgba(255,255,255,0.09)"] : ["#f8fafc", "#ffffff"],
    cmBorder: dark ? "#243e5d" : "#ffffff",
    barMuted: dark ? "rgba(180, 205, 230, 0.45)" : "#94a3b8",
    windStroke: dark ? "rgba(232, 246, 255, 0.72)" : "rgba(15, 42, 82, 0.56)",
    skyAccent: dark ? "#56ccf2" : "#0284c7",
    amberAccent: dark ? "#fbbf24" : "#d97706",
    redAccent: dark ? "#fca5a5" : "#b91c1c",
    greenAccent: dark ? "#34d399" : "#059669",
  };
}

function applyMapTheme() {
  if (!map || !mapReady) return;
  const dark = STATE.theme === "weather";
  const layers = map.getStyle()?.layers || [];
  for (const l of layers) {
    const id = l.id.toLowerCase();
    if (l.type === "background") {
      try { map.setPaintProperty(l.id, "background-color", dark ? "#335073" : "#f2f5f8"); } catch (_) {}
    } else if (l.type === "fill" && id.includes("water")) {
      try { map.setPaintProperty(l.id, "fill-color", dark ? "#233d5c" : "#dceefb"); } catch (_) {}
    } else if (l.type === "fill" && (id.includes("land") || id.includes("park") || id.includes("earth") || id.includes("building"))) {
      try { map.setPaintProperty(l.id, "fill-color", dark ? "#38577a" : "#edf1f5"); } catch (_) {}
    } else if (l.type === "line" && !id.startsWith("provinces") && !id.startsWith("island")) {
      try { map.setPaintProperty(l.id, "line-color", dark ? "#4c6d92" : "#d8e0e8"); } catch (_) {}
    }
  }
  try {
    map.setPaintProperty("provinces-outline", "line-color", dark ? "#dbeafe" : "#334155");
    map.setPaintProperty("provinces-outline", "line-opacity", dark ? 0.55 : 0.72);
    map.setPaintProperty("provinces-selected", "line-color", dark ? "#7dd3fc" : "#0284c7");
    map.setPaintProperty("island-lines-layer", "line-color", dark ? "#fda4af" : "#be123c");
    map.setPaintProperty("stations-dots", "circle-stroke-color", ["case", ["==", ["get", "is_selected"], true], "#ffffff", dark ? "#1d3552" : "#0f172a"]);
  } catch (_) {}
}

function getOrCreateChart(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (!CHARTS[id]) {
    CHARTS[id] = echarts.init(el);
  }
  return CHARTS[id];
}

// ---------------------------------------------------------------------------
// Data Slice Computation (Instant Client-Side)
// ---------------------------------------------------------------------------

function getCurrentLayerSpec() {
  const list = LAYER_CONFIGS[STATE.mode] || LAYER_CONFIGS.monthly;
  return list.find((x) => x.key === STATE.layer) || list[0];
}

function computeActiveSlice() {
  const rows = [];
  if (STATE.mode === "monthly") {
    for (const c of DATA.cities) {
      const m = MONTHLY_BY_KEY[`${c.city_id}_${STATE.month}`] || {};
      rows.push({ ...c, ...m });
    }
  } else if (STATE.mode === "event") {
    const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
    const snapMap = {};
    for (const r of ev.snapshot) snapMap[r.city_id] = r;
    for (const c of DATA.cities) {
      rows.push({ ...c, ...(snapMap[c.city_id] || {}) });
    }
  } else if (STATE.mode === "period") {
    for (const c of DATA.cities) {
      if (STATE.period === "delta") {
        const pOld = PERIOD_BY_KEY[`${c.city_id}_2010-2014`] || {};
        const pNew = PERIOD_BY_KEY[`${c.city_id}_2020-2024`] || {};
        const diff = {};
        for (const k of Object.keys(pNew)) {
          if (typeof pNew[k] === "number" && typeof pOld[k] === "number") {
            diff[k] = +(pNew[k] - pOld[k]).toFixed(2);
          }
        }
        rows.push({ ...c, ...diff });
      } else {
        const p = PERIOD_BY_KEY[`${c.city_id}_${STATE.period}`] || {};
        rows.push({ ...c, ...p });
      }
    }
  } else {
    for (const c of DATA.cities) rows.push({ ...c });
  }
  return rows;
}

function computeCapAlerts(rows) {
  const alerts = [];
  if (STATE.mode === "monthly") {
    const heavy = rows.filter((r) => (r.precip_mm || 0) >= 300).sort((a, b) => b.precip_mm - a.precip_mm);
    if (heavy.length) {
      alerts.push({
        cls: "pill-red",
        text: `Mưa lớn mùa: ${heavy.length} tỉnh · Đỉnh ${heavy[0].province_name} (${heavy[0].precip_mm.toFixed(0)} mm)`,
        cityId: heavy[0].city_id,
        ids: new Set(heavy.map((x) => x.city_id)),
      });
    }
    const hot = rows.filter((r) => (r.temp_max || 0) >= 33).sort((a, b) => b.temp_max - a.temp_max);
    if (hot.length) {
      alerts.push({
        cls: "pill-amber",
        text: `Nền nhiệt cao: ${hot.length} tỉnh · Đỉnh ${hot[0].province_name} (${hot[0].temp_max.toFixed(1)}°C)`,
        cityId: hot[0].city_id,
        ids: new Set(hot.map((x) => x.city_id)),
      });
    }
    const hum = rows.filter((r) => (r.humidity_mean || 0) >= 85).sort((a, b) => b.humidity_mean - a.humidity_mean);
    if (hum.length) {
      alerts.push({
        cls: "pill-sky",
        text: `Độ ẩm cao: ${hum.length} tỉnh · Đỉnh ${hum[0].province_name} (${hum[0].humidity_mean.toFixed(1)}%)`,
        cityId: hum[0].city_id,
        ids: new Set(hum.map((x) => x.city_id)),
      });
    }
  } else if (STATE.mode === "event") {
    const heavy = rows.filter((r) => (r.precipitation_sum || 0) >= 40).sort((a, b) => b.precipitation_sum - a.precipitation_sum);
    if (heavy.length) {
      alerts.push({
        cls: "pill-red",
        text: `Mưa rất to: ${heavy.length} tỉnh · Đỉnh ${heavy[0].province_name} (${heavy[0].precipitation_sum.toFixed(1)} mm/ngày)`,
        cityId: heavy[0].city_id,
        ids: new Set(heavy.map((x) => x.city_id)),
      });
    }
    const windy = rows.filter((r) => (r.wind_speed_max || 0) >= 28).sort((a, b) => b.wind_speed_max - a.wind_speed_max);
    if (windy.length) {
      alerts.push({
        cls: "pill-red",
        text: `Gió giật mạnh: ${windy.length} tỉnh · Đỉnh ${windy[0].province_name} (${windy[0].wind_speed_max.toFixed(1)} km/h)`,
        cityId: windy[0].city_id,
        ids: new Set(windy.map((x) => x.city_id)),
      });
    }
    const hot = rows.filter((r) => (r.temperature_max || 0) >= 36).sort((a, b) => b.temperature_max - a.temperature_max);
    if (hot.length) {
      alerts.push({
        cls: "pill-amber",
        text: `Nắng nóng gay gắt: ${hot.length} tỉnh · Đỉnh ${hot[0].province_name} (${hot[0].temperature_max.toFixed(1)}°C)`,
        cityId: hot[0].city_id,
        ids: new Set(hot.map((x) => x.city_id)),
      });
    }
    const cold = rows.filter((r) => (r.temperature_min || 99) <= 10).sort((a, b) => a.temperature_min - b.temperature_min);
    if (cold.length) {
      alerts.push({
        cls: "pill-sky",
        text: `Rét đậm rét hại: ${cold.length} tỉnh · Thấp nhất ${cold[0].province_name} (${cold[0].temperature_min.toFixed(1)}°C)`,
        cityId: cold[0].city_id,
        ids: new Set(cold.map((x) => x.city_id)),
      });
    }
  }
  return alerts;
}

// ---------------------------------------------------------------------------
// MapLibre GL Light-Mode Map + Animated Wind Particle Engine
// ---------------------------------------------------------------------------

function initMap() {
  map = new maplibregl.Map({
    container: "vietnamMap",
    style: "https://basemaps.cartocdn.com/gl/positron-nolabels-gl-style/style.json",
    center: VN_CENTER,
    zoom: VN_ZOOM,
    minZoom: 4.3,
    maxZoom: 10.5,
    maxBounds: VN_BOUNDS,
    attributionControl: true,
  });

  map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "top-left");

  map.on("load", () => {
    // Tint ocean softly like eda01 synoptic light blue (#dceefb)
    const waterLayers = map.getStyle().layers.filter((l) => l.id.toLowerCase().includes("water"));
    for (const wl of waterLayers) {
      if (wl.type === "fill") {
        try { map.setPaintProperty(wl.id, "fill-color", "#dceefb"); } catch (_) {}
      }
    }

    map.addSource("provinces", { type: "geojson", data: DATA.geojson });
    map.addLayer({
      id: "provinces-fill",
      type: "fill",
      source: "provinces",
      paint: { "fill-color": "#93c5fd", "fill-opacity": STATE.opacity },
    });
    map.addLayer({
      id: "provinces-outline",
      type: "line",
      source: "provinces",
      paint: { "line-color": "#334155", "line-width": 0.9, "line-opacity": 0.72 },
    });
    map.addLayer({
      id: "provinces-selected",
      type: "line",
      source: "provinces",
      filter: ["==", ["get", "Name"], ""],
      paint: { "line-color": "#0284c7", "line-width": 3.0 },
    });

    // Island polygons subtle crimson outline (Hoàng Sa & Trường Sa)
    const islandFeatures = DATA.islands.map((isl) => {
      const segs = [];
      let cur = [];
      for (let i = 0; i < isl.lons.length; i++) {
        if (isl.lons[i] === null || isl.lats[i] === null) {
          if (cur.length > 1) segs.push(cur);
          cur = [];
        } else {
          cur.push([isl.lons[i], isl.lats[i]]);
        }
      }
      if (cur.length > 1) segs.push(cur);
      return { type: "Feature", properties: { note: isl.note }, geometry: { type: "MultiLineString", coordinates: segs } };
    });
    map.addSource("island-lines", { type: "geojson", data: { type: "FeatureCollection", features: islandFeatures } });
    map.addLayer({
      id: "island-lines-layer",
      type: "line",
      source: "island-lines",
      paint: { "line-color": "#be123c", "line-width": 1.3 },
    });

    // Alert Rings & 63 Station Points
    map.addSource("stations", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
    map.addLayer({
      id: "stations-alert-ring",
      type: "circle",
      source: "stations",
      filter: ["==", ["get", "is_alert"], true],
      paint: {
        "circle-radius": 11,
        "circle-color": "rgba(220, 38, 38, 0.22)",
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#dc2626",
      },
    });
    map.addLayer({
      id: "stations-dots",
      type: "circle",
      source: "stations",
      paint: {
        "circle-radius": ["case", ["==", ["get", "is_selected"], true], 7.5, 4.3],
        "circle-color": ["case", ["==", ["get", "is_selected"], true], "#0284c7", "#ffffff"],
        "circle-stroke-width": ["case", ["==", ["get", "is_selected"], true], 2.5, 1.4],
        "circle-stroke-color": ["case", ["==", ["get", "is_selected"], true], "#ffffff", "#0f172a"],
      },
    });

    // Sovereignty Callout Badges (exact eda01 style!)
    const addBadge = (lngLat, htmlText, className) => {
      const el = document.createElement("div");
      el.className = className;
      el.innerHTML = htmlText;
      new maplibregl.Marker({ element: el, anchor: "center" }).setLngLat(lngLat).addTo(map);
    };
    addBadge([112.15, 16.55], "QĐ. Hoàng Sa<br/>(Đà Nẵng)", "sovereignty-marker");
    addBadge([114.25, 10.25], "QĐ. Trường Sa<br/>(Khánh Hòa)", "sovereignty-marker");
    addBadge([112.8, 13.7], "BIỂN ĐÔNG", "east-sea-label");

    // Interactions: Hover Tooltip & Click-to-Inspect
    const tip = document.getElementById("mapHoverTip");
    const onMove = (e) => {
      const f = e.features && e.features[0];
      if (!f) return;
      const geoName = f.properties.Name || f.properties.geojson_name;
      const city = CITY_BY_GEO[geoName] || CITY_BY_ID[f.properties.city_id];
      if (!city) return;
      map.getCanvas().style.cursor = "pointer";
      const valText = f.properties._val_display || getLiveMetricText(city.city_id);
      tip.innerHTML = `<strong>${city.province_name}</strong> · ${city.region}<br/>${getCurrentLayerSpec().label}: <strong>${valText}</strong><br/><span style="color:var(--ink-muted);font-size:11px;">Nhấn để soi trạm này</span>`;
      tip.style.display = "block";
      tip.style.left = `${Math.min(e.point.x + 14, map.getContainer().clientWidth - 255)}px`;
      tip.style.top = `${Math.max(10, e.point.y - 18)}px`;
    };
    const onLeave = () => {
      map.getCanvas().style.cursor = "";
      tip.style.display = "none";
    };
    const onClick = (e) => {
      const f = e.features && e.features[0];
      if (!f) return;
      const cid = f.properties.city_id || (CITY_BY_GEO[f.properties.Name] && CITY_BY_GEO[f.properties.Name].city_id);
      if (cid) selectCity(cid);
    };
    map.on("mousemove", "provinces-fill", onMove);
    map.on("mouseleave", "provinces-fill", onLeave);
    map.on("click", "provinces-fill", onClick);
    map.on("mousemove", "stations-dots", onMove);
    map.on("mouseleave", "stations-dots", onLeave);
    map.on("click", "stations-dots", onClick);

    map.on("resize", resizeWindCanvas);
    mapReady = true;
    applyMapTheme();
    resizeWindCanvas();
    updateMapAndInspector();
    startWindLoop();
  });
}

let LAST_SLICE_BY_ID = {};
function getLiveMetricText(cid) {
  const row = LAST_SLICE_BY_ID[cid];
  const spec = getCurrentLayerSpec();
  if (!row) return "—";
  if (spec.scale === "cluster") return `Cụm ${row.cluster_id}: ${row.cluster_label}`;
  const v = row[spec.key];
  if (v === null || v === undefined) return "—";
  return `${Number(v).toFixed(spec.unit === "mm" || spec.unit === "mm/năm" ? 0 : 1)} ${spec.unit}`;
}

function updateMapAndInspector() {
  const rows = computeActiveSlice();
  LAST_SLICE_BY_ID = {};
  for (const r of rows) LAST_SLICE_BY_ID[r.city_id] = r;

  const spec = getCurrentLayerSpec();
  const isCluster = spec.scale === "cluster";
  const isDelta = STATE.mode === "period" && STATE.period === "delta";
  const scaleArr = SCALES[isDelta ? "delta" : spec.scale] || SCALES.precip;

  // Alerts
  const alerts = computeCapAlerts(rows);
  const alertIds = new Set();
  for (const a of alerts) for (const id of a.ids) alertIds.add(id);
  renderCapAlertStrip(alerts);

  // Compute min/max & fill colors
  let vmin = 0, vmax = 1;
  const fillMatch = ["match", ["get", "Name"]];
  if (isCluster) {
    for (const r of rows) {
      fillMatch.push(r.geojson_name, CLUSTER_COLORS[r.cluster_id] || "#0284c7");
    }
  } else {
    const vals = rows.map((r) => r[spec.key]).filter((v) => typeof v === "number" && isFinite(v));
    vmin = vals.length ? Math.min(...vals) : 0;
    vmax = vals.length ? Math.max(...vals) : 1;
    if (isDelta) {
      const b = Math.max(Math.abs(vmin), Math.abs(vmax), 0.1);
      vmin = -b; vmax = b;
    }
    if (Math.abs(vmax - vmin) < 1e-6) vmax = vmin + 1;
    for (const r of rows) {
      const v = r[spec.key];
      const t = typeof v === "number" ? (v - vmin) / (vmax - vmin) : 0;
      fillMatch.push(r.geojson_name, interpColor(scaleArr, t));
    }
  }
  fillMatch.push("#cbd5e1");

  // Update floating scientific legend
  updateLegendCard(spec, scaleArr, vmin, vmax, isCluster);

  // Build wind field points for animated flow canvas
  windFieldPoints = [];
  for (const r of rows) {
    let u = r.u_wind_mean;
    let v = r.v_wind_mean;
    if ((u === undefined || u === null) && r.wind_sin !== undefined) {
      const spd = (r.wind_speed_max || 10) / 8.0;
      u = (r.wind_sin || 0) * spd;
      v = (r.wind_cos || 0) * spd;
    }
    if (typeof u === "number" && typeof v === "number" && isFinite(u) && isFinite(v)) {
      windFieldPoints.push({ lon: r.longitude, lat: r.latitude, u, v });
    }
  }
  buildWindGrid();

  // Update MapLibre layers
  if (mapReady) {
    map.setPaintProperty("provinces-fill", "fill-color", fillMatch);
    map.setPaintProperty("provinces-fill", "fill-opacity", STATE.opacity);
    const selCity = CITY_BY_ID[STATE.selectedCity];
    map.setFilter("provinces-selected", ["==", ["get", "Name"], selCity ? selCity.geojson_name : ""]);

    const stationFeatures = rows.map((r) => ({
      type: "Feature",
      properties: {
        city_id: r.city_id,
        geojson_name: r.geojson_name,
        is_selected: r.city_id === STATE.selectedCity,
        is_alert: alertIds.has(r.city_id),
        _val_display: getLiveMetricText(r.city_id),
      },
      geometry: { type: "Point", coordinates: [r.longitude, r.latitude] },
    }));
    map.getSource("stations").setData({ type: "FeatureCollection", features: stationFeatures });
    map.setLayoutProperty("stations-dots", "visibility", STATE.showStations ? "visible" : "none");
    map.setLayoutProperty("stations-alert-ring", "visibility", STATE.showAlerts ? "visible" : "none");
  }

  // Update Timeline Bar visibility, caption & active month button
  const tlBar = document.getElementById("monthlyTimelineBar");
  tlBar.style.display = STATE.mode === "monthly" ? "flex" : "none";
  document.getElementById("timelineCaption").textContent = `Trung bình khí hậu Tháng ${STATE.month} · Giai đoạn 2010–2024`;
  document.getElementById("timelineSeasonPill").textContent = SEASON_TEXT[STATE.month] || "";
  document.querySelectorAll(".month-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.month) === STATE.month);
  });

  // Update Right Inspector Panel
  updateStationInspector(alertIds);
}

function updateLegendCard(spec, scaleArr, vmin, vmax, isCluster) {
  const titleEl = document.getElementById("legendTitle");
  const barEl = document.getElementById("legendBar");
  const ticksEl = document.getElementById("legendTicks");
  const catsEl = document.getElementById("legendCats");

  titleEl.textContent = spec.unit ? `${spec.label} (${spec.unit})` : spec.label;
  if (isCluster) {
    barEl.style.display = "none";
    ticksEl.style.display = "none";
    catsEl.style.display = "flex";
    catsEl.innerHTML = DATA.clustering.profiles
      .map(
        (p) =>
          `<div class="legend-cat-row"><span class="legend-swatch" style="background:${CLUSTER_COLORS[p.cluster_id]}"></span><span>Cụm ${p.cluster_id}: ${p.cluster_label}</span></div>`
      )
      .join("");
  } else {
    barEl.style.display = "block";
    ticksEl.style.display = "flex";
    catsEl.style.display = "none";
    barEl.style.background = `linear-gradient(90deg, ${scaleArr.join(",")})`;
    const mid1 = vmin + (vmax - vmin) * 0.33;
    const mid2 = vmin + (vmax - vmin) * 0.67;
    const fmt = (x) => (Math.abs(vmax - vmin) > 40 ? Math.round(x) : x.toFixed(1));
    ticksEl.innerHTML = `<span>${fmt(vmin)}</span><span>${fmt(mid1)}</span><span>${fmt(mid2)}</span><span>${fmt(vmax)}</span>`;
  }
}

function renderCapAlertStrip(alerts) {
  const wrap = document.getElementById("capAlertChips");
  if (!alerts.length) {
    wrap.innerHTML = `<span class="pill pill-green">Trạng thái ổn định · Không có tỉnh vượt ngưỡng cực đoan</span>`;
    return;
  }
  wrap.innerHTML = alerts
    .map(
      (a) =>
        `<button class="pill pill-btn ${a.cls}" data-jump-city="${a.cityId}">${a.text} ↗</button>`
    )
    .join("");
  wrap.querySelectorAll("[data-jump-city]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cid = btn.getAttribute("data-jump-city");
      selectCity(cid, true);
    });
  });
}

// ---------------------------------------------------------------------------
// Live Animated Wind Particle Streamlines (60 FPS Canvas synced to MapLibre)
// ---------------------------------------------------------------------------

function resizeWindCanvas() {
  const canvas = document.getElementById("windCanvas");
  const container = document.getElementById("vietnamMap");
  if (!canvas || !container) return;
  canvas.width = container.clientWidth;
  canvas.height = container.clientHeight;
  windParticles = Array.from({ length: 110 }, () => spawnParticle());
}

function spawnParticle() {
  return {
    lon: 101.8 + Math.random() * 14.8,
    lat: 7.5 + Math.random() * 16.0,
    age: Math.floor(Math.random() * 65),
    maxAge: 55 + Math.floor(Math.random() * 45),
  };
}

function buildWindGrid() {
  if (!windFieldPoints.length) { windGrid = null; return; }
  const gU = new Float32Array(WIND_GRID_N * WIND_GRID_N);
  const gV = new Float32Array(WIND_GRID_N * WIND_GRID_N);
  for (let iy = 0; iy < WIND_GRID_N; iy++) {
    const lat = WIND_LAT_MIN + (iy / (WIND_GRID_N - 1)) * (WIND_LAT_MAX - WIND_LAT_MIN);
    for (let ix = 0; ix < WIND_GRID_N; ix++) {
      const lon = WIND_LON_MIN + (ix / (WIND_GRID_N - 1)) * (WIND_LON_MAX - WIND_LON_MIN);
      let sw = 0, su = 0, sv = 0;
      for (let i = 0; i < windFieldPoints.length; i++) {
        const p = windFieldPoints[i];
        const d2 = (lon - p.lon) ** 2 + (lat - p.lat) ** 2 + 0.35;
        const w = 1.0 / (d2 * d2);
        sw += w; su += w * p.u; sv += w * p.v;
      }
      const idx = iy * WIND_GRID_N + ix;
      gU[idx] = sw > 1e-6 ? su / sw : 0;
      gV[idx] = sw > 1e-6 ? sv / sw : 0;
    }
  }
  windGrid = { u: gU, v: gV };
}

function sampleWind(lon, lat) {
  if (!windGrid) return [0, 0];
  const ix = Math.max(0, Math.min(WIND_GRID_N - 1, Math.round(((lon - WIND_LON_MIN) / (WIND_LON_MAX - WIND_LON_MIN)) * (WIND_GRID_N - 1))));
  const iy = Math.max(0, Math.min(WIND_GRID_N - 1, Math.round(((lat - WIND_LAT_MIN) / (WIND_LAT_MAX - WIND_LAT_MIN)) * (WIND_GRID_N - 1))));
  const idx = iy * WIND_GRID_N + ix;
  return [windGrid.u[idx], windGrid.v[idx]];
}

function startWindLoop() {
  const canvas = document.getElementById("windCanvas");
  const ctx = canvas.getContext("2d");
  let lastTs = 0;

  function frame(ts) {
    windAnimId = requestAnimationFrame(frame);
    if (document.hidden || !mapReady || STATE.tab !== "map" || !STATE.showWindFlow || !windGrid) {
      if (!STATE.showWindFlow) ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    // Cap at ~20 FPS (50 ms) so Mac stays completely cool & silent!
    if (ts - lastTs < 50) return;
    lastTs = ts;

    ctx.globalCompositeOperation = "destination-in";
    ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.globalCompositeOperation = "source-over";

    ctx.lineWidth = 1.4;
    ctx.strokeStyle = getChartTheme().windStroke;
    ctx.beginPath();

    for (let i = 0; i < windParticles.length; i++) {
      const pt = windParticles[i];
      const [u, v] = sampleWind(pt.lon, pt.lat);
      const mag = Math.hypot(u, v);
      if (mag < 0.05 || pt.age > pt.maxAge || pt.lon < WIND_LON_MIN || pt.lon > WIND_LON_MAX || pt.lat < WIND_LAT_MIN || pt.lat > WIND_LAT_MAX) {
        windParticles[i] = spawnParticle();
        continue;
      }
      const p1 = map.project([pt.lon, pt.lat]);
      const step = 0.055;
      pt.lon += u * step;
      pt.lat += v * step;
      pt.age += 1;
      const p2 = map.project([pt.lon, pt.lat]);
      if (Math.hypot(p2.x - p1.x, p2.y - p1.y) < 42) {
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
      }
    }
    ctx.stroke();
  }
  if (windAnimId) cancelAnimationFrame(windAnimId);
  windAnimId = requestAnimationFrame(frame);
}

// ---------------------------------------------------------------------------
// Right Station Inspector (Instant Updates on Click or Search)
// ---------------------------------------------------------------------------

function selectCity(cid, shouldFly = false) {
  if (!CITY_BY_ID[cid]) return;
  STATE.selectedCity = cid;
  const sel = document.getElementById("citySearchSelect");
  if (sel) sel.value = cid;
  if (shouldFly && mapReady) {
    const c = CITY_BY_ID[cid];
    map.flyTo({ center: [c.longitude, c.latitude], zoom: 7.4, speed: 1.4 });
  }
  updateMapAndInspector();
}

function updateStationInspector(alertIds) {
  const cid = STATE.selectedCity;
  const row = LAST_SLICE_BY_ID[cid] || CITY_BY_ID[cid];
  if (!row) return;

  document.getElementById("stName").textContent = row.province_name;
  document.getElementById("stCoords").textContent = `${row.region} · ${row.latitude.toFixed(2)}°B, ${row.longitude.toFixed(2)}°Đ · Cao ${Math.round(row.elevation)} m`;

  const alPill = document.getElementById("stAlertPill");
  if (alertIds.has(cid)) {
    alPill.className = "pill pill-red";
    alPill.textContent = "Đang cảnh báo";
  } else {
    alPill.className = "pill pill-green";
    alPill.textContent = "Ổn định";
  }

  document.getElementById("stClusterPill").textContent = `Cụm ${row.cluster_id}: ${row.cluster_label}`;
  document.getElementById("stGridPill").textContent = row.shares_era5_grid
    ? `Chung ô lưới 0.25° với ${row.shared_grid_partner}`
    : "Ô lưới khí tượng độc lập";

  // 4 Mini Metric Tiles
  const fmt = (v, d = 1, s = "") => (typeof v === "number" && isFinite(v) ? `${v.toFixed(d)}${s}` : "—");
  if (STATE.mode === "event") {
    document.getElementById("stTemp").textContent = fmt(row.temperature_mean, 1, " °C");
    document.getElementById("stPrecip").textContent = fmt(row.precipitation_sum, 1, " mm");
    document.getElementById("stHum").textContent = fmt(row.relative_humidity_mean, 1, " %");
    document.getElementById("stFourthLbl").textContent = "Gió cực đại";
    document.getElementById("stFourth").textContent = fmt(row.wind_speed_max, 1, " km/h");
  } else if (STATE.mode === "monthly") {
    document.getElementById("stTemp").textContent = fmt(row.temp_mean, 1, " °C");
    document.getElementById("stPrecip").textContent = fmt(row.precip_mm, 0, " mm");
    document.getElementById("stHum").textContent = fmt(row.humidity_mean, 1, " %");
    document.getElementById("stFourthLbl").textContent = "Áp suất";
    document.getElementById("stFourth").textContent = fmt(row.pressure_msl_mean, 1, " hPa");
  } else {
    const sign = STATE.mode === "period" && STATE.period === "delta" ? (v) => (v > 0 ? `+${v.toFixed(2)}` : v.toFixed(2)) : (v) => v.toFixed(1);
    document.getElementById("stTemp").textContent = typeof row.temp_mean_annual === "number" ? `${sign(row.temp_mean_annual)} °C` : "—";
    document.getElementById("stPrecip").textContent = typeof row.precip_annual_mean_mm === "number" ? `${Math.round(row.precip_annual_mean_mm)} mm` : "—";
    document.getElementById("stHum").textContent = typeof row.humidity_mean_annual === "number" ? `${row.humidity_mean_annual.toFixed(1)} %` : "—";
    document.getElementById("stFourthLbl").textContent = "Ngày mưa lớn";
    document.getElementById("stFourth").textContent = fmt(row.heavy_rain_days_per_year, 1, " ngày");
  }

  renderStationMeteogram(cid);
  renderStationWindRose(cid);
  renderStationPeriodChart(cid);
}

function renderStationMeteogram(cid) {
  const chart = getOrCreateChart("chartMeteogram");
  if (!chart) return;
  let xLabels = [], precip = [], temp = [], hum = [], markIdx = -1;

  if (STATE.mode === "event") {
    const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
    const w = ev.windows[cid];
    if (w) {
      xLabels = w.dates; precip = w.precip; temp = w.temp; hum = w.hum;
      markIdx = Math.floor(xLabels.length / 2);
      document.getElementById("meteogramTitle").textContent = `Diễn biến 15 ngày quanh ${ev.date}`;
    }
  } else {
    document.getElementById("meteogramTitle").textContent = "Biểu đồ khí hậu 12 tháng (TB 2010–2024)";
    for (let m = 1; m <= 12; m++) {
      const r = MONTHLY_BY_KEY[`${cid}_${m}`] || {};
      xLabels.push(`T${m}`);
      precip.push(r.precip_mm || 0);
      temp.push(r.temp_mean || 0);
      hum.push(r.humidity_mean || 0);
    }
    if (STATE.mode === "monthly") markIdx = STATE.month - 1;
  }

  const th = getChartTheme();
  chart.setOption({
    animationDuration: 320,
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong, fontSize: 11 } },
    legend: { top: 0, left: 32, itemWidth: 10, itemHeight: 7, textStyle: { fontSize: 10, color: th.text } },
    grid: { left: 36, right: 34, top: 32, bottom: 24 },
    xAxis: { type: "category", data: xLabels, axisLabel: { fontSize: 10, color: th.muted }, axisLine: { lineStyle: { color: th.axisLine } } },
    yAxis: [
      { type: "value", name: "mm", nameTextStyle: { fontSize: 9, color: th.skyAccent }, axisLabel: { fontSize: 9, color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
      { type: "value", name: "°C/%", nameTextStyle: { fontSize: 9, color: th.amberAccent }, axisLabel: { fontSize: 9, color: th.muted }, splitLine: { show: false } },
    ],
    series: [
      {
        name: "Mưa", type: "bar", data: precip,
        itemStyle: {
          borderRadius: [4, 4, 0, 0],
          color: (p) => (p.dataIndex === markIdx ? "#0ea5e9" : "#7dd3fc"),
        },
      },
      { name: "Nhiệt °C", type: "line", yAxisIndex: 1, smooth: true, symbolSize: 4, lineStyle: { width: 2.2, color: th.amberAccent }, itemStyle: { color: th.amberAccent }, data: temp },
      { name: "Ẩm %", type: "line", yAxisIndex: 1, smooth: true, symbol: "none", lineStyle: { width: 1.6, type: "dashed", color: "#2dd4bf" }, itemStyle: { color: "#2dd4bf" }, data: hum },
    ],
  }, true);
}

function renderStationWindRose(cid) {
  const chart = getOrCreateChart("chartWindRose");
  if (!chart) return;
  const th = getChartTheme();
  const wr = DATA.wind_roses[cid] || { lt15: Array(8).fill(0), b15_25: Array(8).fill(0), ge25: Array(8).fill(0) };
  chart.setOption({
    animationDuration: 300,
    tooltip: { trigger: "item", formatter: "{b} · {a}: {c}%", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong, fontSize: 11 } },
    legend: { bottom: 0, itemWidth: 10, itemHeight: 8, textStyle: { fontSize: 10, color: th.text } },
    polar: { center: ["50%", "45%"], radius: "68%" },
    angleAxis: { type: "category", data: ["B", "ĐB", "Đ", "ĐN", "N", "TN", "T", "TB"], startAngle: 90, clockwise: true, axisLabel: { fontSize: 10, color: th.text, fontWeight: 600 }, axisLine: { lineStyle: { color: th.polarLine } } },
    radiusAxis: { axisLabel: { fontSize: 8.5, color: th.muted, formatter: "{value}%" }, splitLine: { lineStyle: { color: th.polarLine } } },
    series: [
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "<15 km/h", data: wr.lt15, itemStyle: { color: "#7dd3fc" } },
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "15–25", data: wr.b15_25, itemStyle: { color: "#0ea5e9" } },
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "≥25 km/h", data: wr.ge25, itemStyle: { color: th.amberAccent } },
    ],
  }, true);
}

function renderStationPeriodChart(cid) {
  const chart = getOrCreateChart("chartPeriodShift");
  if (!chart) return;
  const th = getChartTheme();
  const periods = ["2010-2014", "2015-2019", "2020-2024"];
  const temps = periods.map((p) => (PERIOD_BY_KEY[`${cid}_${p}`] || {}).temp_mean_annual || 0);
  const rains = periods.map((p) => (PERIOD_BY_KEY[`${cid}_${p}`] || {}).precip_annual_mean_mm || 0);
  chart.setOption({
    animationDuration: 300,
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong, fontSize: 11 } },
    legend: { top: 0, itemWidth: 10, itemHeight: 8, textStyle: { fontSize: 10, color: th.text } },
    grid: { left: 42, right: 36, top: 28, bottom: 24 },
    xAxis: { type: "category", data: periods, axisLabel: { fontSize: 10, color: th.text } },
    yAxis: [
      { type: "value", name: "mm", nameTextStyle: { fontSize: 9, color: th.muted }, axisLabel: { fontSize: 9, color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
      { type: "value", name: "°C", scale: true, nameTextStyle: { fontSize: 9, color: th.amberAccent }, axisLabel: { fontSize: 9, color: th.amberAccent }, splitLine: { show: false } },
    ],
    series: [
      { name: "Mưa năm", type: "bar", barWidth: "38%", data: rains, itemStyle: { color: "#38bdf8", borderRadius: [5, 5, 0, 0] } },
      { name: "Nhiệt TB", type: "line", yAxisIndex: 1, data: temps, symbolSize: 7, lineStyle: { width: 2.4, color: "#fb923c" }, itemStyle: { color: "#fb923c" }, label: { show: true, formatter: "{c}°", fontSize: 10, color: th.amberAccent } },
    ],
  }, true);
}

// ---------------------------------------------------------------------------
// TAB 2: Interactive WebGL 3D Charts (Exact eda10 style!) + 15-Year EDA
// ---------------------------------------------------------------------------

function renderTabEda3D() {
  const pair = document.getElementById("eda3dPairSelect").value;
  const specs = pair === "hum_wind"
    ? [
        { id: "chart3dLeft", titleEl: "title3dLeft", title: "(a) Độ ẩm tương đối TB theo 8 Vùng × 4 Mùa (%)", field: "humidity", unit: "%", colors: SCALES.humidity, zmin: 70, zmax: 89 },
        { id: "chart3dRight", titleEl: "title3dRight", title: "(b) Tốc độ gió cực đại TB theo 8 Vùng × 4 Mùa (km/h)", field: "wind_max", unit: "km/h", colors: SCALES.wind, zmin: 5, zmax: 21 },
      ]
    : [
        { id: "chart3dLeft", titleEl: "title3dLeft", title: "(a) Lượng mưa ngày TB theo 8 Vùng × 4 Mùa (mm/ngày)", field: "precip_day", unit: "mm", colors: SCALES.precip, zmin: 0, zmax: 14 },
        { id: "chart3dRight", titleEl: "title3dRight", title: "(b) Nhiệt độ TB theo 8 Vùng × 4 Mùa (°C)", field: "temp_mean", unit: "°C", colors: SCALES.temp, zmin: 14, zmax: 31 },
      ];

  const seasons = DATA.meta.seasons;
  const regShort = DATA.meta.regions.map((r) => DATA.meta.region_short[r]);

  for (const s of specs) {
    document.getElementById(s.titleEl).textContent = s.title;
    const chart = getOrCreateChart(s.id);
    if (!chart) continue;
    const pts = DATA.region_season_3d.map((d) => [d.s_idx, d.r_idx, d[s.field]]);
    const vals = pts.map((p) => p[2]);
    const vmin = Math.min(...vals);
    const vmax = Math.max(...vals);

    const th = getChartTheme();
    chart.setOption({
      backgroundColor: th.bg3d,
      tooltip: {
        backgroundColor: th.tooltipBg,
        borderColor: th.tooltipBorder,
        textStyle: { color: th.strong, fontSize: 12 },
        formatter: (p) => {
          const [si, ri, val] = p.value;
          return `<strong>${DATA.meta.regions[ri]}</strong> · Mùa ${seasons[si]}<br/>Giá trị: <strong>${val.toFixed(2)} ${s.unit}</strong>`;
        },
      },
      visualMap: {
        max: vmax,
        min: vmin,
        calculable: true,
        right: 8,
        top: "center",
        itemWidth: 14,
        itemHeight: 160,
        textStyle: { color: th.text, fontSize: 11 },
        inRange: { color: s.colors },
      },
      xAxis3D: { type: "category", data: seasons, name: "Mùa", nameTextStyle: { color: th.text, fontSize: 11 }, axisLabel: { color: th.text, fontSize: 11, fontWeight: 600 } },
      yAxis3D: { type: "category", data: regShort, name: "Vùng", nameGap: 36, nameTextStyle: { color: th.text, fontSize: 11 }, axisLabel: { color: th.text, fontSize: 10, interval: 0 } },
      zAxis3D: { type: "value", min: s.zmin, name: s.unit, nameTextStyle: { color: th.text, fontSize: 11 }, axisLabel: { color: th.muted, fontSize: 10 } },
      grid3D: {
        boxWidth: 85,
        boxDepth: 145,
        boxHeight: 82,
        axisLine: { lineStyle: { color: th.axisLine } },
        splitLine: { lineStyle: { color: th.gridLine } },
        light: {
          main: { intensity: 1.2, shadow: true, alpha: 42, beta: 35 },
          ambient: { intensity: 0.5 },
        },
        viewControl: {
          alpha: 24,
          beta: 38,
          distance: 230,
          autoRotate: STATE.autoRotate3D,
          autoRotateSpeed: 5,
        },
      },
      series: [
        {
          type: "bar3D",
          data: pts,
          shading: "lambert",
          bevelSize: 0.15,
          barSize: [14, 13],
          emphasis: {
            label: { show: true, formatter: (p) => `${p.value[2].toFixed(1)}`, textStyle: { color: th.strong, fontSize: 12, backgroundColor: th.tooltipBg } },
            itemStyle: { color: "#38bdf8" },
          },
        },
      ],
    }, true);
  }

  renderCityCompareChart();
  renderYearlyTrendChart();
}

function renderCityCompareChart() {
  const chart = getOrCreateChart("chartCityCompare");
  if (!chart) return;
  const th = getChartTheme();
  const col = document.getElementById("cmpVarSelect").value;
  const palette = ["#38bdf8", "#fbbf24", "#2dd4bf", "#fb7185", "#a5b4fc"];
  const series = STATE.cmpCities.map((cid, i) => {
    const data = [];
    for (let m = 1; m <= 12; m++) data.push((MONTHLY_BY_KEY[`${cid}_${m}`] || {})[col] || 0);
    return {
      name: CITY_BY_ID[cid]?.province_name || cid,
      type: "line",
      smooth: true,
      symbolSize: 6,
      lineStyle: { width: 2.5, color: palette[i % palette.length] },
      itemStyle: { color: palette[i % palette.length] },
      data,
    };
  });
  chart.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { top: 0, textStyle: { color: th.text, fontSize: 11 } },
    grid: { left: 48, right: 20, top: 36, bottom: 28 },
    xAxis: { type: "category", data: Array.from({ length: 12 }, (_, i) => `T${i + 1}`), axisLabel: { color: th.text } },
    yAxis: { type: "value", axisLabel: { color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
    series,
  }, true);
}

function renderYearlyTrendChart() {
  const chart = getOrCreateChart("chartYearlyTrend");
  if (!chart) return;
  const th = getChartTheme();
  const yrs = DATA.yearly_national.map((d) => String(d.year));
  const temps = DATA.yearly_national.map((d) => d.temp_mean);
  const rains = DATA.yearly_national.map((d) => Math.round(d.precip_annual));
  chart.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { top: 0, textStyle: { color: th.text, fontSize: 11 } },
    grid: { left: 52, right: 44, top: 36, bottom: 28 },
    xAxis: { type: "category", data: yrs, axisLabel: { color: th.text } },
    yAxis: [
      { type: "value", name: "mm/năm", nameTextStyle: { color: th.muted }, axisLabel: { color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
      { type: "value", name: "°C", min: 23.5, max: 26.5, nameTextStyle: { color: th.amberAccent }, axisLabel: { color: th.amberAccent }, splitLine: { show: false } },
    ],
    series: [
      { name: "Tổng mưa năm TB", type: "bar", data: rains, itemStyle: { color: "#7dd3fc", borderRadius: [5, 5, 0, 0] } },
      { name: "Nhiệt độ TB toàn quốc", type: "line", yAxisIndex: 1, smooth: true, symbolSize: 7, lineStyle: { width: 2.6, color: "#f87171" }, itemStyle: { color: "#f87171" }, data: temps },
    ],
  }, true);
}

// ---------------------------------------------------------------------------
// TAB 3: Clustering (5 Natural Zones)
// ---------------------------------------------------------------------------

function renderTabCluster() {
  const cm = DATA.clustering.metrics;
  document.getElementById("cluSil").textContent = cm.silhouette.toFixed(4);
  document.getElementById("cluDB").textContent = cm.davies_bouldin.toFixed(4);
  document.getElementById("cluCH").textContent = cm.calinski_harabasz.toFixed(2);

  // Radar
  const radar = getOrCreateChart("chartClusterRadar");
  const dims = [
    ["temp_mean_annual", "Nhiệt độ TB"],
    ["temp_annual_range", "Biên độ nhiệt"],
    ["humidity_mean_annual", "Độ ẩm"],
    ["precip_annual_mean_mm", "Mưa năm"],
    ["rainy_days_per_year", "Ngày mưa"],
    ["wind_speed_max_mean", "Tốc độ gió"],
  ];
  const profs = DATA.clustering.profiles;
  const mins = {}, maxs = {};
  for (const [k] of dims) {
    const arr = profs.map((p) => p[k]);
    mins[k] = Math.min(...arr);
    maxs[k] = Math.max(...arr);
  }
  const th = getChartTheme();
  radar.setOption({
    tooltip: { backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { bottom: 0, textStyle: { fontSize: 10.5, color: th.text } },
    radar: {
      center: ["50%", "44%"],
      radius: "62%",
      indicator: dims.map(([, name]) => ({ name, max: 1 })),
      axisName: { color: th.text, fontWeight: 600, fontSize: 11 },
      splitLine: { lineStyle: { color: th.polarLine } },
      axisLine: { lineStyle: { color: th.polarLine } },
      splitArea: { areaStyle: { color: th.radarSplit } },
    },
    series: [
      {
        type: "radar",
        data: profs.map((p) => ({
          name: `Cụm ${p.cluster_id}: ${p.cluster_label}`,
          value: dims.map(([k]) => +((p[k] - mins[k]) / Math.max(maxs[k] - mins[k], 1e-6)).toFixed(2)),
          lineStyle: { width: 2.2, color: CLUSTER_COLORS[p.cluster_id] },
          itemStyle: { color: CLUSTER_COLORS[p.cluster_id] },
          areaStyle: { opacity: 0.18, color: CLUSTER_COLORS[p.cluster_id] },
        })),
      },
    ],
  }, true);

  // Model K Comparison & Stability
  const ck = getOrCreateChart("chartClusterK");
  const kmRows = DATA.clustering.comparison.filter((r) => r.algorithm === "KMeans");
  const wardRows = DATA.clustering.comparison.filter((r) => r.algorithm !== "KMeans");
  const ks = kmRows.map((r) => `K=${r.k}`);
  const stabByK = {};
  for (const s of DATA.clustering.stability) stabByK[s.k] = s;
  ck.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { top: 0, textStyle: { fontSize: 11, color: th.text } },
    grid: { left: 46, right: 44, top: 38, bottom: 28 },
    xAxis: { type: "category", data: ks, axisLabel: { color: th.text, fontWeight: 600 } },
    yAxis: [
      { type: "value", name: "Silhouette", min: 0.2, max: 0.45, nameTextStyle: { color: th.skyAccent }, axisLabel: { color: th.skyAccent }, splitLine: { lineStyle: { color: th.gridLine } } },
      { type: "value", name: "ARI", min: 0.6, max: 1.05, nameTextStyle: { color: th.greenAccent }, axisLabel: { color: th.greenAccent }, splitLine: { show: false } },
    ],
    series: [
      { name: "KMeans Silhouette", type: "bar", data: kmRows.map((r) => r.silhouette), itemStyle: { color: "#0ea5e9", borderRadius: [5, 5, 0, 0] } },
      { name: "Ward Silhouette", type: "bar", data: wardRows.map((r) => r.silhouette), itemStyle: { color: th.barMuted, borderRadius: [5, 5, 0, 0] } },
      { name: "ARI ổn định lấy mẫu con", type: "line", yAxisIndex: 1, data: kmRows.map((r) => stabByK[r.k]?.subsample_ari_mean || null), symbolSize: 7, lineStyle: { width: 2.5, color: th.greenAccent }, itemStyle: { color: th.greenAccent } },
    ],
  }, true);

  renderClusterTable();
}

function renderClusterTable() {
  const filt = document.getElementById("clusterFilterSelect").value;
  const rows = filt === "ALL" ? DATA.cities : DATA.cities.filter((c) => String(c.cluster_id) === filt);
  const htmlRows = rows
    .map(
      (c) =>
        `<tr class="clickable-row" data-cid="${c.city_id}">
          <td><strong>${c.province_name}</strong></td>
          <td>${c.region}</td>
          <td><span class="pill" style="background:${CLUSTER_COLORS[c.cluster_id]}18;color:${CLUSTER_COLORS[c.cluster_id]};border-color:${CLUSTER_COLORS[c.cluster_id]}44;">Cụm ${c.cluster_id}: ${c.cluster_label}</span></td>
          <td class="td-num">${c.temp_mean_annual?.toFixed(1) ?? "—"} °C</td>
          <td class="td-num">${Math.round(c.precip_annual_mean_mm || 0).toLocaleString()} mm</td>
          <td class="td-num">${c.humidity_mean_annual?.toFixed(1) ?? "—"} %</td>
          <td class="td-num">${Math.round(c.rainy_days_per_year || 0)} ngày</td>
        </tr>`
    )
    .join("");
  const wrap = document.getElementById("clusterTableWrap");
  wrap.innerHTML = `<table class="data-table"><thead><tr>
    <th>Tỉnh thành</th><th>Vùng khí hậu</th><th>Cụm phân loại</th>
    <th class="td-num">Nhiệt TB</th><th class="td-num">Mưa năm</th><th class="td-num">Độ ẩm</th><th class="td-num">Ngày mưa</th>
  </tr></thead><tbody>${htmlRows}</tbody></table>`;
  wrap.querySelectorAll("tr.clickable-row").forEach((tr) => {
    tr.addEventListener("click", () => {
      const cid = tr.getAttribute("data-cid");
      switchTab("map");
      selectCity(cid, true);
    });
  });
}

// ---------------------------------------------------------------------------
// TAB 4: Model Evaluation & Data Quality
// ---------------------------------------------------------------------------

function renderTabEval() {
  const th = getChartTheme();
  const ev = DATA.evaluation;
  const cm = ev.confusion;
  const tot = cm.tn + cm.fp + cm.fn + cm.tp;

  const cmChart = getOrCreateChart("chartConfusion");
  cmChart.setOption({
    tooltip: { show: false },
    grid: { left: 118, right: 20, top: 20, bottom: 42 },
    xAxis: { type: "category", data: ["Dự báo: Khô", "Dự báo: Mưa"], axisLabel: { color: th.text, fontWeight: 700 } },
    yAxis: { type: "category", data: ["Thực tế: Mưa", "Thực tế: Khô"], axisLabel: { color: th.text, fontWeight: 700 } },
    visualMap: { min: 1000, max: 11500, show: false, inRange: { color: ["#e0f2fe", "#38bdf8", "#0284c7"] } },
    series: [
      {
        type: "heatmap",
        data: [
          { value: [0, 1, cm.tn], lbl: `Đúng ngày khô\n${cm.tn.toLocaleString()} (${(cm.tn / tot * 100).toFixed(1)}%)`, label: { color: "#ffffff" } },
          { value: [1, 1, cm.fp], lbl: `Báo mưa giả\n${cm.fp.toLocaleString()} (${(cm.fp / tot * 100).toFixed(1)}%)`, label: { color: "#0f172a" } },
          { value: [0, 0, cm.fn], lbl: `Bỏ sót mưa\n${cm.fn.toLocaleString()} (${(cm.fn / tot * 100).toFixed(1)}%)`, label: { color: "#0f172a" } },
          { value: [1, 0, cm.tp], lbl: `Đúng ngày mưa\n${cm.tp.toLocaleString()} (${(cm.tp / tot * 100).toFixed(1)}%)`, label: { color: "#ffffff" } },
        ],
        label: {
          show: true,
          formatter: (p) => p.data.lbl,
          fontSize: 13,
          fontWeight: 700,
          lineHeight: 20,
        },
        itemStyle: { borderColor: th.cmBorder, borderWidth: 3, borderRadius: 8 },
      },
    ],
  }, true);

  renderBaselineChart();

  // Season Performance
  const sChart = getOrCreateChart("chartSeasonEval");
  sChart.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { top: 0, textStyle: { fontSize: 11, color: th.text } },
    grid: { left: 46, right: 16, top: 38, bottom: 32 },
    xAxis: { type: "category", data: ev.by_season.map((s) => s.season), axisLabel: { color: th.text, fontSize: 11 } },
    yAxis: { type: "value", min: 0.65, max: 1.0, axisLabel: { color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
    series: [
      { name: "PR AUC", type: "bar", data: ev.by_season.map((s) => s.pr_auc), itemStyle: { color: "#38bdf8", borderRadius: [5, 5, 0, 0] } },
      { name: "Điểm F1", type: "bar", data: ev.by_season.map((s) => s.f1), itemStyle: { color: "#2dd4bf", borderRadius: [5, 5, 0, 0] } },
      { name: "Recall", type: "bar", data: ev.by_season.map((s) => s.recall), itemStyle: { color: "#fbbf24", borderRadius: [5, 5, 0, 0] } },
    ],
  }, true);

  // Region Performance
  const rChart = getOrCreateChart("chartRegionEval");
  rChart.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    legend: { top: 0, textStyle: { fontSize: 11, color: th.text } },
    grid: { left: 128, right: 40, top: 38, bottom: 28 },
    xAxis: { type: "value", min: 0.72, max: 1.0, axisLabel: { color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
    yAxis: { type: "category", inverse: true, data: ev.by_region.map((r) => r.region), axisLabel: { color: th.text, fontSize: 11 } },
    series: [
      { name: "Điểm F1", type: "bar", barWidth: 14, data: ev.by_region.map((r) => r.f1), itemStyle: { color: "#38bdf8", borderRadius: [0, 5, 5, 0] } },
      { name: "PR AUC", type: "scatter", symbol: "diamond", symbolSize: 11, data: ev.by_region.map((r) => r.pr_auc), itemStyle: { color: "#f87171" }, label: { show: true, position: "right", fontSize: 10, color: th.redAccent } },
    ],
  }, true);
}

function renderBaselineChart() {
  const chart = getOrCreateChart("chartBaselines");
  if (!chart) return;
  const th = getChartTheme();
  const metric = document.getElementById("evalMetricSelect").value;
  const bls = DATA.evaluation.baselines;
  chart.setOption({
    tooltip: { trigger: "axis", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong } },
    grid: { left: 162, right: 56, top: 20, bottom: 28 },
    xAxis: { type: "value", axisLabel: { color: th.muted }, splitLine: { lineStyle: { color: th.gridLine } } },
    yAxis: { type: "category", inverse: true, data: bls.map((b) => b.name), axisLabel: { color: th.text, fontWeight: 600, fontSize: 11 } },
    series: [
      {
        type: "bar",
        barWidth: 24,
        data: bls.map((b, i) => ({
          value: b[metric],
          itemStyle: { color: i === 0 ? "#0ea5e9" : th.barMuted, borderRadius: [0, 6, 6, 0] },
        })),
        label: { show: true, position: "right", formatter: (p) => Number(p.value).toFixed(4), fontFamily: "JetBrains Mono", fontSize: 11, color: th.strong, fontWeight: 700 },
      },
    ],
  }, true);
}

// ---------------------------------------------------------------------------
// UI Wiring & Tab Switching (Instant, Zero Server Roundtrips)
// ---------------------------------------------------------------------------

function populateLayerSelect() {
  const sel = document.getElementById("layerSelect");
  const list = LAYER_CONFIGS[STATE.mode] || LAYER_CONFIGS.monthly;
  sel.innerHTML = list.map((x) => `<option value="${x.key}">${x.label}${x.unit ? ` (${x.unit})` : ""}</option>`).join("");
  if (!list.some((x) => x.key === STATE.layer)) STATE.layer = list[0].key;
  sel.value = STATE.layer;
  document.getElementById("eventField").style.display = STATE.mode === "event" ? "block" : "none";
  document.getElementById("periodField").style.display = STATE.mode === "period" ? "block" : "none";
  document.getElementById("layerField").style.display = STATE.mode === "cluster" ? "none" : "block";
}

function switchTab(tabId) {
  STATE.tab = tabId;
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  setTimeout(() => {
    if (tabId === "map" && map) { map.resize(); resizeWindCanvas(); }
    if (tabId === "eda3d") renderTabEda3D();
    if (tabId === "cluster") renderTabCluster();
    if (tabId === "eval") renderTabEval();
    Object.values(CHARTS).forEach((c) => c && c.resize());
  }, 40);
}

function wireControls() {
  document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

  // Theme Toggle: Atmospheric Apple-Weather Twilight Blue <-> Crisp Light
  const themeBtn = document.getElementById("btnThemeToggle");
  const syncThemeUI = () => {
    document.documentElement.dataset.theme = STATE.theme;
    if (themeBtn) {
      themeBtn.textContent = STATE.theme === "weather" ? "☀️ Nền sáng" : "⛅ Nền khí tượng";
    }
    applyMapTheme();
    updateMapAndInspector();
    if (STATE.tab === "eda3d") renderTabEda3D();
    if (STATE.tab === "cluster") renderTabCluster();
    if (STATE.tab === "eval") renderTabEval();
  };
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      STATE.theme = STATE.theme === "weather" ? "light" : "weather";
      syncThemeUI();
    });
  }

  // Populate city search, region zoom, events, cluster filter, compare city chips
  const citySel = document.getElementById("citySearchSelect");
  const sortedCities = [...DATA.cities].sort((a, b) => a.province_name.localeCompare(b.province_name, "vi"));
  citySel.innerHTML = sortedCities.map((c) => `<option value="${c.city_id}">${c.province_name} · ${c.region}</option>`).join("");
  citySel.value = STATE.selectedCity;
  citySel.addEventListener("change", () => selectCity(citySel.value, false));

  const regSel = document.getElementById("regionZoomSelect");
  for (const r of Object.keys(REGION_VIEWS)) {
    const opt = document.createElement("option");
    opt.value = r; opt.textContent = r;
    regSel.appendChild(opt);
  }
  regSel.addEventListener("change", () => {
    const v = REGION_VIEWS[regSel.value];
    if (v && mapReady) {
      map.flyTo({ center: v.center, zoom: v.zoom, speed: 1.4 });
      document.getElementById("zoomNational").classList.remove("active");
      document.getElementById("zoomSelected").classList.remove("active");
    }
  });

  const evSel = document.getElementById("eventSelect");
  evSel.innerHTML = DATA.events.map((e) => `<option value="${e.id}">${e.label}</option>`).join("");
  evSel.value = STATE.eventId;
  evSel.addEventListener("change", () => {
    STATE.eventId = evSel.value;
    const ev = EVENT_BY_ID[STATE.eventId];
    if (ev) {
      STATE.layer = ev.default_layer;
      populateLayerSelect();
      selectCity(ev.focus_city, false);
    } else {
      updateMapAndInspector();
    }
  });

  const cluFilt = document.getElementById("clusterFilterSelect");
  for (const p of DATA.clustering.profiles) {
    const opt = document.createElement("option");
    opt.value = String(p.cluster_id);
    opt.textContent = `Cụm ${p.cluster_id}: ${p.cluster_label} (${p.city_count} tỉnh)`;
    cluFilt.appendChild(opt);
  }
  cluFilt.addEventListener("change", renderClusterTable);

  // Compare cities quick picker (8 representative cities across Vietnam)
  const sampleIds = ["ha_noi", "lao_cai", "hai_phong", "thua_thien_hue", "da_nang", "lam_dong", "tp_hcm", "can_tho"].filter((id) => CITY_BY_ID[id]);
  const picker = document.getElementById("cmpCityPicker");
  const drawPicker = () => {
    picker.innerHTML = sampleIds
      .map((id) => `<button class="city-tag ${STATE.cmpCities.includes(id) ? "selected" : ""}" data-id="${id}">${CITY_BY_ID[id].province_name}</button>`)
      .join("");
    picker.querySelectorAll(".city-tag").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.id;
        if (STATE.cmpCities.includes(id)) {
          if (STATE.cmpCities.length > 1) STATE.cmpCities = STATE.cmpCities.filter((x) => x !== id);
        } else if (STATE.cmpCities.length < 5) {
          STATE.cmpCities.push(id);
        }
        drawPicker();
        renderCityCompareChart();
      });
    });
  };
  drawPicker();

  // Mode, Layer, Period, Opacity, Toggles
  document.getElementById("modeSelect").addEventListener("change", (e) => {
    STATE.mode = e.target.value;
    populateLayerSelect();
    updateMapAndInspector();
  });
  document.getElementById("layerSelect").addEventListener("change", (e) => {
    STATE.layer = e.target.value;
    updateMapAndInspector();
  });
  document.getElementById("periodSelect").addEventListener("change", (e) => {
    STATE.period = e.target.value;
    updateMapAndInspector();
  });
  document.getElementById("opacitySlider").addEventListener("input", (e) => {
    STATE.opacity = Number(e.target.value) / 100;
    document.getElementById("opacityVal").textContent = `${e.target.value}%`;
    if (mapReady) map.setPaintProperty("provinces-fill", "fill-opacity", STATE.opacity);
  });
  document.getElementById("chkWindFlow").addEventListener("change", (e) => { STATE.showWindFlow = e.target.checked; });
  document.getElementById("chkStations").addEventListener("change", (e) => { STATE.showStations = e.target.checked; updateMapAndInspector(); });
  document.getElementById("chkAlerts").addEventListener("change", (e) => { STATE.showAlerts = e.target.checked; updateMapAndInspector(); });

  // Zoom Quick Buttons
  document.getElementById("zoomNational").addEventListener("click", () => {
    if (mapReady) map.flyTo({ center: VN_CENTER, zoom: VN_ZOOM, speed: 1.4 });
    document.getElementById("zoomNational").classList.add("active");
    document.getElementById("zoomSelected").classList.remove("active");
    regSel.value = "";
  });
  document.getElementById("zoomSelected").addEventListener("click", () => {
    const c = CITY_BY_ID[STATE.selectedCity];
    if (c && mapReady) map.flyTo({ center: [c.longitude, c.latitude], zoom: 8.1, speed: 1.4 });
    document.getElementById("zoomSelected").classList.add("active");
    document.getElementById("zoomNational").classList.remove("active");
  });

  // Quick Historic Extreme Event Buttons
  document.querySelectorAll(".mini-evt-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const evId = btn.dataset.event;
      const ev = EVENT_BY_ID[evId];
      if (!ev) return;
      STATE.mode = "event";
      STATE.eventId = evId;
      STATE.layer = ev.default_layer;
      document.getElementById("modeSelect").value = "event";
      evSel.value = evId;
      populateLayerSelect();
      selectCity(ev.focus_city, true);
    });
  });

  // Timeline Month Pill Buttons + Play/Pause Animation
  document.querySelectorAll(".month-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.month = Number(btn.dataset.month);
      updateMapAndInspector();
    });
  });
  document.getElementById("btnPrevMonth").addEventListener("click", () => {
    STATE.month = STATE.month === 1 ? 12 : STATE.month - 1;
    updateMapAndInspector();
  });
  document.getElementById("btnNextMonth").addEventListener("click", () => {
    STATE.month = STATE.month === 12 ? 1 : STATE.month + 1;
    updateMapAndInspector();
  });
  const playBtn = document.getElementById("btnPlayMonths");
  playBtn.addEventListener("click", () => {
    STATE.playing = !STATE.playing;
    playBtn.classList.toggle("playing", STATE.playing);
    playBtn.textContent = STATE.playing ? "❚❚ Dừng" : "▶ Phát";
    if (STATE.playing) {
      STATE.playTimer = setInterval(() => {
        STATE.month = STATE.month === 12 ? 1 : STATE.month + 1;
        updateMapAndInspector();
      }, 900);
    } else {
      clearInterval(STATE.playTimer);
    }
  });

  // Inspector Subtabs (Wind Rose vs 3-Period Shift)
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.subInspector = btn.dataset.sub;
      document.querySelectorAll(".subtab-btn").forEach((x) => x.classList.toggle("active", x === btn));
      document.getElementById("chartWindRose").style.display = STATE.subInspector === "wind" ? "block" : "none";
      document.getElementById("chartPeriodShift").style.display = STATE.subInspector === "period" ? "block" : "none";
      setTimeout(() => Object.values(CHARTS).forEach((c) => c && c.resize()), 30);
    });
  });

  // Tab 2 & Tab 4 Controls
  document.getElementById("eda3dPairSelect").addEventListener("change", renderTabEda3D);
  document.getElementById("btnToggleAutoRotate").addEventListener("click", (e) => {
    STATE.autoRotate3D = !STATE.autoRotate3D;
    e.target.textContent = `🔄 Tự xoay 3D: ${STATE.autoRotate3D ? "Bật" : "Tắt"}`;
    renderTabEda3D();
  });
  document.getElementById("cmpVarSelect").addEventListener("change", renderCityCompareChart);
  document.getElementById("evalMetricSelect").addEventListener("change", renderBaselineChart);

  window.addEventListener("resize", () => {
    Object.values(CHARTS).forEach((c) => c && c.resize());
    resizeWindCanvas();
  });
}

// ---------------------------------------------------------------------------
// Bootstrap — Load Static JSON Bundle ONCE!
// ---------------------------------------------------------------------------

async function bootstrap() {
  const resp = await fetch("./data/weather_dashboard_bundle.json");
  DATA = await resp.json();

  for (const c of DATA.cities) {
    CITY_BY_ID[c.city_id] = c;
    CITY_BY_GEO[c.geojson_name] = c;
  }
  for (const m of DATA.monthly) MONTHLY_BY_KEY[`${m.city_id}_${m.month}`] = m;
  for (const p of DATA.by_period) PERIOD_BY_KEY[`${p.city_id}_${p.period}`] = p;
  for (const e of DATA.events) EVENT_BY_ID[e.id] = e;

  populateLayerSelect();
  wireControls();
  initMap();
}

bootstrap().catch((err) => {
  console.error(err);
  document.getElementById("capAlertChips").innerHTML = `<span class="pill pill-red">Lỗi nạp dữ liệu: ${err.message}</span>`;
});
