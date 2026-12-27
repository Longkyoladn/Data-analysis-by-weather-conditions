/* Interactive Light-Mode Operational Weather Dashboard
 * Loads real processed ERA5 bundle ONCE (~2 MB) -> 60 FPS WebGL GIS + Animated Wind + 3D ECharts-GL
 */

const VN_FULL_FIT_BOUNDS = [[101.8, 7.0], [116.8, 23.6]];
const VN_MAX_BOUNDS = [[95.0, 3.0], [123.5, 27.5]];
const VN_CENTER = [108.9, 15.65];
const VN_ZOOM = 4.2;

const REGION_VIEWS = {
  "Tây Bắc Bộ": { center: [104.0, 21.55], zoom: 6.8 },
  "Đông Bắc Bộ": { center: [106.1, 21.95], zoom: 6.8 },
  "Đồng bằng sông Hồng": { center: [106.0, 20.85], zoom: 7.5 },
  "Bắc Trung Bộ": { center: [106.2, 18.25], zoom: 6.6 },
  "Duyên hải Nam Trung Bộ": { center: [108.9, 13.75], zoom: 6.4 },
  "Tây Nguyên": { center: [108.1, 13.40], zoom: 6.8 },
  "Đông Nam Bộ": { center: [106.9, 11.15], zoom: 7.4 },
  "Đồng bằng sông Cửu Long": { center: [105.7, 10.00], zoom: 7.2 },
};

const EVENT_IMPACT_REGIONS = {
  storm_2024: {
    regions: ["Đông Bắc Bộ", "Đồng bằng sông Hồng"],
    label: "Đông Bắc Bộ & ĐB sông Hồng",
  },
  rain_2020: {
    regions: ["Bắc Trung Bộ", "Duyên hải Nam Trung Bộ"],
    label: "Bắc Trung Bộ & DH Nam Trung Bộ",
  },
  heat_2023: {
    regions: ["Tây Bắc Bộ", "Đông Bắc Bộ", "Đồng bằng sông Hồng", "Bắc Trung Bộ"],
    label: "Bắc Bộ & Bắc Trung Bộ",
  },
  cold_2016: {
    regions: ["Tây Bắc Bộ", "Đông Bắc Bộ", "Đồng bằng sông Hồng", "Bắc Trung Bộ"],
    label: "Bắc Bộ & Bắc Trung Bộ",
  },
  latest_2024: {
    regions: ["Duyên hải Nam Trung Bộ"],
    label: "Duyên hải Nam Trung Bộ",
  },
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
  eventDayIdx: 7,
  period: "2020-2024",
  opacity: 0.80,
  showWindFlow: true,
  showStations: true,
  showAlerts: true,
  selectedCity: "da_nang",
  selectedRegion: "",
  selectedRegions: [],
  selectedCluster: null,
  activeRegionLabel: "",
  zoomLevel: "national", // "national" | "region" | "city"
  subInspector: "wind",
  subTab2: "3d",
  subTab3: "charts",
  subTab4: "model",
  playing: false,
  playTimer: null,
  cmpCities: ["ha_noi", "da_nang", "tp_hcm", "lam_dong"],
  clusterQuery: "",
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
    text: dark ? "#e2edf8" : "#1e3a5f",
    strong: dark ? "#f8fafc" : "#0b223d",
    muted: dark ? "#b4cde6" : "#466586",
    axisLine: dark ? "rgba(196,224,255,0.32)" : "rgba(14, 74, 134, 0.24)",
    gridLine: dark ? "rgba(196,224,255,0.14)" : "rgba(14, 74, 134, 0.10)",
    polarLine: dark ? "rgba(196,224,255,0.22)" : "rgba(14, 74, 134, 0.16)",
    tooltipBg: dark ? "rgba(18, 34, 56, 0.94)" : "rgba(255, 255, 255, 0.95)",
    tooltipBorder: dark ? "rgba(125, 211, 252, 0.38)" : "rgba(14, 74, 134, 0.20)",
    bg3d: dark ? "#14263f" : "#c5dff5",
    radarSplit: dark ? ["rgba(255,255,255,0.04)", "rgba(255,255,255,0.09)"] : ["rgba(14, 165, 233, 0.05)", "rgba(255, 255, 255, 0.35)"],
    cmBorder: dark ? "#243e5d" : "rgba(255, 255, 255, 0.85)",
    barMuted: dark ? "rgba(180, 205, 230, 0.45)" : "#6b88a8",
    windStroke: dark ? "rgba(232, 246, 255, 0.72)" : "rgba(11, 34, 61, 0.56)",
    skyAccent: dark ? "#56ccf2" : "#0369a1",
    amberAccent: dark ? "#fbbf24" : "#d97706",
    redAccent: dark ? "#fca5a5" : "#b91c1c",
    greenAccent: dark ? "#34d399" : "#059669",
  };
}

const BASEMAP_LAYER_IDS = { bg: [], water: [], land: [], line: [] };

function cacheBasemapLayerIds() {
  BASEMAP_LAYER_IDS.bg = [];
  BASEMAP_LAYER_IDS.water = [];
  BASEMAP_LAYER_IDS.land = [];
  BASEMAP_LAYER_IDS.line = [];
  const layers = map && map.getStyle ? map.getStyle()?.layers || [] : [];
  for (const l of layers) {
    const id = l.id.toLowerCase();
    if (l.type === "background") {
      BASEMAP_LAYER_IDS.bg.push(l.id);
    } else if (l.type === "fill" && id.includes("water")) {
      BASEMAP_LAYER_IDS.water.push(l.id);
    } else if (l.type === "fill" && (id.includes("land") || id.includes("park") || id.includes("earth") || id.includes("building"))) {
      BASEMAP_LAYER_IDS.land.push(l.id);
    } else if (l.type === "line" && !id.startsWith("provinces") && !id.startsWith("island")) {
      BASEMAP_LAYER_IDS.line.push(l.id);
    }
  }
}

function applyMapTheme() {
  if (!map || !mapReady) return;
  const dark = STATE.theme === "weather";
  const bgColor = dark ? "#335073" : "#e8f2fb";
  const waterColor = dark ? "#233d5c" : "#bce0f9";
  const landColor = dark ? "#38577a" : "#edf3f8";
  const lineColor = dark ? "#4c6d92" : "#cfe0ee";

  for (const id of BASEMAP_LAYER_IDS.bg) {
    try { map.setPaintProperty(id, "background-color", bgColor); } catch (_) {}
  }
  for (const id of BASEMAP_LAYER_IDS.water) {
    try { map.setPaintProperty(id, "fill-color", waterColor); } catch (_) {}
  }
  for (const id of BASEMAP_LAYER_IDS.land) {
    try { map.setPaintProperty(id, "fill-color", landColor); } catch (_) {}
  }
  for (const id of BASEMAP_LAYER_IDS.line) {
    try { map.setPaintProperty(id, "line-color", lineColor); } catch (_) {}
  }
  try {
    map.setPaintProperty("provinces-outline", "line-color", dark ? "#dbeafe" : "#2d4a6b");
    map.setPaintProperty("provinces-outline", "line-opacity", dark ? 0.55 : 0.68);
    map.setPaintProperty("provinces-region-dim", "fill-color", dark ? "#0b192c" : "#dcebfb");
    map.setPaintProperty("provinces-region-dim", "fill-opacity", dark ? 0.50 : 0.52);
    map.setPaintProperty("provinces-region-glow", "line-color", dark ? "#fbbf24" : "#f59e0b");
    map.setPaintProperty("provinces-region-outline", "line-color", dark ? "#fde047" : "#d97706");
    map.setPaintProperty("provinces-selected", "line-color", dark ? "#7dd3fc" : "#0369a1");
    map.setPaintProperty("island-lines-layer", "line-color", dark ? "#fda4af" : "#be123c");
    map.setPaintProperty("stations-dots", "circle-stroke-color", ["case", ["==", ["get", "is_selected"], true], "#ffffff", dark ? "#1d3552" : "#0b223d"]);
  } catch (_) {}
}

// ---------------------------------------------------------------------------
// 3-Level GIS Camera Helpers (National Full Fit, Region Spotlight, City Zoom)
// ---------------------------------------------------------------------------

function getGeoBoundsByNames(geoNames, mainlandOnly = true) {
  if (!DATA || !DATA.geojson || !geoNames || !geoNames.length) return null;
  const nameSet = new Set(geoNames);
  let minLon = Infinity, minLat = Infinity, maxLon = -Infinity, maxLat = -Infinity;

  const scanRing = (ring) => {
    for (const pt of ring) {
      const lon = pt[0], lat = pt[1];
      if (typeof lon !== "number" || typeof lat !== "number") continue;
      if (lon < minLon) minLon = lon;
      if (lon > maxLon) maxLon = lon;
      if (lat < minLat) minLat = lat;
      if (lat > maxLat) maxLat = lat;
    }
  };

  for (const feat of DATA.geojson.features || []) {
    if (!nameSet.has(feat.properties?.Name)) continue;
    const geom = feat.geometry;
    if (!geom) continue;
    const polys = geom.type === "MultiPolygon" ? geom.coordinates : geom.type === "Polygon" ? [geom.coordinates] : [];
    for (const poly of polys) {
      const outer = poly[0];
      if (!outer || !outer.length) continue;
      if (mainlandOnly) {
        // Keep close-up camera centered on mainland provinces (exclude offshore Hoang Sa / Truong Sa rings)
        let ringMaxLon = -Infinity;
        for (const pt of outer) if (pt[0] > ringMaxLon) ringMaxLon = pt[0];
        if (ringMaxLon > 110.2) continue;
      }
      scanRing(outer);
    }
  }
  if (!isFinite(minLon) || !isFinite(maxLon)) return null;
  return [[minLon, minLat], [maxLon, maxLat]];
}

function updateDynamicMinZoom() {
  if (!map || !mapReady) return null;
  const pad = { top: 22, bottom: 22, left: 26, right: 26 };
  const cam = map.cameraForBounds(VN_FULL_FIT_BOUNDS, { padding: pad });
  if (cam && typeof cam.zoom === "number" && isFinite(cam.zoom)) {
    const minZ = Math.max(2.6, Math.floor((cam.zoom - 0.12) * 100) / 100);
    map.setMinZoom(minZ);
    return cam;
  }
  return null;
}

function fitVietnamBounds(animate = true) {
  if (!map || !mapReady) return;
  const pad = { top: 22, bottom: 22, left: 26, right: 26 };
  updateDynamicMinZoom();
  map.fitBounds(VN_FULL_FIT_BOUNDS, {
    padding: pad,
    duration: animate ? 850 : 0,
    essential: true,
  });
}

function syncZoomLevelUI() {
  const zNat = document.getElementById("zoomNational");
  const zReg = document.getElementById("zoomRegion");
  const zSel = document.getElementById("zoomSelected");
  const regSel = document.getElementById("regionZoomSelect");
  const regDrawer = document.getElementById("zoomRegionDrawer");
  const cityChip = document.getElementById("zoomCityChip");
  const chipLabel = document.getElementById("zoomChipLabel");
  const cityName = document.getElementById("zoomCityName");

  if (zNat) zNat.classList.toggle("active", STATE.zoomLevel === "national");
  if (zReg) zReg.classList.toggle("active", STATE.zoomLevel === "region");
  if (zSel) zSel.classList.toggle("active", STATE.zoomLevel === "city");
  if (regSel && regSel.value !== STATE.selectedRegion) {
    regSel.value = STATE.selectedRegion;
  }
  if (regDrawer) {
    regDrawer.classList.toggle("is-open", STATE.zoomLevel === "region" || STATE.selectedRegions.length > 0);
  }
  if (cityChip) {
    if (STATE.zoomLevel === "city" && CITY_BY_ID[STATE.selectedCity]) {
      cityChip.style.display = "flex";
      if (chipLabel) chipLabel.textContent = "Cận cảnh:";
      if (cityName) cityName.textContent = CITY_BY_ID[STATE.selectedCity].province_name;
    } else if (STATE.selectedCluster !== null) {
      cityChip.style.display = "flex";
      if (chipLabel) chipLabel.textContent = "Cụm khí hậu:";
      if (cityName) cityName.textContent = `Cụm ${STATE.selectedCluster}`;
    } else if (STATE.zoomLevel === "region" && STATE.selectedRegions.length > 1 && STATE.activeRegionLabel) {
      cityChip.style.display = "flex";
      if (chipLabel) chipLabel.textContent = "Vùng ảnh hưởng:";
      if (cityName) cityName.textContent = STATE.activeRegionLabel;
    } else {
      cityChip.style.display = "none";
    }
  }
  syncAllGliders();
}

function applyRegionHighlight(regionOrList, labelOverride = "") {
  STATE.selectedCluster = null;
  const list = Array.isArray(regionOrList)
    ? regionOrList.filter(Boolean)
    : (regionOrList ? [regionOrList] : []);
  STATE.selectedRegions = list;
  STATE.selectedRegion = list.length === 1 ? list[0] : "";
  STATE.activeRegionLabel = labelOverride || (list.length === 1 ? list[0] : list.join(" & "));
  if (!map || !mapReady) return;
  if (!list.length) {
    const noneFilter = ["==", ["get", "Name"], "__NONE__"];
    map.setFilter("provinces-region-dim", noneFilter);
    map.setFilter("provinces-region-glow", noneFilter);
    map.setFilter("provinces-region-outline", noneFilter);
    return;
  }
  const regionSet = new Set(list);
  const regionGeoNames = DATA.cities
    .filter((c) => regionSet.has(c.region))
    .map((c) => c.geojson_name);
  if (!regionGeoNames.length) {
    applyRegionHighlight([]);
    return;
  }
  map.setFilter("provinces-region-dim", ["!", ["in", ["get", "Name"], ["literal", regionGeoNames]]]);
  map.setFilter("provinces-region-glow", ["in", ["get", "Name"], ["literal", regionGeoNames]]);
  map.setFilter("provinces-region-outline", ["in", ["get", "Name"], ["literal", regionGeoNames]]);
}

function flyToRegions(regionList, labelOverride = "", skipMapUpdate = false) {
  const list = Array.isArray(regionList) ? regionList.filter(Boolean) : (regionList ? [regionList] : []);
  if (!list.length) {
    STATE.zoomLevel = "national";
    applyRegionHighlight([]);
    syncZoomLevelUI();
    fitVietnamBounds(true);
    if (!skipMapUpdate) updateMapAndInspector();
    return;
  }
  STATE.zoomLevel = "region";
  applyRegionHighlight(list, labelOverride);
  syncZoomLevelUI();
  if (map && mapReady) {
    const regionSet = new Set(list);
    const regionGeoNames = DATA.cities
      .filter((c) => regionSet.has(c.region))
      .map((c) => c.geojson_name);
    const bounds = getGeoBoundsByNames(regionGeoNames, true);
    if (bounds) {
      const rightPad = Math.min(225, Math.round(map.getContainer().clientWidth * 0.26));
      map.fitBounds(bounds, {
        padding: { top: 40, bottom: 40, left: 44, right: rightPad },
        maxZoom: list.length > 1 ? 7.35 : 7.9,
        duration: 900,
        essential: true,
      });
    } else if (list.length === 1 && REGION_VIEWS[list[0]]) {
      const v = REGION_VIEWS[list[0]];
      map.flyTo({ center: v.center, zoom: v.zoom, speed: 1.4 });
    }
  }
  if (!skipMapUpdate) updateMapAndInspector();
}

function flyToRegion(regionName) {
  flyToRegions(regionName ? [regionName] : [], regionName || "", false);
}

function flyToCluster(clusterId) {
  const cidNum = Number(clusterId);
  const clusterCities = DATA.cities.filter((c) => c.cluster_id === cidNum);
  if (!clusterCities.length) return;
  STATE.selectedCluster = cidNum;
  STATE.selectedRegions = [];
  STATE.selectedRegion = "";
  STATE.activeRegionLabel = "";
  STATE.zoomLevel = "region";
  syncZoomLevelUI();
  if (map && mapReady) {
    const geoNames = clusterCities.map((c) => c.geojson_name);
    map.setFilter("provinces-region-dim", ["!", ["in", ["get", "Name"], ["literal", geoNames]]]);
    map.setFilter("provinces-region-glow", ["in", ["get", "Name"], ["literal", geoNames]]);
    map.setFilter("provinces-region-outline", ["in", ["get", "Name"], ["literal", geoNames]]);
    const bounds = getGeoBoundsByNames(geoNames, true);
    if (bounds) {
      const rightPad = Math.min(225, Math.round(map.getContainer().clientWidth * 0.26));
      map.fitBounds(bounds, {
        padding: { top: 40, bottom: 40, left: 44, right: rightPad },
        maxZoom: 7.0,
        duration: 900,
        essential: true,
      });
    }
  }
}

function focusClusterOnMap(clusterId) {
  STATE.mode = "cluster";
  STATE.layer = "cluster_id";
  const modeSel = document.getElementById("modeSelect");
  if (modeSel) modeSel.value = "cluster";
  populateLayerSelect();
  switchTab("map");
  flyToCluster(clusterId);
  updateMapAndInspector();
}

function getEventDates(ev) {
  if (!ev || !ev.windows) return [];
  const first = Object.values(ev.windows)[0];
  return (first && Array.isArray(first.dates)) ? first.dates : [];
}

function getEventPeakDayIdx(ev) {
  const dates = getEventDates(ev);
  if (!dates.length) return 0;
  if (ev && ev.date) {
    const parts = String(ev.date).split("-");
    if (parts.length === 3) {
      const ddmm = `${parts[2]}/${parts[1]}`;
      const idx = dates.indexOf(ddmm);
      if (idx !== -1) return idx;
    }
  }
  return Math.floor(dates.length / 2);
}

function stopTimelinePlayback() {
  if (!STATE.playing) return;
  STATE.playing = false;
  clearInterval(STATE.playTimer);
  const playBtn = document.getElementById("btnPlayMonths");
  if (playBtn) {
    playBtn.classList.remove("playing");
    playBtn.textContent = "▶ Phát";
  }
}

function activateHistoricEvent(evId) {
  const ev = EVENT_BY_ID[evId];
  if (!ev) return;
  stopTimelinePlayback();
  STATE.mode = "event";
  STATE.eventId = evId;
  STATE.eventDayIdx = getEventPeakDayIdx(ev);
  STATE.layer = ev.default_layer;
  const modeSel = document.getElementById("modeSelect");
  const evSel = document.getElementById("eventSelect");
  if (modeSel) modeSel.value = "event";
  if (evSel) evSel.value = evId;
  populateLayerSelect();

  if (ev.focus_city && CITY_BY_ID[ev.focus_city]) {
    STATE.selectedCity = ev.focus_city;
    const citySel = document.getElementById("citySearchSelect");
    if (citySel) citySel.value = ev.focus_city;
  }

  const fallbackReg = CITY_BY_ID[ev.focus_city]?.region || "";
  const impact = EVENT_IMPACT_REGIONS[evId] || {
    regions: fallbackReg ? [fallbackReg] : [],
    label: fallbackReg,
  };
  flyToRegions(impact.regions, impact.label, true);
  updateMapAndInspector();
}

function flyToProvince(cityId) {
  const c = CITY_BY_ID[cityId];
  if (!c || !map || !mapReady) return;
  const bounds = getGeoBoundsByNames([c.geojson_name], true);
  if (bounds) {
    const rightPad = Math.min(235, Math.round(map.getContainer().clientWidth * 0.28));
    map.fitBounds(bounds, {
      padding: { top: 58, bottom: 58, left: 64, right: rightPad },
      maxZoom: 8.6,
      duration: 850,
      essential: true,
    });
  } else {
    map.flyTo({ center: [c.longitude, c.latitude], zoom: 8.0, speed: 1.4 });
  }
}

const CHART_FONT_SANS = "'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, sans-serif";
const CHART_FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, monospace";

function getOrCreateChart(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  if (!CHARTS[id]) {
    const inst = echarts.init(el);
    const origSetOption = inst.setOption.bind(inst);
    inst.setOption = (option, ...rest) => {
      if (option && typeof option === "object") {
        option = {
          ...option,
          textStyle: { fontFamily: CHART_FONT_SANS, ...(option.textStyle || {}) },
        };
      }
      return origSetOption(option, ...rest);
    };
    CHARTS[id] = inst;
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
    const dates = getEventDates(ev);
    const peakIdx = getEventPeakDayIdx(ev);
    const idx = Math.max(0, Math.min(STATE.eventDayIdx, Math.max(0, dates.length - 1)));
    STATE.eventDayIdx = idx;
    const isPeak = idx === peakIdx;
    for (const c of DATA.cities) {
      const snap = snapMap[c.city_id] || {};
      const w = ev.windows && ev.windows[c.city_id];
      if (!isPeak && w && w.dates && idx < w.dates.length) {
        const tMean = typeof w.temp[idx] === "number" ? w.temp[idx] : snap.temperature_mean;
        const dMax = (typeof snap.temperature_max === "number" && typeof snap.temperature_mean === "number")
          ? Math.max(1.5, snap.temperature_max - snap.temperature_mean)
          : 3.5;
        const dMin = (typeof snap.temperature_min === "number" && typeof snap.temperature_mean === "number")
          ? Math.max(1.5, snap.temperature_mean - snap.temperature_min)
          : 3.5;
        rows.push({
          ...c,
          ...snap,
          precipitation_sum: typeof w.precip[idx] === "number" ? w.precip[idx] : snap.precipitation_sum,
          temperature_mean: tMean,
          temperature_max: typeof tMean === "number" ? +(tMean + dMax).toFixed(1) : snap.temperature_max,
          temperature_min: typeof tMean === "number" ? +(tMean - dMin).toFixed(1) : snap.temperature_min,
          relative_humidity_mean: typeof w.hum[idx] === "number" ? w.hum[idx] : snap.relative_humidity_mean,
          wind_speed_max: null,
        });
      } else {
        rows.push({ ...c, ...snap });
      }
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

const ALERT_STYLE_BY_TYPE = {
  rain: { stroke: "#dc2626", fill: "rgba(220, 38, 38, 0.24)", pillCls: "pill-red", textColor: "#f87171" },
  wind: { stroke: "#e11d48", fill: "rgba(225, 29, 72, 0.24)", pillCls: "pill-red", textColor: "#fb7185" },
  heat: { stroke: "#f59e0b", fill: "rgba(245, 158, 11, 0.24)", pillCls: "pill-amber", textColor: "#fbbf24" },
  cold: { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.26)", pillCls: "pill-sky", textColor: "#38bdf8" },
  humidity: { stroke: "#0284c7", fill: "rgba(2, 132, 199, 0.22)", pillCls: "pill-sky", textColor: "#38bdf8" },
};

function getAllowedAlertTypesForLayer(layerKey) {
  if (layerKey === "precipitation_sum" || layerKey === "precip_mm" || layerKey === "rain_days") return ["rain"];
  if (layerKey === "wind_speed_max") return ["wind"];
  if (layerKey === "temperature_mean" || layerKey === "temperature_max" || layerKey === "temp_mean" || layerKey === "temp_max") return ["heat", "cold"];
  if (layerKey === "relative_humidity_mean" || layerKey === "humidity_mean") return ["humidity"];
  return null;
}

function computeCapAlerts(rows) {
  const alerts = [];
  if (STATE.mode === "monthly") {
    const heavy = rows.filter((r) => (r.precip_mm || 0) >= 300).sort((a, b) => b.precip_mm - a.precip_mm);
    if (heavy.length) {
      alerts.push({
        type: "rain",
        icon: "⛈",
        shortLabel: "Mưa lớn mùa",
        nounLabel: "mưa lớn",
        thresholdText: "≥300 mm/tháng",
        peakText: `${heavy[0].province_name} ${heavy[0].precip_mm.toFixed(0)}mm`,
        targetLayer: "precip_mm",
        cls: "pill-red",
        count: heavy.length,
        cityId: heavy[0].city_id,
        ids: new Set(heavy.map((x) => x.city_id)),
        reasons: Object.fromEntries(heavy.map((x) => [x.city_id, `Mưa lớn ${x.precip_mm.toFixed(0)} mm`])),
      });
    }
    const hot = rows.filter((r) => (r.temp_max || 0) >= 33).sort((a, b) => b.temp_max - a.temp_max);
    if (hot.length) {
      alerts.push({
        type: "heat",
        icon: "☀️",
        shortLabel: "Nền nhiệt cao",
        nounLabel: "nhiệt cao",
        thresholdText: "≥33°C",
        peakText: `${hot[0].province_name} ${hot[0].temp_max.toFixed(1)}°C`,
        targetLayer: "temp_max",
        cls: "pill-amber",
        count: hot.length,
        cityId: hot[0].city_id,
        ids: new Set(hot.map((x) => x.city_id)),
        reasons: Object.fromEntries(hot.map((x) => [x.city_id, `Nhiệt cao ${x.temp_max.toFixed(1)}°C`])),
      });
    }
    const hum = rows.filter((r) => (r.humidity_mean || 0) >= 85).sort((a, b) => b.humidity_mean - a.humidity_mean);
    if (hum.length) {
      alerts.push({
        type: "humidity",
        icon: "💧",
        shortLabel: "Độ ẩm cao",
        nounLabel: "ẩm cao",
        thresholdText: "≥85%",
        peakText: `${hum[0].province_name} ${hum[0].humidity_mean.toFixed(0)}%`,
        targetLayer: "humidity_mean",
        cls: "pill-sky",
        count: hum.length,
        cityId: hum[0].city_id,
        ids: new Set(hum.map((x) => x.city_id)),
        reasons: Object.fromEntries(hum.map((x) => [x.city_id, `Độ ẩm ${x.humidity_mean.toFixed(1)}%`])),
      });
    }
  } else if (STATE.mode === "event") {
    // NCHMF / Beaufort standardized meteorological thresholds
    const heavy = rows.filter((r) => (r.precipitation_sum || 0) >= 50).sort((a, b) => b.precipitation_sum - a.precipitation_sum);
    if (heavy.length) {
      alerts.push({
        type: "rain",
        icon: "⛈",
        shortLabel: "Mưa to–rất to",
        nounLabel: "mưa to",
        thresholdText: "≥50 mm/ngày",
        peakText: `${heavy[0].province_name} ${heavy[0].precipitation_sum.toFixed(0)}mm`,
        targetLayer: "precipitation_sum",
        cls: "pill-red",
        count: heavy.length,
        cityId: heavy[0].city_id,
        ids: new Set(heavy.map((x) => x.city_id)),
        reasons: Object.fromEntries(heavy.map((x) => [x.city_id, `${x.precipitation_sum >= 100 ? "Mưa rất to" : "Mưa to"} ${x.precipitation_sum.toFixed(1)} mm`])),
      });
    }
    const windy = rows.filter((r) => (r.wind_speed_max || 0) >= 39).sort((a, b) => b.wind_speed_max - a.wind_speed_max);
    if (windy.length) {
      alerts.push({
        type: "wind",
        icon: "💨",
        shortLabel: "Gió mạnh ≥cấp 6",
        nounLabel: "gió mạnh",
        thresholdText: "≥39 km/h",
        peakText: `${windy[0].province_name} ${windy[0].wind_speed_max.toFixed(0)}km/h`,
        targetLayer: "wind_speed_max",
        cls: "pill-red",
        count: windy.length,
        cityId: windy[0].city_id,
        ids: new Set(windy.map((x) => x.city_id)),
        reasons: Object.fromEntries(windy.map((x) => [x.city_id, `Gió mạnh ${x.wind_speed_max.toFixed(1)} km/h`])),
      });
    }
    const hot = rows.filter((r) => (r.temperature_max || 0) >= 37).sort((a, b) => b.temperature_max - a.temperature_max);
    if (hot.length) {
      alerts.push({
        type: "heat",
        icon: "☀️",
        shortLabel: "Nắng nóng gay gắt",
        nounLabel: "nắng nóng",
        thresholdText: "≥37°C",
        peakText: `${hot[0].province_name} ${hot[0].temperature_max.toFixed(1)}°C`,
        targetLayer: "temperature_max",
        cls: "pill-amber",
        count: hot.length,
        cityId: hot[0].city_id,
        ids: new Set(hot.map((x) => x.city_id)),
        reasons: Object.fromEntries(hot.map((x) => [x.city_id, `Nắng nóng ${x.temperature_max.toFixed(1)}°C`])),
      });
    }
    const cold = rows.filter((r) => (r.temperature_min ?? 99) <= 10).sort((a, b) => a.temperature_min - b.temperature_min);
    if (cold.length) {
      alerts.push({
        type: "cold",
        icon: "❄️",
        shortLabel: "Rét đậm–hại",
        nounLabel: "rét đậm",
        thresholdText: "≤10°C",
        peakText: `${cold[0].province_name} ${cold[0].temperature_min.toFixed(1)}°C`,
        targetLayer: "temperature_mean",
        cls: "pill-sky",
        count: cold.length,
        cityId: cold[0].city_id,
        ids: new Set(cold.map((x) => x.city_id)),
        reasons: Object.fromEntries(cold.map((x) => [x.city_id, `Rét hại ${x.temperature_min.toFixed(1)}°C`])),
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
    minZoom: 2.8,
    maxZoom: 10.5,
    maxBounds: VN_MAX_BOUNDS,
    preserveDrawingBuffer: true,
    attributionControl: true,
  });

  map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "top-left");

  map.on("load", () => {
    // Cache basemap layer IDs ONCE before adding the 4.2 MB GeoJSON source (avoids expensive map.getStyle() deep-clone)
    cacheBasemapLayerIds();
    for (const id of BASEMAP_LAYER_IDS.water) {
      try { map.setPaintProperty(id, "fill-color", "#dceefb"); } catch (_) {}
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
      id: "provinces-region-dim",
      type: "fill",
      source: "provinces",
      filter: ["==", ["get", "Name"], "__NONE__"],
      paint: { "fill-color": "#0b192c", "fill-opacity": 0.50 },
    });
    map.addLayer({
      id: "provinces-region-glow",
      type: "line",
      source: "provinces",
      filter: ["==", ["get", "Name"], "__NONE__"],
      paint: { "line-color": "#fbbf24", "line-width": 7.0, "line-blur": 4.0, "line-opacity": 0.55 },
    });
    map.addLayer({
      id: "provinces-region-outline",
      type: "line",
      source: "provinces",
      filter: ["==", ["get", "Name"], "__NONE__"],
      paint: { "line-color": "#fde047", "line-width": 2.4, "line-opacity": 0.95 },
    });
    map.addLayer({
      id: "provinces-selected",
      type: "line",
      source: "provinces",
      filter: ["==", ["get", "Name"], ""],
      paint: { "line-color": "#0284c7", "line-width": 3.2 },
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
        "circle-radius": 11.5,
        "circle-color": ["coalesce", ["get", "alert_fill"], "rgba(220, 38, 38, 0.24)"],
        "circle-stroke-width": 1.8,
        "circle-stroke-color": ["coalesce", ["get", "alert_color"], "#dc2626"],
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

    // Interactions: Hover Tooltip & Click-to-Inspect (GPU-composited Liquid Glass lens)
    const tip = document.getElementById("mapHoverTip");
    const onMove = (e) => {
      const f = e.features && e.features[0];
      if (!f) return;
      const geoName = f.properties.Name || f.properties.geojson_name;
      const city = CITY_BY_GEO[geoName] || CITY_BY_ID[f.properties.city_id];
      if (!city) return;
      map.getCanvas().style.cursor = "pointer";
      const valText = f.properties._val_display || getLiveMetricText(city.city_id);
      const alertInfo = LAST_ALERT_INFO_BY_ID[city.city_id];
      const alertLine = alertInfo
        ? `<br/><span style="color:${alertInfo.stroke};font-weight:700;font-size:11.5px;">● Cảnh báo: ${escapeHtml(alertInfo.reason)}</span>`
        : "";
      tip.innerHTML = `<strong>${city.province_name}</strong> · ${city.region}<br/>${getCurrentLayerSpec().label}: <strong>${valText}</strong>${alertLine}<br/><span style="color:var(--ink-muted);font-size:11px;">Nhấn để phóng cận cảnh trạm</span>`;
      const tx = Math.min(Math.max(10, e.point.x + 14), Math.max(10, map.getContainer().clientWidth - 265));
      const ty = Math.min(Math.max(10, e.point.y - 20), Math.max(10, map.getContainer().clientHeight - 86));
      tip.style.setProperty("--tx", `${tx}px`);
      tip.style.setProperty("--ty", `${ty}px`);
      tip.classList.add("visible");
    };
    const onLeave = () => {
      map.getCanvas().style.cursor = "";
      tip.classList.remove("visible");
    };
    const onClick = (e) => {
      const f = e.features && e.features[0];
      if (!f) return;
      const cid = f.properties.city_id || (CITY_BY_GEO[f.properties.Name] && CITY_BY_GEO[f.properties.Name].city_id);
      if (cid) selectCity(cid, true);
    };
    map.on("mousemove", "provinces-fill", onMove);
    map.on("mouseleave", "provinces-fill", onLeave);
    map.on("click", "provinces-fill", onClick);
    map.on("mousemove", "stations-dots", onMove);
    map.on("mouseleave", "stations-dots", onLeave);
    map.on("click", "stations-dots", onClick);

    map.on("resize", resizeWindCanvas);
    const mapCardEl = document.querySelector(".map-card");
    if (mapCardEl && typeof ResizeObserver !== "undefined") {
      let mapResizeRaf = null;
      const ro = new ResizeObserver(() => {
        if (mapResizeRaf) cancelAnimationFrame(mapResizeRaf);
        mapResizeRaf = requestAnimationFrame(() => {
          if (map && STATE.tab === "map") {
            map.resize();
            resizeWindCanvas();
            updateDynamicMinZoom();
            if (STATE.zoomLevel === "national") {
              fitVietnamBounds(false);
            }
          }
        });
      });
      ro.observe(mapCardEl);
    }
    const inspectorEl = document.querySelector(".inspector-panel");
    if (inspectorEl && typeof ResizeObserver !== "undefined") {
      let inspResizeRaf = null;
      const inspRo = new ResizeObserver(() => {
        if (inspResizeRaf) cancelAnimationFrame(inspResizeRaf);
        inspResizeRaf = requestAnimationFrame(() => {
          if (STATE.tab === "map") {
            ["chartMeteogram", "chartWindRose", "chartPeriodShift", "chartTopRanking"].forEach((id) => {
              if (CHARTS[id]) CHARTS[id].resize();
            });
          }
        });
      });
      inspRo.observe(inspectorEl);
    }
    mapReady = true;
    applyMapTheme();
    fitVietnamBounds(false);
    resizeWindCanvas();
    updateMapAndInspector();
    startWindLoop();
  });
}

let LAST_SLICE_BY_ID = {};
let LAST_ALERT_INFO_BY_ID = {};
function getLiveMetricText(cid) {
  const row = LAST_SLICE_BY_ID[cid];
  const spec = getCurrentLayerSpec();
  if (!row) return "—";
  if (spec.scale === "cluster") return `Cụm ${row.cluster_id}: ${row.cluster_label}`;
  const v = row[spec.key];
  if (v === null || v === undefined) return "—";
  return `${Number(v).toFixed(spec.unit === "mm" || spec.unit === "mm/năm" ? 0 : 1)} ${spec.unit}`;
}

function updateAtmosphericMood(alerts) {
  let mood = "clear";
  if (STATE.mode === "event") {
    if (STATE.eventId === "storm_2024" || STATE.eventId === "rain_2020") mood = "storm";
    else if (STATE.eventId === "heat_2023") mood = "heat";
    else if (STATE.eventId === "cold_2016") mood = "cold";
  } else if (STATE.mode === "monthly") {
    const types = new Set((alerts || []).map((a) => a.type));
    if ((STATE.layer === "precip_mm" || STATE.layer === "rain_days") && types.has("rain")) mood = "storm";
    else if ((STATE.layer === "temp_max" || STATE.layer === "temp_mean") && types.has("heat")) mood = "heat";
  }
  document.documentElement.setAttribute("data-mood", mood);
}

function updateMapAndInspector() {
  const rows = computeActiveSlice();
  LAST_SLICE_BY_ID = {};
  for (const r of rows) LAST_SLICE_BY_ID[r.city_id] = r;

  const spec = getCurrentLayerSpec();
  const isCluster = spec.scale === "cluster";
  const isDelta = STATE.mode === "period" && STATE.period === "delta";
  const scaleArr = SCALES[isDelta ? "delta" : spec.scale] || SCALES.precip;

  // Alerts: sync map ring color & visibility with active meteorological layer
  const alerts = computeCapAlerts(rows);
  const allowedTypes = getAllowedAlertTypesForLayer(spec.key);
  const ringAlerts = allowedTypes ? alerts.filter((a) => allowedTypes.includes(a.type)) : alerts;

  const alertInfoById = {};
  for (const a of ringAlerts) {
    const st = ALERT_STYLE_BY_TYPE[a.type] || ALERT_STYLE_BY_TYPE.rain;
    for (const id of a.ids) {
      if (!alertInfoById[id]) {
        alertInfoById[id] = {
          type: a.type,
          nounLabel: a.nounLabel || "cảnh báo",
          stroke: st.stroke,
          fill: st.fill,
          pillCls: st.pillCls,
          reason: (a.reasons && a.reasons[id]) || "Vượt ngưỡng",
        };
      }
    }
  }
  LAST_ALERT_INFO_BY_ID = alertInfoById;
  renderCapAlertStrip(alerts, allowedTypes);
  updateAtmosphericMood(alerts);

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

  // Update floating scientific legend (including live alert ring cue)
  updateLegendCard(spec, scaleArr, vmin, vmax, isCluster, ringAlerts);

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
    const showSelOutline = STATE.zoomLevel === "city" && selCity;
    map.setFilter("provinces-selected", ["==", ["get", "Name"], showSelOutline ? selCity.geojson_name : "__NONE__"]);

    const stationFeatures = rows.map((r) => {
      const aInfo = alertInfoById[r.city_id] || null;
      return {
        type: "Feature",
        properties: {
          city_id: r.city_id,
          geojson_name: r.geojson_name,
          is_selected: STATE.zoomLevel === "city" && r.city_id === STATE.selectedCity,
          is_alert: Boolean(aInfo),
          alert_color: aInfo ? aInfo.stroke : "#dc2626",
          alert_fill: aInfo ? aInfo.fill : "rgba(220, 38, 38, 0.24)",
          _val_display: getLiveMetricText(r.city_id),
        },
        geometry: { type: "Point", coordinates: [r.longitude, r.latitude] },
      };
    });
    map.getSource("stations").setData({ type: "FeatureCollection", features: stationFeatures });
    map.setLayoutProperty("stations-dots", "visibility", STATE.showStations ? "visible" : "none");
    map.setLayoutProperty("stations-alert-ring", "visibility", STATE.showAlerts ? "visible" : "none");
  }

  // Update Timeline Bar visibility (Monthly 12-Month OR Event 15-Day Animation)
  const tlBar = document.getElementById("monthlyTimelineBar");
  const monthBar = document.getElementById("monthBtnBar");
  const evDayBar = document.getElementById("eventDayBar");
  if (STATE.mode === "monthly") {
    tlBar.style.display = "flex";
    if (monthBar) monthBar.style.display = "grid";
    if (evDayBar) evDayBar.style.display = "none";
    document.getElementById("timelineCaption").textContent = `Trung bình khí hậu Tháng ${STATE.month} · Giai đoạn 2010–2024`;
    document.getElementById("timelineSeasonPill").textContent = SEASON_TEXT[STATE.month] || "";
    document.querySelectorAll(".month-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.month) === STATE.month);
    });
  } else if (STATE.mode === "event") {
    const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
    const dates = getEventDates(ev);
    const peakIdx = getEventPeakDayIdx(ev);
    tlBar.style.display = dates.length ? "flex" : "none";
    if (monthBar) monthBar.style.display = "none";
    if (evDayBar && dates.length) {
      evDayBar.style.display = "grid";
      const evShort = ev.label.split("·")[0].trim();
      const yearStr = (ev.date || "").slice(0, 4);
      document.getElementById("timelineCaption").textContent = `${evShort} · Ngày ${dates[STATE.eventDayIdx]}/${yearStr}`;
      document.getElementById("timelineSeasonPill").textContent = STATE.eventDayIdx === peakIdx ? "★ Đỉnh sự kiện" : "Diễn biến 15 ngày (Mưa · Nhiệt · Ẩm)";
      evDayBar.innerHTML = dates
        .map(
          (d, i) =>
            `<button type="button" class="event-day-btn ${i === STATE.eventDayIdx ? "active" : ""} ${i === peakIdx ? "is-peak" : ""}" data-day-idx="${i}" title="${i === peakIdx ? "Ngày đỉnh sự kiện" : "Xem diễn biến ngày " + d}">${d}</button>`
        )
        .join("");
      evDayBar.querySelectorAll(".event-day-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const nextIdx = Number(btn.dataset.dayIdx);
          STATE.eventDayIdx = nextIdx;
          if (nextIdx !== peakIdx && !["precipitation_sum", "temperature_mean", "temperature_max", "relative_humidity_mean"].includes(STATE.layer)) {
            STATE.layer = "precipitation_sum";
            populateLayerSelect();
          }
          updateMapAndInspector();
        });
      });
    }
  } else {
    tlBar.style.display = "none";
  }
  document.querySelectorAll(".mini-evt-btn").forEach((b) => {
    b.classList.toggle("active", STATE.mode === "event" && b.dataset.event === STATE.eventId);
  });
  syncAllGliders();

  // Update Right Inspector Panel
  updateStationInspector(alertInfoById);
}

function updateLegendCard(spec, scaleArr, vmin, vmax, isCluster, ringAlerts = []) {
  const titleEl = document.getElementById("legendTitle");
  const barEl = document.getElementById("legendBar");
  const ticksEl = document.getElementById("legendTicks");
  const catsEl = document.getElementById("legendCats");
  const alertNoteEl = document.getElementById("legendAlertNote");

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

  if (alertNoteEl) {
    if (STATE.showAlerts && ringAlerts && ringAlerts.length) {
      const primary = ringAlerts[0];
      const st = ALERT_STYLE_BY_TYPE[primary.type] || ALERT_STYLE_BY_TYPE.rain;
      alertNoteEl.style.display = "flex";
      alertNoteEl.innerHTML = `<span class="legend-alert-ring" style="border-color:${st.stroke};background:${st.fill};"></span><span>Vòng trạm: ${escapeHtml(primary.shortLabel)} ${escapeHtml(primary.thresholdText)} (${primary.count} tỉnh)</span>`;
    } else {
      alertNoteEl.style.display = "none";
    }
  }
}

function renderCapAlertStrip(alerts, allowedTypes = null) {
  const wrap = document.getElementById("capAlertChips");
  if (STATE.mode === "period" || STATE.mode === "cluster") {
    wrap.innerHTML = `<span class="alert-context-note">Chế độ phân tích khí hậu dài hạn · Chuyển sang <strong>Khí hậu 12 tháng</strong> hoặc <strong>Sự kiện thiên tai</strong> để theo dõi cảnh báo cực đoan.</span>`;
    return;
  }
  if (!alerts.length) {
    wrap.innerHTML = `<span class="pill pill-green">Ổn định · Không có tỉnh vượt ngưỡng cực đoan</span>`;
    return;
  }

  const isLayerMatch = (a) => !allowedTypes || allowedTypes.includes(a.type);
  // Put the alert matching the active map layer first so the user sees 1-to-1 sync immediately
  const ordered = [...alerts].sort((a, b) => Number(isLayerMatch(b)) - Number(isLayerMatch(a)));

  wrap.innerHTML = ordered
    .map((a) => {
      const matched = isLayerMatch(a);
      const stateCls = matched ? "is-active-layer" : "is-secondary";
      const tip = matched
        ? `Đang hiển thị vòng cảnh báo trên bản đồ (${a.shortLabel} ${a.thresholdText})`
        : `Bấm để chuyển bản đồ sang lớp ${a.shortLabel} (${a.thresholdText})`;
      return `<button type="button" class="alert-chip-item ${a.cls} ${stateCls}" data-target-layer="${a.targetLayer || ""}" title="${escapeHtml(tip)}">${matched ? '<span class="ac-dot" aria-hidden="true"></span>' : ""}<span>${a.icon} ${escapeHtml(a.shortLabel)}</span><span class="ac-count">${a.count} tỉnh</span><span class="ac-peak">${escapeHtml(a.peakText)}</span></button>`;
    })
    .join("");

  // Option A: Clicking an alert card switches cleanly to that alert's meteorological layer while preserving current view
  wrap.querySelectorAll("[data-target-layer]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetLayer = btn.getAttribute("data-target-layer");
      if (targetLayer && STATE.layer !== targetLayer) {
        STATE.layer = targetLayer;
        populateLayerSelect();
        updateMapAndInspector();
      }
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
    // Smooth 30 FPS (33 ms) streamline cadence — silky motion, low CPU
    if (ts - lastTs < 33) return;
    lastTs = ts;

    ctx.globalCompositeOperation = "destination-in";
    ctx.fillStyle = "rgba(0, 0, 0, 0.88)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.globalCompositeOperation = "source-over";

    ctx.lineWidth = 1.5;
    ctx.lineCap = "round";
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

function selectCity(cid, shouldFly = true) {
  if (!CITY_BY_ID[cid]) return;
  STATE.selectedCity = cid;
  const sel = document.getElementById("citySearchSelect");
  if (sel) sel.value = cid;
  if (shouldFly) {
    if (STATE.selectedRegions.length || STATE.selectedCluster !== null) {
      applyRegionHighlight([]);
    }
    STATE.zoomLevel = "city";
    syncZoomLevelUI();
    flyToProvince(cid);
  }
  updateMapAndInspector();
}

function getActiveInspectorContext() {
  if (STATE.selectedCluster !== null) {
    const cities = DATA.cities.filter((c) => c.cluster_id === STATE.selectedCluster);
    const prof = (DATA.clustering.profiles || []).find((p) => p.cluster_id === STATE.selectedCluster);
    if (cities.length) {
      return {
        scope: "cluster",
        clusterId: STATE.selectedCluster,
        cities,
        panelTitle: "Hồ sơ Cụm Khí hậu",
        displayName: prof ? `Cụm ${prof.cluster_id}: ${prof.cluster_label}` : `Cụm ${STATE.selectedCluster}`,
        scopeShort: "cụm",
      };
    }
  }
  if (STATE.zoomLevel === "region" && STATE.selectedRegions.length > 0) {
    const regSet = new Set(STATE.selectedRegions);
    const cities = DATA.cities.filter((c) => regSet.has(c.region));
    if (cities.length) {
      return {
        scope: "region",
        cities,
        panelTitle: "Hồ sơ Vùng Khí hậu",
        displayName: STATE.activeRegionLabel || STATE.selectedRegions.join(" & "),
        scopeShort: "vùng",
      };
    }
  }
  if (STATE.zoomLevel === "national") {
    return {
      scope: "national",
      cities: DATA.cities,
      panelTitle: "Hồ sơ Khí hậu Toàn quốc",
      displayName: "Việt Nam",
      scopeShort: "cả nước",
    };
  }
  return { scope: "city", cityId: STATE.selectedCity };
}

function avgValid(arr) {
  const nums = arr.filter((v) => typeof v === "number" && isFinite(v));
  if (!nums.length) return null;
  return nums.reduce((s, v) => s + v, 0) / nums.length;
}

function maxValid(arr) {
  const nums = arr.filter((v) => typeof v === "number" && isFinite(v));
  if (!nums.length) return null;
  return Math.max(...nums);
}

function applyInspectorSubtabVisibility(allowRank) {
  const rankBtn = document.getElementById("btnSubRank");
  if (rankBtn) rankBtn.style.display = allowRank ? "inline-block" : "none";
  if (!allowRank && STATE.subInspector === "rank") {
    STATE.subInspector = "wind";
  }
  document.querySelectorAll(".subtab-btn").forEach((x) => x.classList.toggle("active", x.dataset.sub === STATE.subInspector));
  const elW = document.getElementById("chartWindRose");
  const elP = document.getElementById("chartPeriodShift");
  const elR = document.getElementById("chartTopRanking");
  if (elW) elW.style.display = STATE.subInspector === "wind" ? "block" : "none";
  if (elP) elP.style.display = STATE.subInspector === "period" ? "block" : "none";
  if (elR) elR.style.display = allowRank && STATE.subInspector === "rank" ? "block" : "none";
  syncAllGliders();
}

function renderActiveInspectorCharts() {
  const ctx = getActiveInspectorContext();
  if (ctx.scope === "city") {
    renderStationMeteogram(ctx.cityId);
    renderStationWindRose(ctx.cityId);
    renderStationPeriodChart(ctx.cityId);
  } else {
    renderGroupMeteogram(ctx.cities, ctx.scopeShort);
    renderGroupWindRose(ctx.cities);
    renderGroupPeriodChart(ctx.cities);
    renderGroupTopRanking(ctx.cities);
  }
}

function updateStationInspector(alertInfoById) {
  const ctx = getActiveInspectorContext();
  if (ctx.scope !== "city") {
    renderGroupInspector(ctx, alertInfoById);
    return;
  }

  const cid = ctx.cityId;
  const row = LAST_SLICE_BY_ID[cid] || CITY_BY_ID[cid];
  if (!row) return;

  const headEl = document.getElementById("inspectorPanelHead");
  if (headEl) headEl.textContent = "Hồ sơ Trạm Quan trắc";
  const topWrap = document.getElementById("regionTopCities");
  if (topWrap) topWrap.style.display = "none";

  document.getElementById("stName").textContent = row.province_name;
  const coordsEl = document.getElementById("stCoords");
  coordsEl.innerHTML = `<span class="station-region-line">${escapeHtml(row.region)} · Cao ${Math.round(row.elevation)} m</span><span class="station-coord-line">Tọa độ: ${row.latitude.toFixed(2)}°B, ${row.longitude.toFixed(2)}°Đ</span>`;

  const alPill = document.getElementById("stAlertPill");
  const aInfo = alertInfoById && alertInfoById[cid];
  if (aInfo) {
    alPill.className = `pill ${aInfo.pillCls}`;
    alPill.textContent = aInfo.reason;
  } else {
    alPill.className = "pill pill-green";
    alPill.textContent = "Ổn định";
  }

  document.getElementById("stClusterPill").textContent = `Cụm ${row.cluster_id}: ${row.cluster_label}`;
  const gridPill = document.getElementById("stGridPill");
  if (row.shares_era5_grid) {
    gridPill.style.display = "inline-flex";
    gridPill.textContent = `Chung ô lưới 0.25° với ${row.shared_grid_partner}`;
  } else {
    gridPill.style.display = "none";
  }

  const lblT = document.getElementById("stTempLbl");
  const lblP = document.getElementById("stPrecipLbl");
  const lblH = document.getElementById("stHumLbl");
  if (lblT) lblT.textContent = "Nhiệt độ";
  if (lblP) lblP.textContent = "Lượng mưa";
  if (lblH) lblH.textContent = "Độ ẩm";

  // 4 Mini Metric Tiles (with smooth Liquid Glass number interpolation)
  if (STATE.mode === "event") {
    animateKpiValue("stTemp", row.temperature_mean, 1, " °C");
    animateKpiValue("stPrecip", row.precipitation_sum, 1, " mm");
    animateKpiValue("stHum", row.relative_humidity_mean, 1, " %");
    document.getElementById("stFourthLbl").textContent = "Gió cực đại";
    animateKpiValue("stFourth", row.wind_speed_max, 1, " km/h");
  } else if (STATE.mode === "monthly") {
    animateKpiValue("stTemp", row.temp_mean, 1, " °C");
    animateKpiValue("stPrecip", row.precip_mm, 0, " mm");
    animateKpiValue("stHum", row.humidity_mean, 1, " %");
    document.getElementById("stFourthLbl").textContent = "Áp suất";
    animateKpiValue("stFourth", row.pressure_msl_mean, 1, " hPa");
  } else {
    const isDeltaMode = STATE.mode === "period" && STATE.period === "delta";
    animateKpiValue("stTemp", row.temp_mean_annual, isDeltaMode ? 2 : 1, " °C", isDeltaMode);
    animateKpiValue("stPrecip", row.precip_annual_mean_mm, 0, " mm", isDeltaMode);
    animateKpiValue("stHum", row.humidity_mean_annual, 1, " %", isDeltaMode);
    document.getElementById("stFourthLbl").textContent = "Ngày mưa lớn";
    animateKpiValue("stFourth", row.heavy_rain_days_per_year, 1, " ngày", isDeltaMode);
  }

  applyInspectorSubtabVisibility(false);
  renderStationMeteogram(cid);
  renderStationWindRose(cid);
  renderStationPeriodChart(cid);
}

function renderGroupInspector(ctx, alertInfoById) {
  const { scope, cities, panelTitle, displayName, scopeShort } = ctx;
  const rows = cities.map((c) => LAST_SLICE_BY_ID[c.city_id] || c);

  const headEl = document.getElementById("inspectorPanelHead");
  if (headEl) headEl.textContent = panelTitle;

  const avgElev = Math.round(avgValid(cities.map((c) => c.elevation)) || 0);
  const spec = getCurrentLayerSpec();
  const isClusterLayer = spec.scale === "cluster";
  const rankKey = isClusterLayer ? "precip_annual_mean_mm" : spec.key;
  const rankUnit = isClusterLayer ? "mm" : spec.unit;
  const isColdFocus = STATE.mode === "event" && STATE.eventId === "cold_2016" && (rankKey === "temperature_mean" || rankKey === "temperature_max");
  const isDeltaRank = STATE.mode === "period" && STATE.period === "delta";

  const ranked = rows
    .filter((r) => typeof r[rankKey] === "number" && isFinite(r[rankKey]))
    .sort((a, b) => {
      if (isColdFocus) return a[rankKey] - b[rankKey];
      if (isDeltaRank) return Math.abs(b[rankKey]) - Math.abs(a[rankKey]);
      return b[rankKey] - a[rankKey];
    });

  const fmtRankVal = (v) => {
    const dec = rankUnit === "mm" || rankUnit === "mm/năm" ? 0 : 1;
    const sign = isDeltaRank && v > 0 ? "+" : "";
    return `${sign}${Number(v).toFixed(dec)}${rankUnit ? " " + rankUnit : ""}`;
  };

  document.getElementById("stName").textContent = displayName;
  const line1 = scope === "national"
    ? `${cities.length} tỉnh/thành · 8 vùng khí hậu · Cao TB ${avgElev} m`
    : `Gồm ${cities.length} tỉnh/thành · Cao TB ${avgElev} m`;
  const top1 = ranked[0];
  const line2 = top1
    ? `Nổi bật nhất: ${top1.province_name} (${fmtRankVal(top1[rankKey])})`
    : "Tổng hợp dữ liệu ERA5 (2010–2024)";
  document.getElementById("stCoords").innerHTML = `<span class="station-region-line">${escapeHtml(line1)}</span><span class="station-coord-line">${escapeHtml(line2)}</span>`;

  // Alert summary pill across scope (explicit meteorological phenomenon)
  const alPill = document.getElementById("stAlertPill");
  const alertedInfos = cities
    .map((c) => alertInfoById && alertInfoById[c.city_id])
    .filter(Boolean);
  if (alertedInfos.length > 0) {
    const clsPriority = alertedInfos.some((x) => x.pillCls === "pill-red")
      ? "pill-red"
      : alertedInfos.some((x) => x.pillCls === "pill-amber")
        ? "pill-amber"
        : "pill-sky";
    const nounCounts = {};
    for (const info of alertedInfos) {
      const k = info.nounLabel || "cảnh báo";
      nounCounts[k] = (nounCounts[k] || 0) + 1;
    }
    const topNoun = Object.entries(nounCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || "cảnh báo";
    alPill.className = `pill ${clsPriority}`;
    alPill.textContent = `${alertedInfos.length}/${cities.length} tỉnh ${topNoun}`;
  } else {
    alPill.className = "pill pill-green";
    alPill.textContent = "Ổn định";
  }

  // Dominant cluster badge
  const clusterPill = document.getElementById("stClusterPill");
  if (scope === "national") {
    clusterPill.textContent = "5 cụm khí hậu · 60 ô lưới ERA5";
  } else {
    const counts = {};
    for (const c of cities) counts[c.cluster_id] = (counts[c.cluster_id] || 0) + 1;
    const topClu = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    clusterPill.textContent = topClu
      ? `Chủ đạo: Cụm ${topClu[0]} (${topClu[1]}/${cities.length} tỉnh)`
      : `Phạm vi ${cities.length} tỉnh`;
  }
  const gridPill = document.getElementById("stGridPill");
  if (gridPill) gridPill.style.display = "none";

  // Top 3 clickable highlight provinces (quick drill-down to Level 3)
  const topWrap = document.getElementById("regionTopCities");
  if (topWrap) {
    const top3 = ranked.slice(0, 3);
    if (top3.length) {
      topWrap.style.display = "flex";
      topWrap.innerHTML =
        `<span class="region-top-lbl">Nổi bật:</span>` +
        top3
          .map(
            (r) =>
              `<button type="button" class="region-top-chip" data-cid="${r.city_id}" title="Bấm để phóng cận ${escapeHtml(r.province_name)}">${escapeHtml(r.province_name)} <span class="rtc-val">${fmtRankVal(r[rankKey])}</span></button>`
          )
          .join("");
      topWrap.querySelectorAll(".region-top-chip").forEach((btn) => {
        btn.addEventListener("click", () => selectCity(btn.dataset.cid, true));
      });
    } else {
      topWrap.style.display = "none";
    }
  }

  // 4 Aggregated KPI Mini Tiles
  const lblT = document.getElementById("stTempLbl");
  const lblP = document.getElementById("stPrecipLbl");
  const lblH = document.getElementById("stHumLbl");
  if (lblT) lblT.textContent = "Nhiệt độ TB";
  if (lblH) lblH.textContent = "Độ ẩm TB";

  if (STATE.mode === "event") {
    if (lblP) lblP.textContent = "Mưa TB";
    animateKpiValue("stTemp", avgValid(rows.map((r) => r.temperature_mean)), 1, " °C");
    animateKpiValue("stPrecip", avgValid(rows.map((r) => r.precipitation_sum)), 1, " mm");
    animateKpiValue("stHum", avgValid(rows.map((r) => r.relative_humidity_mean)), 1, " %");
    document.getElementById("stFourthLbl").textContent = "Gió mạnh nhất";
    animateKpiValue("stFourth", maxValid(rows.map((r) => r.wind_speed_max)), 1, " km/h");
  } else if (STATE.mode === "monthly") {
    if (lblP) lblP.textContent = "Lượng mưa TB";
    animateKpiValue("stTemp", avgValid(rows.map((r) => r.temp_mean)), 1, " °C");
    animateKpiValue("stPrecip", avgValid(rows.map((r) => r.precip_mm)), 0, " mm");
    animateKpiValue("stHum", avgValid(rows.map((r) => r.humidity_mean)), 1, " %");
    document.getElementById("stFourthLbl").textContent = "Áp suất TB";
    animateKpiValue("stFourth", avgValid(rows.map((r) => r.pressure_msl_mean)), 1, " hPa");
  } else {
    const isDeltaMode = STATE.mode === "period" && STATE.period === "delta";
    if (lblP) lblP.textContent = "Mưa năm TB";
    animateKpiValue("stTemp", avgValid(rows.map((r) => r.temp_mean_annual)), isDeltaMode ? 2 : 1, " °C", isDeltaMode);
    animateKpiValue("stPrecip", avgValid(rows.map((r) => r.precip_annual_mean_mm)), 0, " mm", isDeltaMode);
    animateKpiValue("stHum", avgValid(rows.map((r) => r.humidity_mean_annual)), 1, " %", isDeltaMode);
    document.getElementById("stFourthLbl").textContent = "Ngày mưa lớn";
    animateKpiValue("stFourth", avgValid(rows.map((r) => r.heavy_rain_days_per_year)), 1, " ngày", isDeltaMode);
  }

  applyInspectorSubtabVisibility(true);
  renderGroupMeteogram(cities, scopeShort);
  renderGroupWindRose(cities);
  renderGroupPeriodChart(cities);
  renderGroupTopRanking(cities);
}

function renderGroupTopRanking(cities) {
  const chart = getOrCreateChart("chartTopRanking");
  if (!chart) return;
  const th = getChartTheme();
  const rows = cities.map((c) => LAST_SLICE_BY_ID[c.city_id] || c);
  const spec = getCurrentLayerSpec();
  const isClusterLayer = spec.scale === "cluster";
  const rankKey = isClusterLayer ? "precip_annual_mean_mm" : spec.key;
  const rankUnit = isClusterLayer ? "mm" : spec.unit;
  const isColdFocus = STATE.mode === "event" && STATE.eventId === "cold_2016" && (rankKey === "temperature_mean" || rankKey === "temperature_max");
  const isDeltaRank = STATE.mode === "period" && STATE.period === "delta";

  const top5 = rows
    .filter((r) => typeof r[rankKey] === "number" && isFinite(r[rankKey]))
    .sort((a, b) => {
      if (isColdFocus) return a[rankKey] - b[rankKey];
      if (isDeltaRank) return Math.abs(b[rankKey]) - Math.abs(a[rankKey]);
      return b[rankKey] - a[rankKey];
    })
    .slice(0, 5)
    .reverse();

  const dec = rankUnit === "mm" || rankUnit === "mm/năm" ? 0 : 1;
  const barColors = isColdFocus
    ? ["#0ea5e9", "#38bdf8", "#60a5fa", "#818cf8", "#6366f1"]
    : ["#38bdf8", "#0ea5e9", "#0284c7", "#f59e0b", "#ef4444"];

  chart.setOption({
    animationDuration: 300,
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      backgroundColor: th.tooltipBg,
      borderColor: th.tooltipBorder,
      textStyle: { color: th.strong, fontSize: 11 },
      formatter: (arr) => {
        const p = arr[0];
        if (!p) return "";
        return `<strong>${p.name}</strong><br/>${isClusterLayer ? "Mưa năm TB" : spec.label}: <strong>${Number(p.value).toFixed(dec)} ${rankUnit}</strong><br/><span style="font-size:10px;opacity:0.8">Bấm thanh để phóng cận tỉnh</span>`;
      },
    },
    grid: { left: 96, right: 48, top: 8, bottom: 18 },
    xAxis: { type: "value", show: false },
    yAxis: {
      type: "category",
      data: top5.map((r) => r.province_name),
      axisLabel: { fontSize: 10.5, fontWeight: 600, color: th.text },
      axisLine: { show: false },
      axisTick: { show: false },
    },
    series: [
      {
        type: "bar",
        barWidth: 16,
        data: top5.map((r, i) => ({
          value: Number(r[rankKey].toFixed(dec)),
          cid: r.city_id,
          itemStyle: {
            borderRadius: [0, 6, 6, 0],
            color: barColors[Math.min(i, barColors.length - 1)],
          },
        })),
        label: {
          show: true,
          position: "right",
          formatter: (p) => `${p.value}${rankUnit ? " " + rankUnit : ""}`,
          fontSize: 10,
          fontWeight: 700,
          color: th.strong,
        },
      },
    ],
  }, true);

  chart.off("click");
  chart.on("click", (params) => {
    if (params && params.data && params.data.cid) {
      selectCity(params.data.cid, true);
    }
  });
}

function renderGroupMeteogram(cities, scopeShort) {
  const chart = getOrCreateChart("chartMeteogram");
  if (!chart) return;
  let xLabels = [], precip = [], temp = [], hum = [], markIdx = -1;

  if (STATE.mode === "event") {
    const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
    const validWins = cities.map((c) => ev.windows && ev.windows[c.city_id]).filter(Boolean);
    if (validWins.length) {
      xLabels = validWins[0].dates;
      const len = xLabels.length;
      for (let i = 0; i < len; i++) {
        precip.push(Number((avgValid(validWins.map((w) => w.precip[i])) || 0).toFixed(1)));
        temp.push(Number((avgValid(validWins.map((w) => w.temp[i])) || 0).toFixed(1)));
        hum.push(Number((avgValid(validWins.map((w) => w.hum[i])) || 0).toFixed(1)));
      }
      markIdx = STATE.eventDayIdx;
      document.getElementById("meteogramTitle").textContent = `Diễn biến ${len} ngày TB ${scopeShort} quanh ${ev.date}`;
    }
  } else {
    document.getElementById("meteogramTitle").textContent = `Khí hậu 12 tháng TB ${scopeShort} (2010–2024)`;
    for (let m = 1; m <= 12; m++) {
      const mRows = cities.map((c) => MONTHLY_BY_KEY[`${c.city_id}_${m}`]).filter(Boolean);
      xLabels.push(`T${m}`);
      precip.push(Number((avgValid(mRows.map((r) => r.precip_mm)) || 0).toFixed(1)));
      temp.push(Number((avgValid(mRows.map((r) => r.temp_mean)) || 0).toFixed(1)));
      hum.push(Number((avgValid(mRows.map((r) => r.humidity_mean)) || 0).toFixed(1)));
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

function renderGroupWindRose(cities) {
  const chart = getOrCreateChart("chartWindRose");
  if (!chart) return;
  const th = getChartTheme();
  const roses = cities.map((c) => DATA.wind_roses[c.city_id]).filter(Boolean);
  const avgBin = (field) =>
    Array.from({ length: 8 }, (_, i) => Number((avgValid(roses.map((r) => r[field][i])) || 0).toFixed(1)));
  chart.setOption({
    animationDuration: 300,
    tooltip: { trigger: "item", formatter: "{b} · {a}: {c}%", backgroundColor: th.tooltipBg, borderColor: th.tooltipBorder, textStyle: { color: th.strong, fontSize: 11 } },
    legend: { bottom: 0, itemWidth: 10, itemHeight: 8, textStyle: { fontSize: 10, color: th.text } },
    polar: { center: ["50%", "45%"], radius: "68%" },
    angleAxis: { type: "category", data: ["B", "ĐB", "Đ", "ĐN", "N", "TN", "T", "TB"], startAngle: 90, clockwise: true, axisLabel: { fontSize: 10, color: th.text, fontWeight: 600 }, axisLine: { lineStyle: { color: th.polarLine } } },
    radiusAxis: { axisLabel: { fontSize: 8.5, color: th.muted, formatter: "{value}%" }, splitLine: { lineStyle: { color: th.polarLine } } },
    series: [
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "<15 km/h", data: avgBin("lt15"), itemStyle: { color: "#7dd3fc" } },
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "15–25", data: avgBin("b15_25"), itemStyle: { color: "#0ea5e9" } },
      { type: "bar", coordinateSystem: "polar", stack: "w", name: "≥25 km/h", data: avgBin("ge25"), itemStyle: { color: th.amberAccent } },
    ],
  }, true);
}

function renderGroupPeriodChart(cities) {
  const chart = getOrCreateChart("chartPeriodShift");
  if (!chart) return;
  const th = getChartTheme();
  const periods = ["2010-2014", "2015-2019", "2020-2024"];
  const temps = periods.map((p) =>
    Number((avgValid(cities.map((c) => (PERIOD_BY_KEY[`${c.city_id}_${p}`] || {}).temp_mean_annual)) || 0).toFixed(2))
  );
  const rains = periods.map((p) =>
    Math.round(avgValid(cities.map((c) => (PERIOD_BY_KEY[`${c.city_id}_${p}`] || {}).precip_annual_mean_mm)) || 0)
  );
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

function renderStationMeteogram(cid) {
  const chart = getOrCreateChart("chartMeteogram");
  if (!chart) return;
  let xLabels = [], precip = [], temp = [], hum = [], markIdx = -1;

  if (STATE.mode === "event") {
    const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
    const w = ev.windows[cid];
    if (w) {
      xLabels = w.dates; precip = w.precip; temp = w.temp; hum = w.hum;
      markIdx = STATE.eventDayIdx;
      document.getElementById("meteogramTitle").textContent = `Diễn biến ${xLabels.length} ngày quanh ${ev.date}`;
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

const SCALES_3D_LIGHT = {
  humidity: ["#93c5fd", "#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8", "#1e3a8a"],
  wind: ["#fcd34d", "#f59e0b", "#ea580c", "#dc2626", "#b91c1c", "#7f1d1d"],
  precip: ["#7dd3fc", "#38bdf8", "#0ea5e9", "#0284c7", "#1d4ed8", "#6d28d9"],
  temp: ["#1d4ed8", "#3b82f6", "#f59e0b", "#f97316", "#ea580c", "#b91c1c"],
};

function renderTabEda3D() {
  if (STATE.subTab2 === "compare") {
    renderCityCompareChart();
    renderYearlyTrendChart();
    return;
  }
  const pair = document.getElementById("eda3dPairSelect").value;
  const th = getChartTheme();
  const pal = th.dark ? SCALES : SCALES_3D_LIGHT;
  const specs = pair === "hum_wind"
    ? [
        { id: "chart3dLeft", titleEl: "title3dLeft", title: "(a) Độ ẩm tương đối TB theo 8 Vùng × 4 Mùa (%)", field: "humidity", unit: "%", colors: pal.humidity, zmin: 70, zmax: 89 },
        { id: "chart3dRight", titleEl: "title3dRight", title: "(b) Tốc độ gió cực đại TB theo 8 Vùng × 4 Mùa (km/h)", field: "wind_max", unit: "km/h", colors: pal.wind, zmin: 5, zmax: 21 },
      ]
    : [
        { id: "chart3dLeft", titleEl: "title3dLeft", title: "(a) Lượng mưa ngày TB theo 8 Vùng × 4 Mùa (mm/ngày)", field: "precip_day", unit: "mm", colors: pal.precip, zmin: 0, zmax: 14 },
        { id: "chart3dRight", titleEl: "title3dRight", title: "(b) Nhiệt độ TB theo 8 Vùng × 4 Mùa (°C)", field: "temp_mean", unit: "°C", colors: pal.temp, zmin: 14, zmax: 31 },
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
      zAxis3D: { type: "value", min: s.zmin, name: s.unit, nameTextStyle: { color: th.text, fontSize: 11 }, axisLabel: { color: th.dark ? th.muted : th.text, fontSize: 10 } },
      grid3D: {
        boxWidth: 85,
        boxDepth: 145,
        boxHeight: 82,
        axisLine: { lineStyle: { color: th.dark ? th.axisLine : "rgba(11, 34, 61, 0.50)", width: th.dark ? 1 : 1.3 } },
        splitLine: { lineStyle: { color: th.dark ? th.gridLine : "rgba(11, 34, 61, 0.20)" } },
        splitArea: th.dark
          ? { show: false }
          : { show: true, areaStyle: { color: ["rgba(255, 255, 255, 0.22)", "rgba(11, 34, 61, 0.06)"] } },
        light: {
          main: { intensity: 0.90, shadow: true, alpha: 42, beta: 35 },
          ambient: { intensity: 0.36 },
        },
        viewControl: {
          alpha: 24,
          beta: 38,
          distance: 230,
          autoRotate: true,
          autoRotateSpeed: 5,
          autoRotateAfterStill: 3,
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

  // Bidirectional Tab 3 -> Tab 1 Map Cluster Spotlight (Radar click + quick jump pills)
  radar.off("click");
  radar.on("click", (params) => {
    const m = /^Cụm\s+(\d+)/.exec(params.name || "");
    if (m) focusClusterOnMap(Number(m[1]));
  });
  const jumpWrap = document.getElementById("clusterMapJumps");
  if (jumpWrap) {
    jumpWrap.innerHTML = profs
      .map(
        (p) =>
          `<button type="button" class="cluster-jump-chip" data-jump-cluster="${p.cluster_id}" title="Khoanh sáng Cụm ${p.cluster_id} (${p.city_count} tỉnh) trên Bản đồ Tab 1"><span class="cjc-dot" style="background:${CLUSTER_COLORS[p.cluster_id]};"></span>Cụm ${p.cluster_id} ↗</button>`
      )
      .join("");
    jumpWrap.querySelectorAll("[data-jump-cluster]").forEach((btn) => {
      btn.addEventListener("click", () => focusClusterOnMap(Number(btn.dataset.jumpCluster)));
    });
  }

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
  const viewClusterBtn = document.getElementById("btnViewClusterOnMap");
  if (viewClusterBtn) {
    viewClusterBtn.style.display = filt !== "ALL" ? "inline-flex" : "none";
    viewClusterBtn.onclick = filt !== "ALL" ? () => focusClusterOnMap(Number(filt)) : null;
  }
  let rows = filt === "ALL" ? DATA.cities : DATA.cities.filter((c) => String(c.cluster_id) === filt);
  const qNorm = normalizeViText(STATE.clusterQuery || "");
  if (qNorm) {
    rows = rows.filter((c) => matchesCityQuery(c, qNorm));
  }
  const htmlRows = rows.length
    ? rows
        .map(
          (c) =>
            `<tr class="clickable-row" data-cid="${c.city_id}">
          <td><strong>${c.province_name}</strong></td>
          <td>${c.region}</td>
          <td><span class="pill cluster-pill-jump" data-jump-cluster="${c.cluster_id}" title="Bấm để khoanh sáng Cụm ${c.cluster_id} trên Bản đồ" style="background:${CLUSTER_COLORS[c.cluster_id]}18;color:${CLUSTER_COLORS[c.cluster_id]};border-color:${CLUSTER_COLORS[c.cluster_id]}44;">Cụm ${c.cluster_id}: ${c.cluster_label}</span></td>
          <td class="td-num">${c.temp_mean_annual?.toFixed(1) ?? "—"} °C</td>
          <td class="td-num">${Math.round(c.precip_annual_mean_mm || 0).toLocaleString()} mm</td>
          <td class="td-num">${c.humidity_mean_annual?.toFixed(1) ?? "—"} %</td>
          <td class="td-num">${Math.round(c.rainy_days_per_year || 0)} ngày</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="7" style="text-align:center;color:var(--ink-muted);padding:18px;">Không tìm thấy tỉnh thành khớp "${escapeHtml(STATE.clusterQuery)}"</td></tr>`;
  const wrap = document.getElementById("clusterTableWrap");
  wrap.innerHTML = `<table class="data-table"><thead><tr>
    <th>Tỉnh thành</th><th>Vùng khí hậu</th><th>Cụm phân loại</th>
    <th class="td-num">Nhiệt TB</th><th class="td-num">Mưa năm</th><th class="td-num">Độ ẩm</th><th class="td-num">Ngày mưa</th>
  </tr></thead><tbody>${htmlRows}</tbody></table>`;
  wrap.querySelectorAll("tr.clickable-row").forEach((tr) => {
    tr.addEventListener("click", (ev) => {
      const cluPill = ev.target.closest("[data-jump-cluster]");
      if (cluPill) {
        ev.stopPropagation();
        focusClusterOnMap(Number(cluPill.dataset.jumpCluster));
        return;
      }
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

  if (STATE.subTab4 === "model") {
    const cmChart = getOrCreateChart("chartConfusion");
    cmChart.setOption({
      tooltip: { show: false },
      grid: { left: 126, right: 20, top: 20, bottom: 44 },
      xAxis: {
        type: "category",
        data: ["Dự báo: Khô", "Dự báo: Mưa"],
        axisLabel: { color: th.text, fontWeight: 700, fontSize: 12, fontFamily: CHART_FONT_SANS },
      },
      yAxis: {
        type: "category",
        data: ["Thực tế: Mưa", "Thực tế: Khô"],
        axisLabel: { color: th.text, fontWeight: 700, fontSize: 12, fontFamily: CHART_FONT_SANS },
      },
      visualMap: { min: 1000, max: 11500, show: false, inRange: { color: ["#e0f2fe", "#38bdf8", "#0284c7"] } },
      series: [
        {
          type: "heatmap",
          data: [
            { value: [0, 1, cm.tn], title: "Đúng ngày khô", num: `${cm.tn.toLocaleString()} (${(cm.tn / tot * 100).toFixed(1)}%)`, lightText: true },
            { value: [1, 1, cm.fp], title: "Báo mưa giả", num: `${cm.fp.toLocaleString()} (${(cm.fp / tot * 100).toFixed(1)}%)`, lightText: false },
            { value: [0, 0, cm.fn], title: "Bỏ sót mưa", num: `${cm.fn.toLocaleString()} (${(cm.fn / tot * 100).toFixed(1)}%)`, lightText: false },
            { value: [1, 0, cm.tp], title: "Đúng ngày mưa", num: `${cm.tp.toLocaleString()} (${(cm.tp / tot * 100).toFixed(1)}%)`, lightText: true },
          ],
          label: {
            show: true,
            formatter: (p) => {
              const tone = p.data.lightText ? "L" : "D";
              return `{t${tone}|${p.data.title}}\n{n${tone}|${p.data.num}}`;
            },
            rich: {
              tL: { fontFamily: CHART_FONT_SANS, fontSize: 13, fontWeight: 700, lineHeight: 22, color: "#ffffff" },
              nL: { fontFamily: CHART_FONT_MONO, fontSize: 13.5, fontWeight: 700, lineHeight: 22, color: "#f0f9ff" },
              tD: { fontFamily: CHART_FONT_SANS, fontSize: 13, fontWeight: 700, lineHeight: 22, color: "#0f172a" },
              nD: { fontFamily: CHART_FONT_MONO, fontSize: 13.5, fontWeight: 700, lineHeight: 22, color: "#1e293b" },
            },
          },
          itemStyle: { borderColor: th.cmBorder, borderWidth: 3, borderRadius: 10 },
        },
      ],
    }, true);

    renderBaselineChart();
    return;
  }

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

// ---------------------------------------------------------------------------
// Liquid Glass Motion Helpers: Gliding Pills, KPI Interpolation & Specular Sheen
// ---------------------------------------------------------------------------

const KPI_ANIM_STATE = {};
const REDUCED_MOTION = () =>
  typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function animateKpiValue(elId, targetNum, decimals = 1, suffix = "", forcePlus = false) {
  const el = document.getElementById(elId);
  if (!el) return;
  if (KPI_ANIM_STATE[elId] && KPI_ANIM_STATE[elId].raf) {
    cancelAnimationFrame(KPI_ANIM_STATE[elId].raf);
  }
  if (typeof targetNum !== "number" || !isFinite(targetNum)) {
    el.textContent = "—";
    KPI_ANIM_STATE[elId] = { val: null, raf: null };
    return;
  }
  const format = (v) => {
    const fixed = decimals === 0 ? String(Math.round(v)) : v.toFixed(decimals);
    const prefix = forcePlus && v > 0 ? "+" : "";
    return `${prefix}${fixed}${suffix}`;
  };

  const prev = KPI_ANIM_STATE[elId] && typeof KPI_ANIM_STATE[elId].val === "number" ? KPI_ANIM_STATE[elId].val : null;
  const tile = el.closest(".kpi-mini");
  if (tile && prev !== null && Math.abs(prev - targetNum) > 1e-4) {
    tile.classList.remove("kpi-flash");
    void tile.offsetWidth;
    tile.classList.add("kpi-flash");
  }

  if (prev === null || REDUCED_MOTION() || Math.abs(prev - targetNum) < 1e-4) {
    el.textContent = format(targetNum);
    KPI_ANIM_STATE[elId] = { val: targetNum, raf: null };
    return;
  }

  const startTime = performance.now();
  const duration = 260;
  const step = (now) => {
    const t = Math.min(1, (now - startTime) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const cur = prev + (targetNum - prev) * eased;
    el.textContent = format(cur);
    if (t < 1) {
      KPI_ANIM_STATE[elId] = { val: cur, raf: requestAnimationFrame(step) };
    } else {
      el.textContent = format(targetNum);
      KPI_ANIM_STATE[elId] = { val: targetNum, raf: null };
    }
  };
  KPI_ANIM_STATE[elId] = { val: prev, raf: requestAnimationFrame(step) };
}

function positionGlider(containerId, gliderId, activeSelector) {
  const wrap = document.getElementById(containerId);
  const glider = document.getElementById(gliderId);
  if (!wrap || !glider) return;
  const active = wrap.querySelector(activeSelector);
  if (!active || active.offsetWidth === 0) return;
  glider.style.setProperty("--gx", `${active.offsetLeft}px`);
  glider.style.setProperty("--gw", `${active.offsetWidth}px`);
  wrap.classList.add("has-glider");
}

function syncAllGliders() {
  requestAnimationFrame(() => {
    positionGlider("mainNav", "navGlider", ".nav-btn.active");
    positionGlider("zoomSegBar", "zoomGlider", ".zoom-seg-btn.active");
    positionGlider("monthBtnBar", "monthGlider", ".month-btn.active");
    positionGlider("subtabBar", "subtabGlider", ".subtab-btn.active");
    positionGlider("subNavEda3d", "subGliderEda3d", ".view-switch-btn.active");
    positionGlider("subNavCluster", "subGliderCluster", ".view-switch-btn.active");
    positionGlider("subNavEval", "subGliderEval", ".view-switch-btn.active");
  });
}

function switchSubView(tabKey, viewKey) {
  if (tabKey === "eda3d") STATE.subTab2 = viewKey;
  if (tabKey === "cluster") STATE.subTab3 = viewKey;
  if (tabKey === "eval") STATE.subTab4 = viewKey;

  const nav = document.querySelector(`[data-subnav="${tabKey}"]`);
  if (nav) {
    nav.querySelectorAll(".view-switch-btn").forEach((b) => b.classList.toggle("active", b.dataset.subview === viewKey));
  }
  document.querySelectorAll(`[data-subpane^="${tabKey}:"]`).forEach((p) => {
    p.classList.toggle("active", p.dataset.subpane === `${tabKey}:${viewKey}`);
  });
  if (tabKey === "eda3d") {
    const ctrl = document.getElementById("eda3dControls");
    if (ctrl) ctrl.style.display = viewKey === "3d" ? "flex" : "none";
  }

  syncAllGliders();
  setTimeout(() => {
    if (tabKey === "eda3d") renderTabEda3D();
    if (tabKey === "cluster") renderTabCluster();
    if (tabKey === "eval") renderTabEval();
    Object.values(CHARTS).forEach((c) => c && c.resize());
    syncAllGliders();
  }, 35);
}

function initGlassSheen() {
  if (REDUCED_MOTION()) return;
  const selector = ".panel, .kpi-card, .section-banner, .timeline-card, .alert-strip";
  let activeEl = null;
  let rafId = null;
  let lastX = 0;
  let lastY = 0;

  document.addEventListener(
    "pointermove",
    (e) => {
      if (e.pointerType !== "mouse") return;
      const target = e.target && e.target.closest ? e.target.closest(selector) : null;
      if (activeEl && activeEl !== target) {
        activeEl.classList.remove("glass-hovered");
      }
      activeEl = target;
      if (!activeEl) return;
      lastX = e.clientX;
      lastY = e.clientY;
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = null;
        if (!activeEl) return;
        const rect = activeEl.getBoundingClientRect();
        const xPct = Math.max(0, Math.min(100, ((lastX - rect.left) / Math.max(1, rect.width)) * 100));
        const yPct = Math.max(0, Math.min(100, ((lastY - rect.top) / Math.max(1, rect.height)) * 100));
        activeEl.style.setProperty("--mx", `${xPct.toFixed(1)}%`);
        activeEl.style.setProperty("--my", `${yPct.toFixed(1)}%`);
        activeEl.classList.add("glass-hovered");
      });
    },
    { passive: true }
  );

  document.addEventListener("pointerleave", () => {
    if (activeEl) {
      activeEl.classList.remove("glass-hovered");
      activeEl = null;
    }
  });

  document.addEventListener("visibilitychange", () => {
    document.body.classList.toggle("page-hidden", document.hidden);
  });
}

function switchTab(tabId) {
  STATE.tab = tabId;
  document.body.classList.toggle("tab-map-active", tabId === "map");
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  syncAllGliders();
  if (tabId !== "map") window.scrollTo({ top: 0 });
  setTimeout(() => {
    if (tabId === "map" && map) { map.resize(); resizeWindCanvas(); }
    if (tabId === "eda3d") renderTabEda3D();
    if (tabId === "cluster") renderTabCluster();
    if (tabId === "eval") renderTabEval();
    Object.values(CHARTS).forEach((c) => c && c.resize());
    syncAllGliders();
  }, 40);
}

// ---------------------------------------------------------------------------
// Expandable Liquid Glass Province Search (Vietnamese accent-insensitive)
// ---------------------------------------------------------------------------

const CITY_SEARCH_ALIASES = {
  tp_hcm: "sai gon|hcm|tphcm|sg|ho chi minh",
  ha_noi: "hn|thu do",
  da_nang: "dn",
  thua_thien_hue: "hue|tth",
  ba_ria_vung_tau: "brvt|vung tau",
  hai_phong: "hp",
  can_tho: "ct",
  lam_dong: "da lat",
  khanh_hoa: "nha trang",
  binh_dinh: "quy nhon",
  nghe_an: "vinh",
  quang_ninh: "ha long",
  lao_cai: "sa pa|sapa",
  dak_lak: "buon ma thuot|bmt",
  dong_bang_song_cuu_long: "dbscl",
};

function escapeHtml(str) {
  return String(str || "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function normalizeViText(str) {
  return String(str || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[đĐ]/g, "d")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function matchPhraseAtWordStart(haystackNorm, qNorm) {
  if (!haystackNorm || !qNorm) return -1;
  if (haystackNorm === qNorm) return 0;
  if (haystackNorm.startsWith(qNorm)) return 1;
  if (haystackNorm.includes(` ${qNorm}`)) return 2;
  return -1;
}

function getCitySearchFields(city) {
  if (!city._searchFields) {
    const rawAliases = (CITY_SEARCH_ALIASES[city.city_id] || "").split("|").map(normalizeViText).filter(Boolean);
    if (city.region === "Đồng bằng sông Cửu Long") rawAliases.push("dbscl");
    if (city.region === "Đồng bằng sông Hồng") rawAliases.push("dbsh");
    city._searchFields = {
      prov: normalizeViText(city.province_name),
      disp: normalizeViText(city.display_name || ""),
      aliases: rawAliases,
      cluster: normalizeViText(`cum ${city.cluster_id} ${city.cluster_label || ""}`),
      region: normalizeViText(city.region || ""),
    };
  }
  return city._searchFields;
}

function scoreCityMatch(city, qNorm) {
  if (!qNorm) return 0;
  const f = getCitySearchFields(city);
  let best = Infinity;

  const rProv = matchPhraseAtWordStart(f.prov, qNorm);
  if (rProv !== -1) best = Math.min(best, rProv === 0 ? 0 : rProv === 1 ? 10 : 20);

  const rDisp = matchPhraseAtWordStart(f.disp, qNorm);
  if (rDisp !== -1) best = Math.min(best, 30 + rDisp);

  for (const al of f.aliases) {
    const rAl = matchPhraseAtWordStart(al, qNorm);
    if (rAl !== -1) best = Math.min(best, 35 + rAl);
  }

  const rClu = matchPhraseAtWordStart(f.cluster, qNorm);
  if (rClu !== -1) best = Math.min(best, 40 + rClu);

  const rReg = matchPhraseAtWordStart(f.region, qNorm);
  if (rReg !== -1) best = Math.min(best, 50 + rReg);

  return best;
}

function matchesCityQuery(city, qNorm) {
  return scoreCityMatch(city, qNorm) < Infinity;
}

function highlightPhraseMatch(originalText, qNorm) {
  const text = String(originalText || "");
  if (!qNorm) return escapeHtml(text);

  // Build normalized string with character-index mapping back to originalText
  let normChars = "";
  const idxMap = [];
  let prevSpace = true;
  for (let i = 0; i < text.length; i++) {
    const rawCh = text[i];
    const clean = rawCh
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[đĐ]/g, "d")
      .toLowerCase();
    if (/^[a-z0-9]$/.test(clean)) {
      normChars += clean;
      idxMap.push(i);
      prevSpace = false;
    } else if (!prevSpace) {
      normChars += " ";
      idxMap.push(i);
      prevSpace = true;
    }
  }
  if (normChars.endsWith(" ")) {
    normChars = normChars.slice(0, -1);
    idxMap.pop();
  }

  let pos = -1;
  if (normChars.startsWith(qNorm)) {
    pos = 0;
  } else {
    const inside = normChars.indexOf(` ${qNorm}`);
    if (inside !== -1) pos = inside + 1;
  }
  if (pos === -1) return escapeHtml(text);

  const startOrig = idxMap[pos];
  const endOrig = idxMap[Math.min(idxMap.length - 1, pos + qNorm.length - 1)] + 1;
  return (
    escapeHtml(text.slice(0, startOrig)) +
    `<mark class="gsm-hl">${escapeHtml(text.slice(startOrig, endOrig))}</mark>` +
    escapeHtml(text.slice(endOrig))
  );
}

const DEFAULT_PINNED_CMP_CITIES = ["ha_noi", "da_nang", "tp_hcm", "lam_dong"];
const PINNED_CMP_STORAGE_KEY = "weather_dashboard_pinned_cmp_v1";

function loadPinnedCmpCities() {
  try {
    const raw = localStorage.getItem(PINNED_CMP_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        const valid = parsed.filter((id, idx) => CITY_BY_ID[id] && parsed.indexOf(id) === idx);
        if (valid.length) return valid;
      }
    }
  } catch (_) {}
  return DEFAULT_PINNED_CMP_CITIES.filter((id) => CITY_BY_ID[id]);
}

function savePinnedCmpCities(list) {
  try {
    localStorage.setItem(PINNED_CMP_STORAGE_KEY, JSON.stringify(list));
  } catch (_) {}
}

function setupExpandableCitySearch({
  shellId,
  sortedCities,
  onSelect,
  onQueryChange = null,
  isSelected = () => false,
  getBadge = null,
  isPinned = null,
  onPinToggle = null,
  sortMatches = null,
  closeOnSelect = true,
  keepQueryOnClose = false,
}) {
  const shell = document.getElementById(shellId);
  if (!shell) return;
  const trigger = shell.querySelector(".glass-search-trigger");
  const input = shell.querySelector(".glass-search-input");
  const clearBtn = shell.querySelector(".glass-search-clear");
  const menu = shell.querySelector(".glass-search-menu");

  let activeIdx = 0;
  let currentMatches = [];

  const updateClearState = () => {
    const hasVal = input.value.trim().length > 0;
    shell.classList.toggle("has-query", hasVal);
    if (keepQueryOnClose) {
      shell.classList.toggle("has-active-filter", hasVal);
    }
  };

  const renderMenu = () => {
    const raw = input.value.trim();
    const qNorm = normalizeViText(raw);
    currentMatches = qNorm
      ? sortedCities
          .map((c) => ({ city: c, score: scoreCityMatch(c, qNorm) }))
          .filter((x) => x.score < Infinity)
          .sort((a, b) => a.score - b.score || a.city.province_name.localeCompare(b.city.province_name, "vi"))
          .map((x) => x.city)
      : (sortMatches ? sortMatches([...sortedCities]) : sortedCities);
    if (activeIdx >= currentMatches.length) activeIdx = 0;

    if (!currentMatches.length) {
      menu.innerHTML = `<div class="glass-search-empty">Không tìm thấy cụm từ "${escapeHtml(raw)}"</div>`;
      return;
    }

    menu.innerHTML = currentMatches
      .map((c, idx) => {
        const selected = isSelected(c);
        const badgeHtml = getBadge
          ? getBadge(c, selected)
          : `<span class="gsm-badge" style="color:${CLUSTER_COLORS[c.cluster_id]};border-color:${CLUSTER_COLORS[c.cluster_id]}44;background:${CLUSTER_COLORS[c.cluster_id]}1a;">Cụm ${c.cluster_id}</span>`;
        const pinned = isPinned ? isPinned(c) : false;
        const pinHtml = onPinToggle
          ? `<span class="gsm-pin-btn ${pinned ? "is-pinned" : ""}" data-pin-cid="${c.city_id}" role="button" title="${pinned ? "Gỡ ghim khỏi thanh" : "Ghim lên thanh đối chiếu"}">${pinned ? "Đã ghim" : "Ghim"}</span>`
          : "";
        return `<button type="button" class="glass-search-item ${idx === activeIdx ? "is-active" : ""} ${selected ? "is-selected" : ""}" data-idx="${idx}" data-cid="${c.city_id}" role="option">
          <span class="gsm-main">
            <span class="gsm-name">${highlightPhraseMatch(c.province_name, qNorm)}</span>
            <span class="gsm-sub">${highlightPhraseMatch(c.region, qNorm)} · Cụm ${c.cluster_id}</span>
          </span>
          <span class="gsm-actions">${pinHtml}${badgeHtml}</span>
        </button>`;
      })
      .join("");

    menu.querySelectorAll(".glass-search-item").forEach((btn) => {
      btn.addEventListener("pointerdown", (ev) => {
        ev.preventDefault();
        const cid = btn.dataset.cid;
        const city = CITY_BY_ID[cid];
        if (!city) return;
        const pinHit = ev.target.closest("[data-pin-cid]");
        if (pinHit && onPinToggle) {
          ev.stopPropagation();
          onPinToggle(city);
          renderMenu();
          input.focus();
          return;
        }
        onSelect(city);
        if (closeOnSelect) {
          closeSearch();
        } else {
          renderMenu();
          input.focus();
        }
      });
    });
  };

  const openSearch = () => {
    shell.classList.add("is-open");
    activeIdx = 0;
    renderMenu();
    updateClearState();
    requestAnimationFrame(() => {
      input.focus();
      input.select();
    });
  };

  const closeSearch = () => {
    if (!shell.classList.contains("is-open")) return;
    shell.classList.remove("is-open");
    input.blur();
    if (!keepQueryOnClose) {
      input.value = "";
      if (onQueryChange) onQueryChange("");
    }
    updateClearState();
  };

  trigger.addEventListener("click", (e) => {
    e.stopPropagation();
    if (shell.classList.contains("is-open")) {
      input.focus();
    } else {
      openSearch();
    }
  });

  clearBtn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    e.stopPropagation();
    input.value = "";
    activeIdx = 0;
    if (onQueryChange) onQueryChange("");
    updateClearState();
    renderMenu();
    input.focus();
  });

  input.addEventListener("input", () => {
    activeIdx = 0;
    if (onQueryChange) onQueryChange(input.value);
    updateClearState();
    renderMenu();
  });

  input.addEventListener("keydown", (e) => {
    if (!shell.classList.contains("is-open")) return;
    if (e.key === "Escape") {
      e.preventDefault();
      closeSearch();
      return;
    }
    if (e.key === "ArrowDown" && currentMatches.length) {
      e.preventDefault();
      activeIdx = (activeIdx + 1) % currentMatches.length;
      renderMenu();
      const activeEl = menu.querySelector(".glass-search-item.is-active");
      if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
      return;
    }
    if (e.key === "ArrowUp" && currentMatches.length) {
      e.preventDefault();
      activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
      renderMenu();
      const activeEl = menu.querySelector(".glass-search-item.is-active");
      if (activeEl) activeEl.scrollIntoView({ block: "nearest" });
      return;
    }
    if (e.key === "Enter" && currentMatches.length) {
      e.preventDefault();
      const chosen = currentMatches[activeIdx] || currentMatches[0];
      if (chosen) {
        onSelect(chosen);
        if (closeOnSelect) {
          closeSearch();
        } else {
          renderMenu();
        }
      }
    }
  });

  document.addEventListener("pointerdown", (e) => {
    if (shell.classList.contains("is-open") && !shell.contains(e.target)) {
      closeSearch();
    }
  });
}

function wireControls() {
  document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  document.querySelectorAll(".view-switch-bar").forEach((bar) => {
    const tabKey = bar.dataset.subnav;
    bar.querySelectorAll(".view-switch-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchSubView(tabKey, btn.dataset.subview));
    });
  });

  // Theme Toggle: Instant <2ms DOM flip + 60 FPS Circular Ripple Reveal from #btnThemeToggle
  const themeBtn = document.getElementById("btnThemeToggle");
  let themeTransitionBusy = false;

  const applyThemeFast = () => {
    document.documentElement.dataset.theme = STATE.theme;
    if (themeBtn) {
      themeBtn.textContent = STATE.theme === "weather" ? "☀️ Nền sáng" : "⛅ Nền khí tượng";
    }
    applyMapTheme();
  };

  const refreshActiveChartsTheme = () => {
    if (STATE.tab === "map") {
      renderActiveInspectorCharts();
    } else if (STATE.tab === "eda3d") {
      renderTabEda3D();
    } else if (STATE.tab === "cluster") {
      renderTabCluster();
    } else if (STATE.tab === "eval") {
      renderTabEval();
    }
    syncAllGliders();
  };

  const toggleThemeWithRipple = () => {
    if (themeTransitionBusy) return;
    const nextTheme = STATE.theme === "weather" ? "light" : "weather";
    const rect = themeBtn ? themeBtn.getBoundingClientRect() : null;
    const x = rect ? rect.left + rect.width / 2 : window.innerWidth - 120;
    const y = rect ? rect.top + rect.height / 2 : 28;
    const endRadius = Math.hypot(
      Math.max(x, window.innerWidth - x),
      Math.max(y, window.innerHeight - y)
    );

    if (REDUCED_MOTION()) {
      STATE.theme = nextTheme;
      applyThemeFast();
      refreshActiveChartsTheme();
      return;
    }

    // Native View Transitions API: synchronous <2ms callback -> instant 60 FPS circular wipe
    if (typeof document.startViewTransition === "function") {
      themeTransitionBusy = true;
      document.documentElement.classList.add("theme-transitioning");
      const transition = document.startViewTransition(() => {
        STATE.theme = nextTheme;
        applyThemeFast();
      });

      transition.ready
        .then(() => {
          document.documentElement.animate(
            {
              clipPath: [
                `circle(0px at ${x}px ${y}px)`,
                `circle(${endRadius}px at ${x}px ${y}px)`,
              ],
            },
            {
              duration: 680,
              easing: "cubic-bezier(0.22, 1, 0.36, 1)",
              pseudoElement: "::view-transition-new(root)",
            }
          );
        })
        .catch(() => {});

      transition.finished.finally(() => {
        document.documentElement.classList.remove("theme-transitioning");
        refreshActiveChartsTheme();
        themeTransitionBusy = false;
      });
      return;
    }

    // Graceful Fallback for browsers without View Transitions API
    themeTransitionBusy = true;
    const wave = document.createElement("div");
    wave.className = `theme-ripple-fallback ${nextTheme === "weather" ? "to-weather" : "to-light"}`;
    const size = endRadius * 2;
    wave.style.width = `${size}px`;
    wave.style.height = `${size}px`;
    wave.style.left = `${x - endRadius}px`;
    wave.style.top = `${y - endRadius}px`;
    document.body.appendChild(wave);
    requestAnimationFrame(() => wave.classList.add("expanding"));

    setTimeout(() => {
      STATE.theme = nextTheme;
      applyThemeFast();
      refreshActiveChartsTheme();
      wave.classList.add("fading");
      setTimeout(() => {
        wave.remove();
        themeTransitionBusy = false;
      }, 280);
    }, 300);
  };

  if (themeBtn) {
    themeBtn.addEventListener("click", toggleThemeWithRipple);
  }

  // Populate city search, region zoom, events, cluster filter, compare city chips
  const citySel = document.getElementById("citySearchSelect");
  const sortedCities = [...DATA.cities].sort((a, b) => a.province_name.localeCompare(b.province_name, "vi"));
  citySel.innerHTML = sortedCities.map((c) => `<option value="${c.city_id}">${c.province_name} · ${c.region}</option>`).join("");
  citySel.value = STATE.selectedCity;
  citySel.addEventListener("change", () => selectCity(citySel.value, true));

  const regSel = document.getElementById("regionZoomSelect");
  for (const r of Object.keys(REGION_VIEWS)) {
    const opt = document.createElement("option");
    opt.value = r; opt.textContent = r;
    regSel.appendChild(opt);
  }
  regSel.addEventListener("change", () => {
    flyToRegion(regSel.value);
  });

  const evSel = document.getElementById("eventSelect");
  evSel.innerHTML = DATA.events.map((e) => `<option value="${e.id}">${e.label}</option>`).join("");
  evSel.value = STATE.eventId;
  evSel.addEventListener("change", () => {
    activateHistoricEvent(evSel.value);
  });

  const cluFilt = document.getElementById("clusterFilterSelect");
  for (const p of DATA.clustering.profiles) {
    const opt = document.createElement("option");
    opt.value = String(p.cluster_id);
    opt.textContent = `Cụm ${p.cluster_id}: ${p.cluster_label} (${p.city_count} tỉnh)`;
    cluFilt.appendChild(opt);
  }
  cluFilt.addEventListener("change", renderClusterTable);

  // Compare cities customizable PINNED picker (saved to localStorage)
  STATE.pinnedCmpCities = loadPinnedCmpCities();
  STATE.cmpCities = STATE.pinnedCmpCities.slice(0, 4);
  const picker = document.getElementById("cmpCityPicker");

  const isDefaultPinned = () => {
    const def = DEFAULT_PINNED_CMP_CITIES.filter((id) => CITY_BY_ID[id]);
    return STATE.pinnedCmpCities.length === def.length && STATE.pinnedCmpCities.every((id, i) => id === def[i]);
  };

  const togglePinCmpCity = (id) => {
    if (!CITY_BY_ID[id]) return;
    if (STATE.pinnedCmpCities.includes(id)) {
      if (STATE.pinnedCmpCities.length <= 1) return;
      STATE.pinnedCmpCities = STATE.pinnedCmpCities.filter((x) => x !== id);
      STATE.cmpCities = STATE.cmpCities.filter((x) => x !== id);
      if (!STATE.cmpCities.length) STATE.cmpCities = [STATE.pinnedCmpCities[0]];
    } else {
      STATE.pinnedCmpCities.push(id);
    }
    savePinnedCmpCities(STATE.pinnedCmpCities);
    drawPicker();
    renderCityCompareChart();
  };

  const drawPicker = () => {
    for (const cid of STATE.cmpCities) {
      if (CITY_BY_ID[cid] && !STATE.pinnedCmpCities.includes(cid)) {
        STATE.pinnedCmpCities.push(cid);
        savePinnedCmpCities(STATE.pinnedCmpCities);
      }
    }
    const canUnpin = STATE.pinnedCmpCities.length > 1;
    const tagsHtml = STATE.pinnedCmpCities
      .map((id) => {
        const selected = STATE.cmpCities.includes(id);
        const unpinHtml = canUnpin
          ? `<span class="city-tag-unpin" data-unpin-id="${id}" title="Gỡ ghim khỏi thanh">×</span>`
          : "";
        return `<button type="button" class="city-tag ${selected ? "selected" : ""}" data-id="${id}" title="${selected ? "Đang vẽ trên đồ thị (bấm để ẩn)" : "Đã ghim (bấm để vẽ so sánh)"}"><span>${CITY_BY_ID[id].province_name}</span>${unpinHtml}</button>`;
      })
      .join("");
    const resetHtml = !isDefaultPinned()
      ? `<button type="button" class="city-tag-reset" id="btnResetPinnedCmp" title="Khôi phục 4 tỉnh mặc định">↺</button>`
      : "";
    picker.innerHTML = tagsHtml + resetHtml;

    picker.querySelectorAll(".city-tag").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        const unpinEl = ev.target.closest("[data-unpin-id]");
        if (unpinEl) {
          ev.stopPropagation();
          togglePinCmpCity(unpinEl.dataset.unpinId);
          return;
        }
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

    const resetBtn = document.getElementById("btnResetPinnedCmp");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        STATE.pinnedCmpCities = DEFAULT_PINNED_CMP_CITIES.filter((id) => CITY_BY_ID[id]);
        STATE.cmpCities = [...STATE.pinnedCmpCities];
        savePinnedCmpCities(STATE.pinnedCmpCities);
        drawPicker();
        renderCityCompareChart();
      });
    }
  };
  drawPicker();

  // Wire Expandable Liquid Glass Province Searches (Tab 1, Tab 2, Tab 3)
  setupExpandableCitySearch({
    shellId: "stationSearchShell",
    sortedCities,
    isSelected: (c) => c.city_id === STATE.selectedCity,
    onSelect: (city) => selectCity(city.city_id, true),
    closeOnSelect: true,
  });

  setupExpandableCitySearch({
    shellId: "cmpSearchShell",
    sortedCities,
    isSelected: (c) => STATE.cmpCities.includes(c.city_id),
    isPinned: (c) => STATE.pinnedCmpCities.includes(c.city_id),
    sortMatches: (list) =>
      list.sort((a, b) => {
        const pa = STATE.pinnedCmpCities.includes(a.city_id) ? 0 : 1;
        const pb = STATE.pinnedCmpCities.includes(b.city_id) ? 0 : 1;
        return pa - pb || a.province_name.localeCompare(b.province_name, "vi");
      }),
    onPinToggle: (city) => togglePinCmpCity(city.city_id),
    getBadge: (_c, selected) =>
      selected
        ? `<span class="gsm-badge gsm-badge-selected">✓ Đang vẽ</span>`
        : STATE.cmpCities.length >= 5
          ? `<span class="gsm-badge gsm-badge-muted">Tối đa 5</span>`
          : `<span class="gsm-badge">+ Vẽ</span>`,
    onSelect: (city) => {
      const id = city.city_id;
      if (STATE.cmpCities.includes(id)) {
        if (STATE.cmpCities.length > 1) STATE.cmpCities = STATE.cmpCities.filter((x) => x !== id);
      } else if (STATE.cmpCities.length < 5) {
        STATE.cmpCities.push(id);
        if (!STATE.pinnedCmpCities.includes(id)) {
          STATE.pinnedCmpCities.push(id);
          savePinnedCmpCities(STATE.pinnedCmpCities);
        }
      }
      drawPicker();
      renderCityCompareChart();
    },
    closeOnSelect: false,
  });

  setupExpandableCitySearch({
    shellId: "clusterSearchShell",
    sortedCities,
    isSelected: (c) => c.city_id === STATE.selectedCity,
    onQueryChange: (q) => {
      STATE.clusterQuery = q;
      renderClusterTable();
    },
    onSelect: (city) => {
      STATE.clusterQuery = "";
      const inp = document.querySelector("#clusterSearchShell .glass-search-input");
      if (inp) inp.value = "";
      renderClusterTable();
      switchTab("map");
      selectCity(city.city_id, true);
    },
    closeOnSelect: true,
    keepQueryOnClose: true,
  });

  // Mode, Layer, Period, Opacity, Toggles
  document.getElementById("modeSelect").addEventListener("change", (e) => {
    STATE.mode = e.target.value;
    if (STATE.mode === "event") {
      activateHistoricEvent(STATE.eventId);
    } else {
      populateLayerSelect();
      updateMapAndInspector();
    }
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

  // Alert Threshold Guide Popover (? Ngưỡng)
  const alertHelpWrap = document.getElementById("alertHelpWrap");
  const btnAlertHelp = document.getElementById("btnAlertHelp");
  if (alertHelpWrap && btnAlertHelp) {
    btnAlertHelp.addEventListener("click", (e) => {
      e.stopPropagation();
      const open = alertHelpWrap.classList.toggle("is-open");
      btnAlertHelp.setAttribute("aria-expanded", String(open));
    });
    document.addEventListener("click", (e) => {
      if (!alertHelpWrap.contains(e.target) && alertHelpWrap.classList.contains("is-open")) {
        alertHelpWrap.classList.remove("is-open");
        btnAlertHelp.setAttribute("aria-expanded", "false");
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && alertHelpWrap.classList.contains("is-open")) {
        alertHelpWrap.classList.remove("is-open");
        btnAlertHelp.setAttribute("aria-expanded", "false");
      }
    });
  }

  // Zoom 3-Step Segmented Bar (1 · Cả nước | 2 · Vùng | 3 · Tỉnh)
  document.getElementById("zoomNational").addEventListener("click", () => {
    STATE.zoomLevel = "national";
    applyRegionHighlight([]);
    syncZoomLevelUI();
    fitVietnamBounds(true);
    updateMapAndInspector();
  });
  document.getElementById("zoomRegion").addEventListener("click", () => {
    if (STATE.selectedRegions.length) {
      flyToRegions(STATE.selectedRegions, STATE.activeRegionLabel, false);
    } else {
      const fallbackReg = CITY_BY_ID[STATE.selectedCity]?.region || Object.keys(REGION_VIEWS)[0];
      flyToRegion(fallbackReg);
    }
  });
  document.getElementById("zoomSelected").addEventListener("click", () => {
    selectCity(STATE.selectedCity, true);
  });

  // Quick Historic Extreme Event Buttons
  document.querySelectorAll(".mini-evt-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      activateHistoricEvent(btn.dataset.event);
    });
  });

  // Timeline Month / 15-Day Event Controls + Play/Pause Animation
  const stepTimeline = (delta) => {
    if (STATE.mode === "event") {
      const ev = EVENT_BY_ID[STATE.eventId] || DATA.events[0];
      const dates = getEventDates(ev);
      if (!dates.length) return;
      const peakIdx = getEventPeakDayIdx(ev);
      STATE.eventDayIdx = (STATE.eventDayIdx + delta + dates.length) % dates.length;
      if (STATE.eventDayIdx !== peakIdx && !["precipitation_sum", "temperature_mean", "temperature_max", "relative_humidity_mean"].includes(STATE.layer)) {
        STATE.layer = "precipitation_sum";
        populateLayerSelect();
      }
      updateMapAndInspector();
    } else {
      STATE.month = ((STATE.month - 1 + delta + 12) % 12) + 1;
      updateMapAndInspector();
    }
  };

  document.querySelectorAll(".month-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.month = Number(btn.dataset.month);
      updateMapAndInspector();
    });
  });
  document.getElementById("btnPrevMonth").addEventListener("click", () => stepTimeline(-1));
  document.getElementById("btnNextMonth").addEventListener("click", () => stepTimeline(1));
  const playBtn = document.getElementById("btnPlayMonths");
  playBtn.addEventListener("click", () => {
    if (STATE.playing) {
      stopTimelinePlayback();
      return;
    }
    STATE.playing = true;
    playBtn.classList.add("playing");
    playBtn.textContent = "❚❚ Dừng";
    STATE.playTimer = setInterval(() => stepTimeline(1), STATE.mode === "event" ? 750 : 900);
  });

  // Inspector Subtabs (Wind Rose vs 3-Period Shift vs Top 5 Ranking)
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.subInspector = btn.dataset.sub;
      const allowRank = getActiveInspectorContext().scope !== "city";
      applyInspectorSubtabVisibility(allowRank);
      setTimeout(() => Object.values(CHARTS).forEach((c) => c && c.resize()), 30);
    });
  });

  // Tab 2 & Tab 4 Controls
  document.getElementById("eda3dPairSelect").addEventListener("change", renderTabEda3D);
  document.getElementById("cmpVarSelect").addEventListener("change", renderCityCompareChart);
  document.getElementById("evalMetricSelect").addEventListener("change", renderBaselineChart);

  window.addEventListener("resize", () => {
    Object.values(CHARTS).forEach((c) => c && c.resize());
    resizeWindCanvas();
    syncAllGliders();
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

  document.body.classList.toggle("tab-map-active", STATE.tab === "map");
  populateLayerSelect();
  wireControls();
  initGlassSheen();
  syncAllGliders();
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(syncAllGliders);
  }
  initMap();
}

bootstrap().catch((err) => {
  console.error(err);
  document.getElementById("capAlertChips").innerHTML = `<span class="pill pill-red">Lỗi nạp dữ liệu: ${err.message}</span>`;
});
