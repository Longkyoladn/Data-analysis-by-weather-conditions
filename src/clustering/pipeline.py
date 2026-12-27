"""Chọn đặc trưng, so sánh mô hình, đánh giá độ ổn định và tạo nhãn cụm."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "PROCESSED" / "tv3_clustering"
DATASET_VERSION = "era5_hourly_vietnam_63_locations_2010_2024_v1"
MODEL_VERSION = "kmeans_k5_17feat_v1"
SEED, N_INIT, K_FINAL = 42, 50, 5
K_RANGE = range(2, 8)
CORR_LIMIT = 0.95
PERIODS = ["2010-2014", "2015-2019", "2020-2024"]

# Áp suất bề mặt gần như là độ cao (r = -0.93) nên bị loại trước.
EXCLUDED = ["pressure_mean_annual"]

# Thứ tự ưu tiên: khi hai biến trùng thông tin, giữ biến đứng trước (dễ diễn giải hơn).
FEATURE_PRIORITY = [
    "temp_mean_annual", "temp_annual_range", "diurnal_temp_range_mean",
    "humidity_mean_annual", "precip_annual_mean_mm", "rainy_days_per_year",
    "heavy_rain_days_per_year", "precip_seasonality_index", "dry_months_count",
    "top3_wettest_months_ratio", "wind_speed_max_mean", "cloud_cover_mean_annual",
    "solar_radiation_daily_mean_mj", "tcwv_mean_annual", "precip_annual_std_mm",
    "precip_std_daily", "temp_max_mean", "temp_min_mean", "temp_std_daily",
    "wind_speed_mean_annual", "wind_speed_max_p95",
]

# cluster_id được đánh số theo nhiệt độ trung bình tăng dần. Chỉ đúng với K_FINAL = 5.
CLUSTER_LABELS = {
    0: "Mát ẩm, nhiều ngày mưa",
    1: "Ít mưa, biên độ nhiệt ngày lớn",
    2: "Biên độ nhiệt năm lớn, ít nắng",
    3: "Mưa nhiều, không có tháng khô",
    4: "Nóng quanh năm, nhiều nắng",
}


def load_inputs(input_dir=INPUT_DIR):
    """Đọc gói H02 và kiểm tra khóa trước khi dùng."""
    profiles = pd.read_csv(Path(input_dir) / "city_climate_profiles.csv")
    meta = pd.read_csv(Path(input_dir) / "city_metadata.csv")
    profiles = profiles.sort_values("city_id").reset_index(drop=True)
    meta = meta.sort_values("city_id").reset_index(drop=True)

    if len(profiles) != 63 or profiles["city_id"].duplicated().any():
        raise ValueError("Cần đúng 63 city_id không trùng")
    if not profiles["city_id"].equals(meta["city_id"]):
        raise ValueError("city_id của profiles và metadata không khớp")
    if set(profiles["dataset_version"]) != {DATASET_VERSION}:
        raise ValueError("Sai dataset_version")
    expected = set(FEATURE_PRIORITY) | set(EXCLUDED)
    if set(profiles.columns) - {"city_id", "dataset_version"} != expected:
        raise ValueError("Danh sách 22 đặc trưng đã thay đổi")
    if not np.isfinite(profiles[sorted(expected)].to_numpy(dtype=float)).all():
        raise ValueError("Có giá trị null hoặc vô hạn")
    return profiles, meta


def load_period_profiles(profiles, input_dir=INPUT_DIR):
    """Đọc bảng đặc trưng theo giai đoạn của TV2, trả về {giai đoạn: bảng 63 tỉnh}."""
    table = pd.read_csv(Path(input_dir) / "city_climate_profiles_by_period.csv")
    if set(table["period"]) != set(PERIODS):
        raise ValueError(f"Cần đúng các giai đoạn {PERIODS}")
    if set(table["dataset_version"]) != {DATASET_VERSION}:
        raise ValueError("Sai dataset_version")
    columns = sorted(set(FEATURE_PRIORITY) | set(EXCLUDED))
    if not np.isfinite(table[columns].to_numpy(dtype=float)).all():
        raise ValueError("Có giá trị null hoặc vô hạn")

    result = {}
    for period in PERIODS:
        part = table[table["period"] == period].sort_values("city_id").reset_index(drop=True)
        if not part["city_id"].equals(profiles["city_id"]):
            raise ValueError(f"Giai đoạn {period} không đúng 63 city_id")
        result[period] = part
    return result


def select_features(profiles):
    """Trả về (danh sách biến giữ lại, bảng giải thích các biến bị loại)."""
    corr = profiles[FEATURE_PRIORITY].corr()
    kept, dropped = [], [
        {"feature": f, "reason": "đại diện cho độ cao", "kept_instead": "", "r": np.nan}
        for f in EXCLUDED
    ]
    for feature in FEATURE_PRIORITY:
        twin = next((k for k in kept if abs(corr.loc[feature, k]) >= CORR_LIMIT), None)
        if twin is None:
            kept.append(feature)
        else:
            dropped.append({"feature": feature, "reason": "trùng thông tin",
                            "kept_instead": twin, "r": corr.loc[feature, twin]})
    return kept, pd.DataFrame(dropped)


def unique_grid_mask(meta):
    """True cho 60 ô lưới duy nhất. Tọa độ chỉ dùng để bỏ trùng, không phải đặc trưng."""
    return ~meta.duplicated(["latitude", "longitude"]).to_numpy()


def scores(X, labels):
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def compare_models(X):
    """So sánh K-Means và Agglomerative (Ward) với k = 2..7."""
    rows = []
    for k in K_RANGE:
        models = {
            "KMeans": KMeans(k, n_init=N_INIT, random_state=SEED),
            "Agglomerative_ward": AgglomerativeClustering(k, linkage="ward"),
        }
        for name, model in models.items():
            labels = model.fit_predict(X)
            rows.append({"algorithm": name, "k": k, **scores(X, labels),
                         "min_cluster_size": int(np.bincount(labels).min())})
    return pd.DataFrame(rows)


def stability(raw, n_seeds=30, n_subsamples=200):
    """ARI = 1 nghĩa là hai cách chia cụm giống hệt nhau."""
    raw = raw.reset_index(drop=True)
    X = StandardScaler().fit_transform(raw)
    rows = []
    for k in K_RANGE:
        base = KMeans(k, n_init=N_INIT, random_state=SEED).fit_predict(X)
        by_seed = [
            adjusted_rand_score(base, KMeans(k, n_init=N_INIT, random_state=s).fit_predict(X))
            for s in range(n_seeds)
        ]
        rng = np.random.default_rng(0)
        by_sample = []
        for _ in range(n_subsamples):
            idx = rng.choice(len(raw), int(0.8 * len(raw)), replace=False)
            Z = StandardScaler().fit_transform(raw.iloc[idx])
            labels = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
            by_sample.append(adjusted_rand_score(base[idx], labels))
        ward = AgglomerativeClustering(k, linkage="ward").fit_predict(X)
        rows.append({"k": k, "seed_ari_min": min(by_seed),
                     "subsample_ari_mean": float(np.mean(by_sample)),
                     "ward_ari": adjusted_rand_score(base, ward)})
    return pd.DataFrame(rows)


def fit_final(profiles, meta, features):
    """Fit trên 60 ô lưới, gán nhãn cho 63 tỉnh."""
    mask = unique_grid_mask(meta)
    model = make_pipeline(
        StandardScaler(), KMeans(K_FINAL, n_init=N_INIT, random_state=SEED)
    ).fit(profiles.loc[mask, features])
    raw_labels = model.predict(profiles[features])

    # Đánh số lại theo nhiệt độ để cluster_id không phụ thuộc thứ tự ngẫu nhiên.
    order = profiles.groupby(raw_labels)["temp_mean_annual"].mean().sort_values().index
    id_map = {int(old): new for new, old in enumerate(order)}
    cluster_id = np.array([id_map[int(x)] for x in raw_labels])

    X = model[0].transform(profiles[features])
    distance = np.linalg.norm(X - model[1].cluster_centers_[raw_labels], axis=1)
    return model, id_map, cluster_id, distance, X


def period_stability(by_period, meta, features, cluster_id):
    """Chuẩn hóa và phân cụm lại từng giai đoạn, so với nhãn toàn kỳ trên 60 ô lưới.

    Trả về (bảng ARI so với toàn kỳ, bảng ARI giữa từng cặp giai đoạn).
    """
    mask = unique_grid_mask(meta)
    # Dùng chung bộ đặc trưng đã chọn trên toàn kỳ để chỉ thời gian thay đổi.
    labels = {name: fit_final(part, meta, features)[2] for name, part in by_period.items()}
    rows = []
    for name, ids in labels.items():
        moved = [f"{city}:{old}>{new}" for city, old, new
                 in zip(meta["city_id"], cluster_id, ids) if old != new]
        rows.append({"period": name,
                     "ari_vs_full": adjusted_rand_score(cluster_id[mask], ids[mask]),
                     "changed_count": len(moved), "changed_cities": ";".join(moved)})
    pairs = [{"period_a": a, "period_b": b,
              "ari": adjusted_rand_score(labels[a][mask], labels[b][mask])}
             for a, b in combinations(labels, 2)]
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def build_tables(profiles, features, cluster_id, distance):
    """Tạo cluster_assignments và cluster_profiles đúng hợp đồng mục 5.3."""
    assignments = pd.DataFrame({
        "dataset_version": DATASET_VERSION,
        "model_version": MODEL_VERSION,
        "city_id": profiles["city_id"],
        "cluster_id": cluster_id,
        "distance_to_centroid": distance,
    })
    table = profiles.groupby(cluster_id)[features].mean()
    table.insert(0, "cluster_id", table.index)
    table.insert(1, "cluster_label", table["cluster_id"].map(CLUSTER_LABELS))
    table.insert(2, "city_count", np.bincount(cluster_id))
    return assignments, table.reset_index(drop=True)
