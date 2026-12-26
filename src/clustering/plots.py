"""Bốn hình cho báo cáo và dashboard."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Polygon
from sklearn.decomposition import PCA

from src.clustering.pipeline import CLUSTER_LABELS, K_FINAL, ROOT
from src.visualization.weather_maps import _add_sovereignty_annotations, _iter_polygons

COLORS = ["#6a4ce2", "#f6c445", "#56b4e9", "#00695c", "#d55e00"]
TEXT_COLORS = ["white", "black", "black", "white", "white"]
MARKERS = ["o", "s", "^", "D", "v"]


def _save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _center(ring):
    """Trọng tâm và diện tích có dấu của một đa giác."""
    dx, dy = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]
    cross = dx[:-1] * dy[1:] - dx[1:] * dy[:-1]
    area = cross.sum() / 2
    x = ((dx[:-1] + dx[1:]) * cross).sum() / (6 * area) + ring[0, 0]
    y = ((dy[:-1] + dy[1:]) * cross).sum() / (6 * area) + ring[0, 1]
    return x, y, area


def plot_k_selection(comparison, path):
    panels = [("silhouette", "Silhouette (cao hơn là tốt)"),
              ("davies_bouldin", "Davies–Bouldin (thấp hơn là tốt)"),
              ("calinski_harabasz", "Calinski–Harabasz (cao hơn là tốt)")]
    styles = {"KMeans": ("#257de0", "o", "-"), "Agglomerative_ward": ("#f47230", "s", "--")}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (column, title) in zip(axes, panels):
        for name, (color, marker, line) in styles.items():
            sub = comparison[comparison["algorithm"] == name]
            ax.plot(sub["k"], sub[column], color=color, marker=marker, ls=line, lw=2, label=name)
        ax.axvline(K_FINAL, color="#999999", lw=1, ls=":")
        ax.set(title=title, xlabel="Số cụm k")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_pca(X, meta, cluster_id, mask, path):
    pca = PCA(2).fit(X[mask])
    xy, var = pca.transform(X), pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(K_FINAL):
        m = cluster_id == c
        ax.scatter(*xy[m].T, s=70, c=COLORS[c], marker=MARKERS[c], edgecolor="white",
                   lw=1, label=f"{c}: {CLUSTER_LABELS[c]}")
    for name in ["lam_dong", "lang_son", "dak_nong", "ninh_thuan", "thua_thien_hue", "ha_noi"]:
        i = meta.index[meta["city_id"] == name]
        if len(i):
            ax.annotate(meta.loc[i[0], "province_name"], xy[i[0]], xytext=(-52, 6) if name in ("ha_noi", "dak_nong") else (7, 6),
                        textcoords="offset points", fontsize=9)
    ax.set(xlabel=f"PC1 ({var[0]:.1f}% phương sai)", ylabel=f"PC2 ({var[1]:.1f}% phương sai)",
           title="63 tỉnh trên hai thành phần chính (chỉ để trực quan hóa)")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    _save(fig, path)


def plot_map(meta, cluster_id, path):
    geo = json.loads((ROOT / "configs/geojson/vietnam_provinces.geojson").read_text(encoding="utf-8"))
    by_name = dict(zip(meta["geojson_name"], cluster_id))
    fig, ax = plt.subplots(figsize=(9, 11))
    for feature in geo["features"]:
        c = by_name[feature["properties"]["Name"]]
        patches = [Polygon(ring, facecolor=COLORS[c], edgecolor="white", lw=0.6)
                   for ring in _iter_polygons(feature["geometry"])]
        for patch in patches:
            ax.add_patch(patch)
        if feature["properties"].get("Note") is None:  # không ghi số lên hai quần đảo
            x, y = _center(max(patches, key=lambda q: abs(_center(q.get_xy())[2])).get_xy())[:2]
            ax.text(x, y, str(c), color=TEXT_COLORS[c], fontsize=7, ha="center", va="center")
    _add_sovereignty_annotations(ax)
    ax.set_xlim(101.8, 117.5)
    ax.set_ylim(7.5, 23.8)
    ax.set_aspect(1.04)
    ax.set_axis_off()
    ax.set_title("Cụm khí hậu của 63 tỉnh/thành (số = cluster_id)")
    ax.legend(handles=[Patch(color=COLORS[c], label=f"{c}: {CLUSTER_LABELS[c]}")
                       for c in range(K_FINAL)], loc="upper right", frameon=False, fontsize=10)
    _save(fig, path)


def plot_profiles(profiles, features, cluster_id, path):
    z = (profiles[features] - profiles[features].mean()) / profiles[features].std(ddof=0)
    table = z.groupby(cluster_id).mean().T
    limit = np.abs(table.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(table, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i, j in np.ndindex(table.shape):
        v = table.iat[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.65 * limit else "black")
    ax.set_xticks(range(K_FINAL), [f"Cụm {c}" for c in table.columns])
    ax.set_yticks(range(len(features)), features)
    ax.set_title("Đặc trưng nổi bật của từng cụm (z-score so với trung bình 63 tỉnh)")
    fig.colorbar(image, label="z-score", shrink=0.7)
    _save(fig, path)
