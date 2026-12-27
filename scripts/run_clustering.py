"""Chạy toàn bộ phân cụm TV3: python scripts/run_clustering.py"""

import argparse
import json
import platform
import sys
from pathlib import Path

import joblib
import sklearn
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clustering import pipeline as p  # noqa: E402
from src.clustering import plots  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tránh lỗi tiếng Việt trên Windows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=p.INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "clustering")
    parser.add_argument("--figures-dir", type=Path,
                        default=ROOT / "reports" / "figures" / "clustering")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    profiles, meta = p.load_inputs(args.input_dir)
    by_period = p.load_period_profiles(profiles, args.input_dir)
    features, dropped = p.select_features(profiles)
    mask = p.unique_grid_mask(meta)
    print(f"Giữ {len(features)} biến, {mask.sum()} ô lưới duy nhất")
    print(dropped.round(3).to_string(index=False))

    raw60 = profiles.loc[mask, features]
    comparison = p.compare_models(StandardScaler().fit_transform(raw60))
    print("\n", comparison.round(3).to_string(index=False))
    print("\nĐang kiểm tra độ ổn định...")
    stable = p.stability(raw60)
    print(stable.round(3).to_string(index=False))

    model, id_map, cluster_id, distance, X = p.fit_final(profiles, meta, features)
    assignments, table = p.build_tables(profiles, features, cluster_id, distance)
    periods, pairs = p.period_stability(by_period, meta, features, cluster_id)
    print("\nĐộ ổn định theo giai đoạn:")
    print(periods.round(3).to_string(index=False))
    print(pairs.round(3).to_string(index=False))
    metrics = {
        "dataset_version": p.DATASET_VERSION,
        "model_version": p.MODEL_VERSION,
        "algorithm": "KMeans",
        "parameters": {"n_clusters": p.K_FINAL, "n_init": p.N_INIT, "random_state": p.SEED},
        "scaler": "StandardScaler",
        "features": features,
        "fit_population": "60_unique_era5_grids",
        **p.scores(X[mask], cluster_id[mask]),
        "scores_on_63_locations": p.scores(X, cluster_id),
        "stability": stable[stable["k"] == p.K_FINAL].iloc[0].to_dict(),
        "temporal_stability": {
            "ari_vs_full": dict(zip(periods["period"], periods["ari_vs_full"])),
            "pairwise_ari_mean": float(pairs["ari"].mean()),
            "pairwise_ari_min": float(pairs["ari"].min()),
        },
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
    }

    csv_files = {"cluster_assignments.csv": assignments, "cluster_profiles.csv": table,
                 "model_comparison.csv": comparison, "stability.csv": stable,
                 "dropped_features.csv": dropped, "period_stability.csv": periods,
                 "period_pairwise_ari.csv": pairs}
    for name, frame in csv_files.items():
        frame.to_csv(args.output_dir / name, index=False, encoding="utf-8", lineterminator="\n")
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    joblib.dump({"pipeline": model, "cluster_id_map": id_map, "feature_names": features,
                 "dataset_version": p.DATASET_VERSION, "model_version": p.MODEL_VERSION},
                args.output_dir / "clustering_bundle.joblib")

    plots.plot_k_selection(comparison, args.figures_dir / "clu01_k_selection.png")
    plots.plot_pca(X, meta, cluster_id, mask, args.figures_dir / "clu02_pca.png")
    plots.plot_map(meta, cluster_id, args.figures_dir / "clu03_map.png")
    plots.plot_profiles(profiles, features, cluster_id, args.figures_dir / "clu04_profiles.png")

    print("\n", table[["cluster_id", "cluster_label", "city_count"]].to_string(index=False))
    print(f"\nĐã ghi kết quả vào {args.output_dir}")


if __name__ == "__main__":
    main()
