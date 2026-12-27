import numpy as np
import pandas as pd
import pytest

from src.clustering import pipeline as p


@pytest.fixture(scope="module")
def result():
    profiles, meta = p.load_inputs()
    features, _ = p.select_features(profiles)
    _, _, cluster_id, distance, _ = p.fit_final(profiles, meta, features)
    assignments, table = p.build_tables(profiles, features, cluster_id, distance)
    return profiles, meta, features, assignments, table


def test_features_have_no_geography(result):
    features = result[2]
    banned = {"city_id", "region", "province_name", "latitude", "longitude",
              "elevation", "pressure_mean_annual"}
    assert len(features) == 17
    assert not banned & set(features)


def test_assignments_follow_contract(result):
    assignments = result[3]
    assert list(assignments.columns) == ["dataset_version", "model_version", "city_id",
                                         "cluster_id", "distance_to_centroid"]
    assert len(assignments) == assignments["city_id"].nunique() == 63
    assert set(assignments["cluster_id"]) == set(p.CLUSTER_LABELS)
    assert (assignments["distance_to_centroid"] >= 0).all()


def test_shared_grid_pairs_get_same_cluster(result):
    _, meta, _, assignments, _ = result
    assert p.unique_grid_mask(meta).sum() == 60
    merged = meta.merge(assignments, on="city_id")
    assert (merged.groupby(["latitude", "longitude"])["cluster_id"].nunique() == 1).all()


def test_labels_match_cluster_meaning(result):
    t = result[4].set_index("cluster_id")
    assert t["temp_mean_annual"].idxmin() == 0
    assert t["diurnal_temp_range_mean"].idxmax() == 1
    assert t["temp_annual_range"].idxmax() == 2
    assert t["precip_annual_mean_mm"].idxmax() == 3
    assert t["temp_mean_annual"].idxmax() == 4


def test_result_is_reproducible(result):
    profiles, meta, features, assignments, _ = result
    again = p.fit_final(profiles, meta, features)[2]
    assert np.array_equal(again, assignments["cluster_id"])


def test_clusters_are_stable_across_periods(result):
    profiles, meta, features, assignments, _ = result
    by_period = p.load_period_profiles(profiles)
    periods, pairs = p.period_stability(
        by_period, meta, features, assignments["cluster_id"].to_numpy())
    assert list(periods["period"]) == p.PERIODS
    assert len(pairs) == 3
    assert periods["ari_vs_full"].min() > 0.9
    assert periods["changed_count"].max() <= 2


def test_period_profiles_average_back_to_full_period(result):
    """Trung bình 3 giai đoạn 5 năm phải khớp với bảng 15 năm của TV2."""
    profiles = result[0]
    by_period = p.load_period_profiles(profiles)
    for col in ["precip_annual_mean_mm", "rainy_days_per_year", "heavy_rain_days_per_year"]:
        mean = sum(part[col] for part in by_period.values()) / len(by_period)
        assert np.allclose(mean, profiles[col], atol=0.01)


def test_incomplete_period_is_rejected(tmp_path, result):
    table = pd.read_csv(p.INPUT_DIR / "city_climate_profiles_by_period.csv")
    table.iloc[1:].to_csv(tmp_path / "city_climate_profiles_by_period.csv", index=False)
    with pytest.raises(ValueError, match="63"):
        p.load_period_profiles(result[0], tmp_path)


def test_missing_city_is_rejected(tmp_path, result):
    profiles, meta = result[0], result[1]
    profiles.iloc[:62].to_csv(tmp_path / "city_climate_profiles.csv", index=False)
    meta.to_csv(tmp_path / "city_metadata.csv", index=False)
    with pytest.raises(ValueError, match="63"):
        p.load_inputs(tmp_path)
