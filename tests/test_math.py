"""Each formula checked against a small example worked out by hand (shown in the .md docs)."""

import numpy as np

from wf.features import bursts, feature_matrix, trace_features
from wf.preprocess import (
    correlation_matrix,
    features_to_drop,
    iqr_fences,
    iqr_keep_mask,
    most_correlated_pairs,
    zscore_apply,
    zscore_fit,
)


def test_iqr_fences_example_from_preprocess_md():
    # Q1 = 3, Q3 = 7, IQR = 4 -> fences 3 - 6 = -3 and 7 + 6 = 13
    assert iqr_fences([1, 2, 3, 4, 5, 6, 7, 8, 100]) == (-3, 13)


def test_iqr_keep_mask_uses_each_sites_own_fences():
    # site 0 is a small website, site 1 a big one; 100 is normal for site 1 but an outlier for site 0
    lengths = [1, 2, 3, 4, 5, 6, 7, 8, 100] + [96, 97, 98, 99, 100, 101, 102, 103, 104]
    sites = [0] * 9 + [1] * 9
    keep = iqr_keep_mask(lengths, sites)
    assert keep.tolist() == [True] * 8 + [False] + [True] * 9


# --- features.py: the worked example in features.md ---

EXAMPLE_TIMES = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
EXAMPLE_DIRECTIONS = np.array([1, 1, -1, -1, -1, 1, -1], dtype=np.int8)


def test_bursts():
    directions, lengths = bursts(EXAMPLE_DIRECTIONS)
    assert directions.tolist() == [1, -1, 1, -1]
    assert lengths.tolist() == [2, 3, 1, 1]


def test_trace_features_worked_example():
    f = trace_features(EXAMPLE_TIMES, EXAMPLE_DIRECTIONS)
    assert len(f) == 38
    expected = {
        "total_cells": 7, "outgoing_cells": 3, "incoming_cells": 4,
        "outgoing_fraction": 3 / 7, "total_time": 0.9,
        "out_order_mean": 2.0, "out_order_std": np.sqrt(14 / 3),
        "in_order_mean": 3.75, "in_order_std": np.sqrt(8.75 / 4),
        "chunk_out_mean": 3, "chunk_out_std": 0, "chunk_out_median": 3, "chunk_out_max": 3,
        "out_burst_count": 2, "out_burst_mean": 1.5, "out_burst_max": 2,
        "in_burst_mean": 2, "in_burst_max": 3,
    }
    for name, value in expected.items():
        assert np.isclose(f[name], value), name
    assert [f[f"first_{i}"] for i in range(1, 21)] == [1, 1, -1, -1, -1, 1, -1] + [0] * 13


def test_concentration_uses_chunks_of_30():
    directions = np.array([1] * 30 + [-1] * 30 + [1] * 5, dtype=np.int8)  # chunk counts 30, 0, 5
    f = trace_features(np.arange(len(directions), dtype=float), directions)
    assert np.isclose(f["chunk_out_mean"], 35 / 3)
    assert f["chunk_out_median"] == 5 and f["chunk_out_max"] == 30


def test_feature_matrix_shape_and_order():
    traces = {(1, 0): (EXAMPLE_TIMES, EXAMPLE_DIRECTIONS), (0, 3): (EXAMPLE_TIMES, -EXAMPLE_DIRECTIONS)}
    X, sites, instances, names = feature_matrix(traces)
    assert X.shape == (2, 38) and len(names) == 38
    assert sites.tolist() == [0, 1] and instances.tolist() == [3, 0]  # sorted by (site, instance)


# --- preprocess.py: z-score (C1) and Pearson correlation (D1) ---


def test_zscore_matches_deck_03_slide_39():
    # slide 39: mean 54,000, std 16,000 -> 73,600 becomes 1.225
    assert np.isclose(zscore_apply(np.array([73_600.0]), 54_000, 16_000)[0], 1.225)


def test_zscore_fit_gives_mean_0_std_1():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 60.0]])
    Z = zscore_apply(X, *zscore_fit(X))
    assert np.allclose(Z.mean(axis=0), 0) and np.allclose(Z.std(axis=0), 1)


def test_zscore_constant_feature_becomes_zeros():
    X = np.array([[1.0, 5.0], [1.0, 7.0]])
    Z = zscore_apply(X, *zscore_fit(X))
    assert Z[:, 0].tolist() == [0.0, 0.0]


def test_pearson_matches_deck_03_slide_35_stocks():
    # slide 35: stocks A and B over one week, Cov(A, B) = 4 -> r = 4 / (std_A * std_B) = 0.9407
    A = [2, 3, 5, 4, 6]
    B = [5, 8, 10, 11, 14]
    r = correlation_matrix(np.column_stack([A, B]))
    assert np.isclose(r[0, 1], 4 / (np.std(A) * np.std(B)))
    assert round(r[0, 1], 4) == 0.9407


def test_most_correlated_pairs_finds_the_copy():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    X = np.column_stack([a, 2 * a, [3.0, 1.0, 4.0, 1.0]])
    top = most_correlated_pairs(X, ["a", "twice_a", "noise"], top=1)
    assert top[0][:2] == ("a", "twice_a") and np.isclose(top[0][2], 1.0)


def test_features_to_drop_keeps_one_of_each_near_duplicate_pair():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    X = np.column_stack([a, 2 * a, [3.0, 1.0, 4.0, 1.0], 3 * a])
    # a, twice_a and thrice_a are copies of each other: keep the first, drop the other two
    assert sorted(features_to_drop(X, ["a", "twice_a", "noise", "thrice_a"], threshold=0.95)) == ["thrice_a", "twice_a"]
    assert features_to_drop(X, ["a", "twice_a", "noise", "thrice_a"], threshold=1.5) == []
