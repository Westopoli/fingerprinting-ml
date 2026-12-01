import numpy as np

from wf.evaluate import (
    accuracy,
    clean_and_scale,
    confusion_matrix,
    cross_validate,
    cross_validate_knn,
    fold_rows,
    predict_with_model,
    split_rows,
)
from wf.knn import knn_predict, majority_vote, minkowski_distances, nearest_labels
from wf.logreg import logreg_predict


def test_euclidean_matches_deck_06_slide_26():
    # x = (10.5, 3), nearest training point (10.1, 2.3) -> distance 0.81
    d = minkowski_distances(np.array([[10.5, 3.0]]), np.array([[10.1, 2.3]]), p=2)
    assert round(d[0, 0], 2) == 0.81


def test_manhattan_adds_the_differences():
    d = minkowski_distances(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), p=1)
    assert d[0, 0] == 7.0


def test_majority_vote_and_tie_break():
    assert majority_vote(np.array([2, 7, 7])) == 7
    assert majority_vote(np.array([2, 7, 7, 2])) == 2  # tie: 2 has the closest neighbor


def test_knn_predict_small_example():
    X_train = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    y_train = np.array([0, 0, 0, 1, 1, 1])
    assert knn_predict(X_train, y_train, np.array([[0.05], [4.9]]), k=3).tolist() == [0, 1]


def test_nearest_labels_are_closest_first():
    X_train = np.array([[0.0], [1.0], [5.0]])
    y_train = np.array([7, 8, 9])
    assert nearest_labels(X_train, y_train, np.array([[4.0]]), k=2).tolist() == [[9, 8]]


def test_split_gives_each_site_20_percent_test():
    sites = np.repeat(np.arange(10), 100)
    train, test = split_rows(sites)
    assert np.bincount(sites[test]).tolist() == [20] * 10
    assert len(set(train) & set(test)) == 0 and len(train) + len(test) == 1000


def test_accuracy_and_confusion_matrix():
    y_true, y_pred = np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2])
    assert accuracy(y_true, y_pred) == 0.75
    assert confusion_matrix(y_true, y_pred, 3).tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_folds_use_every_training_row_once_for_validation():
    sites = np.repeat(np.arange(4), 25)
    train = np.concatenate([np.arange(site * 25, site * 25 + 20) for site in range(4)])  # 20 rows per site
    folds = fold_rows(train, sites)
    assert len(folds) == 10
    validation = np.concatenate([v for _, v in folds])
    assert sorted(validation) == train.tolist()
    for train_part, validation_part in folds:
        assert len(set(train_part) & set(validation_part)) == 0
        assert np.bincount(sites[validation_part]).tolist() == [2, 2, 2, 2]  # stratified


def test_clean_and_scale_fits_on_training_rows_only():
    X_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [100.0]])
    y_train = np.zeros(9, dtype=int)
    X_other = np.array([[100.0]])
    A, y, B = clean_and_scale(X_train, y_train, X_train[:, 0], X_other)
    assert len(A) == 8 and len(y) == 8          # 100 is an IQR outlier among the training rows
    assert np.isclose(A.mean(), 0) and np.isclose(A.std(), 1)
    assert np.isclose(B[0, 0], (100 - 4.5) / np.std([1, 2, 3, 4, 5, 6, 7, 8]))  # kept, scaled with training numbers
    A, y, B = clean_and_scale(X_train, y_train, X_train[:, 0], X_other, remove_outliers=False, scale=False)
    assert len(A) == 9 and B[0, 0] == 100.0


def two_blobs():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (50, 2)), rng.normal(3, 1, (50, 2))])
    y = np.repeat([0, 1], 50)
    return X, y, np.full(100, 10.0)


def test_cross_validate_returns_training_and_validation_accuracy():
    X, y, lengths = two_blobs()
    folds = fold_rows(np.arange(100), y)
    # k = 1: every training row is its own nearest neighbor, so training accuracy is exactly 1
    train_accuracy, validation_accuracy = cross_validate(X, y, lengths, folds, "knn", {"k": 1, "p": 2})
    assert train_accuracy == 1.0
    assert 0.8 < validation_accuracy <= 1.0  # two blobs 3 apart: mostly right, never better than perfect


def test_predict_with_model_runs_the_named_model():
    X_train = np.array([[-5.0, 0.0], [-4.0, 0.0], [0.0, 5.0], [0.0, 4.0], [5.0, 0.0], [4.0, 0.0]])
    y_train = np.array([10, 10, 20, 20, 30, 30])
    X_test = np.array([[-3.0, 0.0], [0.0, 3.0]])
    knn_guesses = predict_with_model("knn", {"k": 1, "p": 2}, X_train, y_train, X_test)
    assert knn_guesses.tolist() == knn_predict(X_train, y_train, X_test, 1, 2).tolist() == [10, 20]
    settings = {"lambda": 0.0, "alpha": 0.5, "iterations": 200}
    logreg_guesses = predict_with_model("logreg", settings, X_train, y_train, X_test)
    assert logreg_guesses.tolist() == logreg_predict(X_train, y_train, X_test, 0.0, 0.5, 200).tolist() == [10, 20]


def test_cross_validate_knn_equals_cross_validate_for_each_k():
    X, y, lengths = two_blobs()
    folds = fold_rows(np.arange(100), y)
    fast = cross_validate_knn(X, y, lengths, folds, ks=[1, 3, 5], p=2)
    for k in [1, 3, 5]:
        assert fast[k] == cross_validate(X, y, lengths, folds, "knn", {"k": k, "p": 2})
    assert fast[1][0] == 1.0  # k = 1: every training row is its own nearest neighbor
