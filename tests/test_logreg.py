"""logreg.py checked against the expected outputs printed in reference/Homework1.ipynb."""

import numpy as np

from wf.logreg import (
    cost,
    gradient,
    gradient_descent,
    logreg_predict,
    one_hot,
    predict_one_vs_all,
    sigmoid,
    train_one_vs_all,
)


def test_sigmoid():
    assert sigmoid(0) == 0.5
    assert np.isclose(sigmoid(2), 0.8807970779778823)


def test_cost_matches_homework_1():
    # same setup as the Homework 1 cell under compute_cost_logistic_reg
    np.random.seed(1)
    X = np.random.rand(5, 6)
    y = np.array([0, 1, 0, 1, 0])
    w = np.random.rand(X.shape[1]).reshape(-1,) - 0.5
    assert np.isclose(cost(X, y, w, 0.5, 0.7), 0.6850849138741673)


def test_gradient_matches_homework_1():
    # same setup as the Homework 1 cell under compute_gradient_logistic_reg
    np.random.seed(1)
    X = np.random.rand(5, 3)
    y = np.array([0, 1, 0, 1, 0])
    w = np.random.rand(X.shape[1])
    dj_db, dj_dw = gradient(X, y, w, 0.5, 0.7)
    assert np.isclose(dj_db, 0.341798994972791)
    assert np.allclose(dj_dw, [0.17380012933994293, 0.32007507881566943, 0.10776313396851499])


def test_gradient_for_many_models_equals_one_model_at_a_time():
    np.random.seed(1)
    X = np.random.rand(5, 3)
    Y = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]])
    W = np.random.rand(3, 2)
    b = np.array([0.5, -0.2])
    dj_db, dj_dw = gradient(X, Y, W, b, 0.7)
    for c in range(2):
        one_db, one_dw = gradient(X, Y[:, c], W[:, c], b[c], 0.7)
        assert np.isclose(dj_db[c], one_db) and np.allclose(dj_dw[:, c], one_dw)


def test_gradient_descent_lowers_the_cost():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    w, b = gradient_descent(X, y, lambda_=0.0, alpha=0.5, iterations=100)
    assert cost(X, y, w, b, 0.0) < cost(X, y, np.zeros(1), 0.0, 0.0)  # starting cost is log(2)
    assert w[0] > 0  # bigger x means more likely class 1


def test_larger_lambda_gives_smaller_weights():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    w_none, _ = gradient_descent(X, y, lambda_=0.0, alpha=0.5, iterations=200)
    w_strong, _ = gradient_descent(X, y, lambda_=10.0, alpha=0.5, iterations=200)
    assert abs(w_strong[0]) < abs(w_none[0])


def test_one_hot():
    assert one_hot(np.array([7, 3, 7]), np.array([3, 7])).tolist() == [[0, 1], [1, 0], [0, 1]]


def test_one_vs_all_on_three_easy_groups():
    X = np.array([[-5.0, 0.0], [-4.0, 0.0], [0.0, 5.0], [0.0, 4.0], [5.0, 0.0], [4.0, 0.0]])
    y = np.array([10, 10, 20, 20, 30, 30])
    classes, W, b = train_one_vs_all(X, y, lambda_=0.0, alpha=0.5, iterations=200)
    assert classes.tolist() == [10, 20, 30] and W.shape == (2, 3) and b.shape == (3,)
    assert predict_one_vs_all(X, classes, W, b).tolist() == y.tolist()
    assert logreg_predict(X, y, np.array([[-3.0, 0.0], [0.0, 3.0]]), iterations=200).tolist() == [10, 20]
