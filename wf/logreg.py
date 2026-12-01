"""Logistic regression with an L2 penalty, ported from Homework 1. See logreg.md.

Homework 1 loops over examples and features one at a time. Here the same equations are written
with whole-array numpy operations, which is far faster and gives the same numbers
(tests/test_logreg.py checks the Homework 1 expected outputs).
"""

import numpy as np


def sigmoid(z):
    """g(z) = 1 / (1 + e^-z): squashes any number into 0..1 (Homework 1, eq. 4 and the gradient section)."""
    return 1 / (1 + np.exp(-z))


def cost(X, y, w, b, lambda_):
    """Regularized logistic cost for one yes/no model (Homework 1 compute_cost_logistic_reg, eq. 3).

    J = 1/m * sum[ -y*log(f) - (1-y)*log(1-f) ]  +  lambda/(2m) * sum(w^2),  f = sigmoid(w.x + b)
    """
    m = len(X)                   # number of examples
    z = X @ w + b                # w.x + b for every example
    f = sigmoid(z)               # the model's confidence for every example, 0..1
    # how wrong the model is on each example
    loss_per_example = -y * np.log(f) - (1 - y) * np.log(1 - f)
    loss = np.sum(loss_per_example) / m
    # the L2 penalty: large weights cost extra
    sum_of_squared_weights = np.sum(w ** 2)
    penalty = lambda_ / (2 * m) * sum_of_squared_weights
    return loss + penalty


def gradient(X, y, w, b, lambda_):
    """Slope of the cost for w and for b (Homework 1 compute_gradient_logistic_reg, eq. 2 and 3).

    dJ/dw = 1/m * sum[ (f - y) * x ]  +  lambda/m * w        dJ/db = 1/m * sum[ f - y ]
    Works for one model (y and w are lists) and for many models at once (y and w are tables
    with one column per model): the numpy lines are the same.
    """
    m = len(X)                   # number of examples
    z = X @ w + b                # w.x + b for every example (and every model)
    f = sigmoid(z)               # the confidence, 0..1
    error = f - y                # f - y: how far each confidence is from the right answer
    # 1/m * sum[ (f - y) * x ]: one slope per weight
    slope_from_errors = X.T @ error / m
    # lambda/m * w: the extra slope that comes from the L2 penalty
    slope_from_penalty = lambda_ / m * w
    dj_dw = slope_from_errors + slope_from_penalty
    # 1/m * sum[ f - y ]: added up over the examples (axis 0)
    dj_db = error.sum(axis=0) / m
    return dj_db, dj_dw


def gradient_descent(X, y, lambda_, alpha, iterations):
    """Start at zero and step downhill (Homework 1, gradient descent eq. 1): w = w - alpha * dJ/dw, same for b."""
    n_features = X.shape[1]
    if y.ndim == 1:
        # y is one list of 0/1 answers: one model, so one weight per feature and one b
        w = np.zeros(n_features)
        b = 0.0
    else:
        # y is a table with one column per model: one column of weights and one b per model
        n_models = y.shape[1]
        w = np.zeros((n_features, n_models))
        b = np.zeros(n_models)
    for step in range(iterations):
        dj_db, dj_dw = gradient(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
    return w, b


def one_hot(labels, classes):
    """One column per class: 1 where the row belongs to that class, 0 elsewhere (deck 08 slide 5)."""
    table = np.zeros((len(labels), len(classes)))
    for column in range(len(classes)):
        is_this_class = labels == classes[column]   # True for the rows of this class
        table[is_this_class, column] = 1.0
    return table


def train_one_vs_all(X, labels, lambda_, alpha, iterations):
    """One yes/no model per website: "is it this website or any other?" (deck 08 slide 5).

    Returns the classes, W (one column of weights per class) and b (one number per class).
    """
    classes = np.unique(labels)
    yes_no_table = one_hot(labels, classes)
    W, b = gradient_descent(X, yes_no_table, lambda_, alpha, iterations)
    return classes, W, b


def predict_one_vs_all(X, classes, W, b):
    """Guess the class whose yes/no model is the most confident (deck 08 slide 7)."""
    z = X @ W + b
    confidence = sigmoid(z)                            # one row per visit, one column per class
    most_confident = np.argmax(confidence, axis=1)     # for each row: the column with the largest value
    return classes[most_confident]                     # change column numbers back into class labels


def logreg_predict(X_train, y_train, X_test, lambda_=0.0, alpha=1.0, iterations=1000):
    """Train on the training rows, then guess a label for each test row (same shape as knn_predict)."""
    classes, W, b = train_one_vs_all(X_train, y_train, lambda_, alpha, iterations)
    return predict_one_vs_all(X_test, classes, W, b)
