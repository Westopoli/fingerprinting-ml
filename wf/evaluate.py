"""Splitting the data and scoring predictions. See evaluate.md."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from wf.knn import knn_predict, majority_vote, nearest_labels
from wf.logreg import logreg_predict
from wf.preprocess import iqr_keep_mask, zscore_apply, zscore_fit


def split_rows(sites, test_fraction=0.2, seed=0):
    """80/20 split of row numbers, with every website getting the same share of test rows.

    The undefended and defended feature tables have the same rows in the same order, so the
    same test row numbers pick the same visits from both.
    """
    rows = np.arange(len(sites))   # row numbers 0, 1, 2, ...
    # stratify=sites: every website gets the same share of test rows
    train_rows, test_rows = train_test_split(rows, test_size=test_fraction, stratify=sites, random_state=seed)
    train_rows = np.sort(train_rows)
    test_rows = np.sort(test_rows)
    return train_rows, test_rows


def fold_rows(train_rows, sites, n_folds=10, seed=0):
    """Cut the training rows into 10 folds (deck 012 slide 9), each website spread evenly (deck 07 slides 8-21).

    Returns a list of 10 (training part, validation part) pairs of row numbers. Every training
    row is in the validation part exactly once.
    """
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_sites = sites[train_rows]   # the website of each training row
    folds = []
    # the splitter hands back positions inside train_rows, not row numbers of the full table
    for train_positions, validation_positions in splitter.split(train_rows, train_sites):
        train_part = train_rows[train_positions]             # change positions into row numbers
        validation_part = train_rows[validation_positions]
        folds.append((train_part, validation_part))
    return folds


def clean_and_scale(X_train, y_train, lengths_train, X_other, remove_outliers=True, scale=True):
    """Fit the cleanup on the training rows only, then apply it (deck 09 slides 35 and 40).

    B2: drop training rows whose length is an outlier for their website. C1: z-score both
    tables with the training mean and std. X_other (validation or test rows) is never cleaned.
    Returns X_train, y_train, X_other.
    """
    if remove_outliers:
        keep = iqr_keep_mask(lengths_train, y_train)   # True for each training row that is not an outlier
        X_train = X_train[keep]
        y_train = y_train[keep]
    if scale:
        mean, std = zscore_fit(X_train)
        X_train = zscore_apply(X_train, mean, std)
        X_other = zscore_apply(X_other, mean, std)
    return X_train, y_train, X_other


def predict_with_model(model, settings, X_train, y_train, X_test):
    """Train the named model on the training rows and return its guess for every row of X_test.

    model is "knn" or "logreg". settings is a dictionary with that model's settings:
    "k" and "p" for kNN; "lambda", "alpha" and "iterations" for logistic regression.
    """
    if model == "knn":
        k = settings["k"]
        p = settings["p"]
        return knn_predict(X_train, y_train, X_test, k, p)
    else:
        lambda_ = settings["lambda"]
        alpha = settings["alpha"]
        iterations = settings["iterations"]
        return logreg_predict(X_train, y_train, X_test, lambda_, alpha, iterations)


def cross_validate(X, y, lengths, folds, model, settings, remove_outliers=True, scale=True):
    """10-fold cross-validation of one model setting (deck 012 slide 9).

    model and settings say which model to run: see predict_with_model().
    Returns (mean training accuracy, mean validation accuracy) over the folds.
    """
    train_scores = []
    validation_scores = []
    for train, validation in folds:
        X_train, y_train, X_validation = clean_and_scale(X[train], y[train], lengths[train], X[validation],
                                                         remove_outliers, scale)
        # training rows on top, validation rows below: one call guesses both,
        # so a model that needs training is only trained once
        both = np.vstack([X_train, X_validation])
        guesses = predict_with_model(model, settings, X_train, y_train, both)
        n_train = len(y_train)
        train_guesses = guesses[:n_train]         # the first n_train guesses are for the training rows
        validation_guesses = guesses[n_train:]    # the rest are for the validation rows
        train_scores.append(accuracy(y_train, train_guesses))
        validation_scores.append(accuracy(y[validation], validation_guesses))
    mean_train = float(np.mean(train_scores))
    mean_validation = float(np.mean(validation_scores))
    return mean_train, mean_validation


def cross_validate_knn(X, y, lengths, folds, ks, p):
    """The same as cross_validate() with kNN, for several k at once.

    Finding the neighbors is the slow part and does not depend on k. So each fold sorts the
    neighbors once, then votes with the closest 1, the closest 3, and so on.
    Returns {k: (mean training accuracy, mean validation accuracy)}.
    """
    # one empty list of fold scores for every k
    train_scores = {}
    validation_scores = {}
    for k in ks:
        train_scores[k] = []
        validation_scores[k] = []

    largest_k = max(ks)
    for train, validation in folds:
        X_train, y_train, X_validation = clean_and_scale(X[train], y[train], lengths[train], X[validation])
        both = np.vstack([X_train, X_validation])   # training rows on top, validation rows below
        # for every row, the labels of its largest_k nearest training rows, closest first
        labels = nearest_labels(X_train, y_train, both, largest_k, p)
        n_train = len(y_train)
        for k in ks:
            guess_list = []
            for row in labels:
                closest_k = row[:k]   # only the k closest neighbors vote
                guess_list.append(majority_vote(closest_k))
            guesses = np.array(guess_list)
            train_guesses = guesses[:n_train]         # the first n_train guesses are for the training rows
            validation_guesses = guesses[n_train:]    # the rest are for the validation rows
            train_scores[k].append(accuracy(y_train, train_guesses))
            validation_scores[k].append(accuracy(y[validation], validation_guesses))

    # average the fold scores for every k
    results = {}
    for k in ks:
        mean_train = float(np.mean(train_scores[k]))
        mean_validation = float(np.mean(validation_scores[k]))
        results[k] = (mean_train, mean_validation)
    return results


def accuracy(y_true, y_pred):
    """Fraction of predictions that are correct (deck 02 slide 30)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    is_correct = y_true == y_pred      # True for each correct guess
    return float(np.mean(is_correct))  # True counts as 1 and False as 0, so the mean is the fraction correct


def confusion_matrix(y_true, y_pred, n_classes):
    """Table counting predictions: row = true website, column = predicted website (deck 02 slides 31-33).

    Correct guesses land on the diagonal.
    """
    table = np.zeros((n_classes, n_classes), dtype=int)
    for i in range(len(y_true)):
        true_website = y_true[i]
        guessed_website = y_pred[i]
        table[true_website, guessed_website] += 1
    return table
