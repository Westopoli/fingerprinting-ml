"""k-nearest-neighbors classifier, written from the course slides. See knn.md."""

import numpy as np

BATCH = 100  # test rows handled at once, to keep the distance table small in memory


def minkowski_distances(A, B, p=2):
    """Distance from every row of A to every row of B (deck 06 slide 25).

    D(x, y) = (sum_i |x_i - y_i|^p)^(1/p); p=2 is Euclidean, p=1 is Manhattan.
    Returns a table with one row per row of A and one column per row of B.
    """
    # Line the rows up so that numpy pairs every row of A with every row of B.
    # (A plain loop over all pairs gives the same numbers but takes far too long.)
    A_rows = A[:, None, :]   # shape (rows of A, 1, features)
    B_rows = B[None, :, :]   # shape (1, rows of B, features)
    # |x_i - y_i| for every pair of rows and every feature i
    differences = np.abs(A_rows - B_rows)
    # |x_i - y_i|^p
    powered = differences ** p
    # add up over the features (axis 2), leaving one number per pair of rows
    sums = powered.sum(axis=2)
    # the 1/p power (for p=2: the square root)
    distances = sums ** (1 / p)
    return distances


def majority_vote(neighbor_labels):
    """Most common label among the neighbors (deck 06 slide 36).

    neighbor_labels is ordered closest first. A tie goes to whichever tied label has the
    closest neighbor (deck 06 slide 24: prefer closer neighbors).
    """
    # each different label, and how many neighbors have it
    labels, counts = np.unique(neighbor_labels, return_counts=True)
    most_votes = counts.max()
    has_most_votes = counts == most_votes   # True for the winner, or for every label in a tie
    tied = labels[has_most_votes]
    # walk the neighbors closest first; the first one whose label is a winner decides
    for label in neighbor_labels:
        if label in tied:
            return label


def nearest_labels(X_train, y_train, X_test, k=5, p=2):
    """For each test row, the labels of its k nearest training rows, closest first (deck 06 slide 25)."""
    labels = []
    for start in range(0, len(X_test), BATCH):
        batch = X_test[start:start + BATCH]   # the next 100 test rows
        distances = minkowski_distances(batch, X_train, p)
        # for each test row: the training row numbers sorted from closest to farthest
        closest_first = np.argsort(distances, axis=1)
        nearest = closest_first[:, :k]        # keep only the first k columns: the k closest
        batch_labels = y_train[nearest]       # look up the label of each of those training rows
        labels.extend(batch_labels)           # add this batch's rows to the list
    return np.array(labels)


def knn_predict(X_train, y_train, X_test, k=5, p=2):
    """Predict a label for each test row from its k nearest training rows (deck 06 slides 25-36)."""
    labels = nearest_labels(X_train, y_train, X_test, k, p)
    guesses = []
    for row in labels:
        guess = majority_vote(row)
        guesses.append(guess)
    return np.array(guesses)
