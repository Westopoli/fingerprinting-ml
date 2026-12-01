"""Clean and scale data before training. See preprocess.md."""

import numpy as np


def iqr_fences(values):
    """Decision B2 (deck 03 slide 13): values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] are outliers."""
    q1 = np.percentile(values, 25)   # the value 25% of the way up
    q3 = np.percentile(values, 75)   # the value 75% of the way up
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    return low, high


def iqr_keep_mask(lengths, sites):
    """True for each trace whose length is inside its own website's IQR fences.

    Fences are computed per site, so naturally small websites are not thrown out.
    Pass training traces only: the test set is never cleaned.
    """
    lengths = np.asarray(lengths)
    sites = np.asarray(sites)
    keep = np.ones(len(lengths), dtype=bool)   # start with "keep every trace"
    for site in np.unique(sites):
        in_site = sites == site                # True for the traces of this website
        site_lengths = lengths[in_site]
        low, high = iqr_fences(site_lengths)
        not_too_short = site_lengths >= low
        not_too_long = site_lengths <= high
        keep[in_site] = not_too_short & not_too_long
    return keep


def zscore_fit(X_train):
    """Decision C1 (deck 09 slides 40-41): learn each feature's mean and standard deviation from training data."""
    mean = X_train.mean(axis=0)   # one mean per column (feature)
    std = X_train.std(axis=0)     # one standard deviation per column
    # a feature that never changes becomes all zeros instead of dividing by zero
    never_changes = std == 0
    std[never_changes] = 1.0
    return mean, std


def zscore_apply(X, mean, std):
    """x' = (x - mean) / std, always with the training mean and std (deck 09 slide 40)."""
    centered = X - mean
    return centered / std


def correlation_matrix(X):
    """Decision D1 (deck 03 slides 31-33): Pearson r between every pair of features.

    Slide 33's recipe: standardize each feature, then take the dot product (divided by n).
    Entry [i, j] is r for features i and j, from -1 to +1.
    """
    mean, std = zscore_fit(X)
    Z = zscore_apply(X, mean, std)   # every feature standardized
    # entry [i, j] = feature i times feature j, value by value, added up over all rows
    products = Z.T @ Z
    return products / len(X)


def pair_strength(pair):
    """|r| of one (feature a, feature b, r) pair: how strongly the two features move together."""
    r = pair[2]
    return abs(r)


def most_correlated_pairs(X, names, top=10):
    """The feature pairs with the largest |r|, strongest first: the candidates D1 may drop."""
    r = correlation_matrix(X)

    # every pair of two different features, each pair listed once
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pair = (names[i], names[j], r[i, j])
            pairs.append(pair)

    # sort by |r|, largest first
    strongest_first = sorted(pairs, key=pair_strength, reverse=True)
    return strongest_first[:top]   # only the first `top` pairs


def features_to_drop(X, names, threshold):
    """D1: for every pair of features with |r| above the threshold, name the second one for dropping.

    Pairs are handled strongest first. A pair is skipped if one of its two features is already
    on the drop list, so one feature of every near-duplicate pair always stays.
    """
    more_than_all_pairs = len(names) ** 2   # a "top" big enough to get every pair back
    all_pairs = most_correlated_pairs(X, names, top=more_than_all_pairs)
    drop = []
    for a, b, r in all_pairs:
        is_near_duplicate = abs(r) > threshold
        already_handled = a in drop or b in drop
        if is_near_duplicate and not already_handled:
            drop.append(b)
    return drop
