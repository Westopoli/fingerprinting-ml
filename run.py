"""Run the attacker pipeline from start to finish: data, features, model selection, final test numbers.

Writes charts to results/*.png and every number to results/numbers.json.
The defense experiments are in run_defense.py, which reads the settings chosen here.

Reading the print lines: inside an f-string, {x:>10} means "right-aligned in 10 characters",
{x:<10} means left-aligned, {x:.1%} means "as a percent with 1 decimal" and {x:,} adds
thousands commas. They only line the printed tables up; they do not change any number.
"""

import json
import platform
import time
from pathlib import Path

import numpy as np

from wf.evaluate import (accuracy, clean_and_scale, confusion_matrix, cross_validate, cross_validate_knn,
                         fold_rows, predict_with_model, split_rows)
from wf.features import feature_matrix, trace_features
from wf.load import is_true_pair, load_traces
from wf.plots import (plot_confusion_pair, plot_correlation, plot_knn_grid, plot_lambda_curve, plot_scaling,
                      plot_trace_lengths, plot_trace_strip)
from wf.preprocess import correlation_matrix, features_to_drop, most_correlated_pairs, zscore_apply, zscore_fit

EXAMPLE_TRACE = (0, 0)  # website 0, first visit: printed before/after the defense
RESULTS = Path(__file__).resolve().parent / "results"
SCALING_FEATURES = ["total_cells", "in_burst_max", "out_order_std", "total_time", "out_burst_mean",
                    "outgoing_fraction", "chunk_out_std"]
PRELIMINARY_K = 5                        # the presentation's kNN, fixed before any tuning
PRELIMINARY_P = 2

KS = [1, 3, 5, 7, 9, 11, 13, 15]         # kNN grid: number of neighbors (odd, to reduce ties)
PS = [1, 2]                              # kNN grid: 1 = Manhattan distance, 2 = Euclidean
DROP_THRESHOLDS = [0.95, 0.90]           # D1: drop one feature of each pair with |r| above this
LAMBDAS = [0, 0.01, 0.1, 1, 10]          # logistic regression grid: L2 penalty strength
ALPHA = 1.0                              # gradient descent step size (see logreg.md)
ITERATIONS = 10000                       # gradient descent step count (see logreg.md)

# Final test: (which traffic the attacker trains on, which traffic it is tested on)
#   normal -> normal; defended -> defended (main number: aware attacker); normal -> defended (unaware attacker)
TRAIN_TEST_COMBINATIONS = [("normal", "normal"), ("defended", "defended"), ("normal", "defended")]


def knn_grid(X, sites, lengths, folds):
    """Grid search (deck 012 slides 30-31): 10-fold cross-validation for every k and p, best validation wins.

    Returns the table rows, the scores arranged for plot_knn_grid(), and the best row.
    """
    table = []
    scores_by_p = {}
    best = {"validation": 0}
    print(f"  {'p':>2}{'k':>4}{'training':>10}{'validation':>12}")
    for p in PS:
        scores = cross_validate_knn(X, sites, lengths, folds, KS, p)
        training_scores = []
        validation_scores = []
        for k in KS:
            training_accuracy, validation_accuracy = scores[k]
            training_scores.append(training_accuracy)
            validation_scores.append(validation_accuracy)
            row = {"p": p, "k": k, "training": training_accuracy, "validation": validation_accuracy}
            table.append(row)
            print(f"  {p:>2}{k:>4}{training_accuracy:>10.1%}{validation_accuracy:>12.1%}")
            if validation_accuracy > best["validation"]:
                best = row
        scores_by_p[p] = (training_scores, validation_scores)
    best_k = best["k"]
    best_p = best["p"]
    best_validation = best["validation"]
    print(f"  Best: k={best_k}, p={best_p}, validation {best_validation:.1%}")
    return table, scores_by_p, best


def main():
    numbers = {}
    numbers["environment"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": platform.platform(),
    }
    run_start = time.time()

    # Step 1: load
    start = time.time()
    traces = load_traces()
    seconds = time.time() - start
    print(f"Loaded traces in {seconds:.1f}s")
    for name in ["undefended", "defended"]:
        group = traces[name]
        site_numbers = set()
        length_list = []
        for key in group:
            site, instance = key
            times, directions = group[key]
            site_numbers.add(site)
            length_list.append(len(directions))
        lengths = np.array(length_list)
        median_length = np.median(lengths)
        shortest = lengths.min()
        longest = lengths.max()
        line = f"  {name:>10}: {len(group):,} traces, {len(site_numbers)} sites, "
        line += f"cells per trace median {median_length:,.0f} (min {shortest:,}, max {longest:,})"
        print(line)

    # Step 2: features
    start = time.time()
    X_normal, sites, instances, names = feature_matrix(traces["undefended"])
    X_defended, defended_sites, defended_instances, defended_names = feature_matrix(traces["defended"])
    seconds = time.time() - start
    n_traces = X_normal.shape[0]
    n_features = X_normal.shape[1]
    line = f"\nExtracted features in {seconds:.1f}s: "
    line += f"{n_traces:,} traces x {n_features} features, for each of undefended/defended"
    print(line)

    example_site, example_visit = EXAMPLE_TRACE
    example_times, example_directions = traces["undefended"][EXAMPLE_TRACE]
    example_defended_times, example_defended_directions = traces["defended"][EXAMPLE_TRACE]
    before = trace_features(example_times, example_directions)
    after = trace_features(example_defended_times, example_defended_directions)
    print(f"\nExample: website {example_site}, visit {example_visit}")
    print(f"  {'feature':<18}{'undefended':>12}{'defended':>12}")
    for name in names:
        print(f"  {name:<18}{before[name]:>12.2f}{after[name]:>12.2f}")

    # Cleanup preview charts (C1, D1). Fitted on all undefended traces, for illustration only.
    mean, std = zscore_fit(X_normal)
    raw_std = X_normal.std(axis=0)   # one standard deviation per feature, before any fixing
    never_change = []
    for i in range(len(names)):
        if raw_std[i] == 0:
            never_change.append(names[i])
    print("\nFeatures that never change:", never_change)
    print("Most correlated feature pairs (D1 candidates):")
    top_pairs = most_correlated_pairs(X_normal, names, top=8)
    for a, b, r in top_pairs:
        print(f"  {a:>18} ~ {b:<18} r = {r:+.3f}")
    RESULTS.mkdir(exist_ok=True)
    cells_column = names.index("total_cells")
    lengths_normal = X_normal[:, cells_column]       # the total_cells column: one length per visit
    lengths_defended = X_defended[:, cells_column]
    plot_trace_strip(example_directions, example_defended_directions, RESULTS / "trace_strip.png")
    plot_trace_lengths(lengths_normal, sites, RESULTS / "trace_lengths.png")
    X_normal_scaled = zscore_apply(X_normal, mean, std)
    plot_scaling(X_normal, X_normal_scaled, names, SCALING_FEATURES, RESULTS / "scaling.png")
    r_table = correlation_matrix(X_normal)
    plot_correlation(r_table, names, RESULTS / "correlation.png")

    # Step 3: split. The 20% test rows are not used again until step 8
    # (except by the presentation's preliminary kNN just below, which was fixed before any tuning).
    train, test = split_rows(sites)
    folds = fold_rows(train, sites)
    true_pair_list = []
    for row in range(len(sites)):
        key = (sites[row], instances[row])
        undefended_times = traces["undefended"][key][0]   # [0] = the times, [1] = the directions
        defended_times = traces["defended"][key][0]
        true_pair_list.append(is_true_pair(undefended_times, defended_times))
    true_pair = np.array(true_pair_list)   # True for each visit whose defended file is the same recording
    in_true_test = true_pair[test]         # which of the 2,000 test visits are true pairs
    true_test = test[in_true_test]         # the row numbers of those test visits
    n_true_pairs = int(true_pair.sum())
    line = f"\nSplit: {len(train):,} training visits, {len(test):,} test visits (20 per website), "
    line += f"{len(folds)} folds inside the training visits"
    print(line)
    line = f"True pairs (defended file is the same recording): {n_true_pairs:,} of {len(sites):,}; "
    line += f"{len(true_test):,} of the test visits"
    print(line)
    numbers["data"] = {
        "visits": len(sites),
        "websites": len(np.unique(sites)),
        "features": len(names),
        "training_visits": len(train),
        "test_visits": len(test),
        "folds": len(folds),
        "true_pairs": n_true_pairs,
        "true_pairs_in_test": len(true_test),
    }

    # Preliminary result from the presentation: kNN with k=5, p=2, trained on undefended traffic only
    # normal test rows on top, defended test rows below: one kNN call guesses both
    both_test_tables = np.vstack([X_normal[test], X_defended[test]])
    X_train, y_train, X_test = clean_and_scale(X_normal[train], sites[train], lengths_normal[train],
                                               both_test_tables)
    preliminary_settings = {"k": PRELIMINARY_K, "p": PRELIMINARY_P}
    guesses = predict_with_model("knn", preliminary_settings, X_train, y_train, X_test)
    n_test = len(test)
    guesses_normal = guesses[:n_test]      # the first 2,000 guesses are for the normal test rows
    guesses_defended = guesses[n_test:]    # the rest are for the defended test rows
    numbers["preliminary_knn"] = {
        "k": PRELIMINARY_K,
        "p": PRELIMINARY_P,
        "undefended": accuracy(sites[test], guesses_normal),
        "defended": accuracy(sites[test], guesses_defended),
    }
    preliminary = numbers["preliminary_knn"]
    print(f"Preliminary kNN (k={PRELIMINARY_K}, p={PRELIMINARY_P}): {preliminary}")

    # Step 4: kNN grid search with 10-fold cross-validation, on undefended training visits
    start = time.time()
    print("\nkNN grid search, undefended training visits")
    grid_table, scores_by_p, knn_settings = knn_grid(X_normal, sites, lengths_normal, folds)
    numbers["knn_grid"] = grid_table
    numbers["knn_best"] = knn_settings     # a dictionary with the best "k" and "p" (and their scores)
    plot_knn_grid(KS, scores_by_p, RESULTS / "knn_grid.png")
    numbers["knn_grid_seconds"] = round(time.time() - start, 1)
    best_validation = knn_settings["validation"]

    # Step 5: pipeline checks at the best (k, p). Each cleanup step must earn its place:
    # it is switched off only if validation accuracy is higher without it.
    start = time.time()
    train_accuracy, without_outlier_removal = cross_validate(X_normal, sites, lengths_normal, folds,
                                                             "knn", knn_settings, remove_outliers=False)
    train_accuracy, without_scaling = cross_validate(X_normal, sites, lengths_normal, folds,
                                                     "knn", knn_settings, scale=False)
    remove_outliers = best_validation >= without_outlier_removal
    scale = best_validation >= without_scaling
    print(f"\nPipeline checks (validation accuracy; with every step on: {best_validation:.2%})")
    print(f"  without outlier removal (B2): {without_outlier_removal:.2%} -> keep it: {remove_outliers}")
    print(f"  without z-score (C1):         {without_scaling:.2%} -> keep it: {scale}")

    # D1: drop one feature of each near-duplicate pair, only if validation accuracy does not fall
    columns = list(range(len(names)))   # the feature columns in use: all of them to start with
    dropped = []
    drop_threshold = None
    drop_checks = []
    best_with_drop = best_validation
    for threshold in DROP_THRESHOLDS:
        drop = features_to_drop(X_normal[train], names, threshold)
        # the column numbers of the features that are not on the drop list
        kept = []
        for i in range(len(names)):
            if names[i] not in drop:
                kept.append(i)
        X_kept = X_normal[:, kept]      # every row, only the kept columns
        train_accuracy, validation_accuracy = cross_validate(X_kept, sites, lengths_normal, folds,
                                                             "knn", knn_settings)
        drop_checks.append({"threshold": threshold, "dropped": drop, "validation": validation_accuracy})
        drop_text = ", ".join(drop)
        print(f"  dropping |r| > {threshold}: {validation_accuracy:.2%}  ({len(drop)} features: {drop_text})")
        if validation_accuracy >= best_with_drop:
            best_with_drop = validation_accuracy
            columns = kept
            dropped = drop
            drop_threshold = threshold
    if dropped:
        print(f"  features dropped: {dropped}")
    else:
        print("  features dropped: none")
    numbers["pipeline_checks"] = {
        "all_steps_on": best_validation,
        "without_outlier_removal": without_outlier_removal,
        "without_zscore": without_scaling,
        "feature_drop": drop_checks,
    }
    numbers["pipeline"] = {
        "remove_outliers": bool(remove_outliers),
        "zscore": bool(scale),
        "drop_threshold": drop_threshold,
        "dropped_features": dropped,
    }
    numbers["pipeline_checks_seconds"] = round(time.time() - start, 1)

    # Step 6: logistic regression baseline, grid over the L2 penalty lambda (always z-scored, see logreg.md)
    start = time.time()
    numbers["logreg_grid"] = []
    best_validation = 0
    best_lambda = None
    grid_training = []      # training accuracy for each lambda, for the chart
    grid_validation = []    # validation accuracy for each lambda, for the chart
    X_normal_columns = X_normal[:, columns]   # every row, only the feature columns kept by step 5
    print(f"\nLogistic regression grid search (alpha={ALPHA}, {ITERATIONS} iterations)")
    print(f"  {'lambda':>6}{'training':>10}{'validation':>12}")
    for lambda_ in LAMBDAS:
        settings = {"lambda": lambda_, "alpha": ALPHA, "iterations": ITERATIONS}
        train_accuracy, validation_accuracy = cross_validate(X_normal_columns, sites, lengths_normal, folds,
                                                             "logreg", settings, remove_outliers)
        row = {"lambda": lambda_, "training": train_accuracy, "validation": validation_accuracy}
        numbers["logreg_grid"].append(row)
        grid_training.append(train_accuracy)
        grid_validation.append(validation_accuracy)
        print(f"  {lambda_:>6}{train_accuracy:>10.1%}{validation_accuracy:>12.1%}")
        if validation_accuracy > best_validation:
            best_validation = validation_accuracy
            best_lambda = lambda_
    plot_lambda_curve(LAMBDAS, grid_training, grid_validation, RESULTS / "logreg_lambda.png")
    logreg_settings = {
        "lambda": best_lambda,
        "alpha": ALPHA,
        "iterations": ITERATIONS,
        "validation": best_validation,
    }
    numbers["logreg_best"] = logreg_settings
    numbers["logreg_grid_seconds"] = round(time.time() - start, 1)
    seconds = time.time() - start
    print(f"Best: lambda={best_lambda}, validation {best_validation:.1%} ({seconds:.0f}s)")

    # Step 7: the attacker who knows about the defense trains on defended visits, so its k and p are
    # chosen again on defended training visits. The cleanup steps and lambda are reused from above.
    start = time.time()
    print("\nkNN grid search, public defended training visits")
    X_defended_columns = X_defended[:, columns]   # every row, only the feature columns kept by step 5
    grid_table, scores_by_p, knn_settings_defended = knn_grid(X_defended_columns, sites, lengths_defended, folds)
    numbers["knn_grid_defended"] = grid_table
    numbers["knn_best_defended"] = knn_settings_defended
    plot_knn_grid(KS, scores_by_p, RESULTS / "knn_grid_defended.png")
    numbers["knn_grid_defended_seconds"] = round(time.time() - start, 1)

    # Step 8: final numbers. Each model is refitted on all training visits; the test visits are used here only.
    start = time.time()
    numbers["final"] = {}
    test_guesses = {}
    print("\nFinal test accuracy (random guessing: 1%)")
    print(f"  {'model':<8}{'train on':<12}{'test on':<12}{'all test':>10}{'true pairs':>12}")
    for model_name in ["knn", "logreg"]:
        numbers["final"][model_name] = {}
        for train_on, test_on in TRAIN_TEST_COMBINATIONS:
            # the table the model is fitted on
            if train_on == "normal":
                X_fit = X_normal
                lengths_fit = lengths_normal
            else:
                X_fit = X_defended
                lengths_fit = lengths_defended
            # the table the model is scored on
            if test_on == "normal":
                X_score = X_normal
            else:
                X_score = X_defended
            # the model's settings; logistic regression is always z-scored (see logreg.md)
            if model_name == "logreg":
                settings = logreg_settings
                use_scaling = True
            elif train_on == "normal":
                settings = knn_settings
                use_scaling = scale
            else:
                settings = knn_settings_defended
                use_scaling = scale

            fit_rows = X_fit[train]                  # the training visits ...
            fit_table = fit_rows[:, columns]         # ... and only the kept feature columns
            score_rows = X_score[test]               # the test visits ...
            score_table = score_rows[:, columns]     # ... and only the kept feature columns
            X_train, y_train, X_test = clean_and_scale(fit_table, sites[train], lengths_fit[train],
                                                       score_table, remove_outliers, use_scaling)
            guesses = predict_with_model(model_name, settings, X_train, y_train, X_test)

            true_pair_sites = sites[test][in_true_test]      # true websites of the true-pair test visits
            true_pair_guesses = guesses[in_true_test]        # the guesses for those same visits
            result = {
                "all_test_visits": accuracy(sites[test], guesses),
                "true_pair_test_visits": accuracy(true_pair_sites, true_pair_guesses),
            }
            combination_name = f"train_{train_on}_test_{test_on}"
            numbers["final"][model_name][combination_name] = result
            test_guesses[model_name + "_" + combination_name] = guesses
            all_accuracy = result["all_test_visits"]
            true_pair_accuracy = result["true_pair_test_visits"]
            line = f"  {model_name:<8}{train_on:<12}{test_on:<12}"
            line += f"{all_accuracy:>10.1%}{true_pair_accuracy:>12.1%}"
            print(line)

    # before/after confusion matrices for the kNN trained on normal visits (the unaware attacker)
    confusion_before = confusion_matrix(sites[test], test_guesses["knn_train_normal_test_normal"], 100)
    confusion_after = confusion_matrix(sites[test], test_guesses["knn_train_normal_test_defended"], 100)
    accuracy_before = numbers["final"]["knn"]["train_normal_test_normal"]["all_test_visits"]
    accuracy_after = numbers["final"]["knn"]["train_normal_test_defended"]["all_test_visits"]
    plot_confusion_pair(confusion_before, confusion_after, accuracy_before, accuracy_after,
                        RESULTS / "confusion.png")
    numbers["final_seconds"] = round(time.time() - start, 1)
    numbers["total_seconds"] = round(time.time() - run_start, 1)

    with open(RESULTS / "numbers.json", "w") as f:
        json.dump(numbers, f, indent=2)
    seconds = time.time() - run_start
    print(f"\nCharts and numbers.json saved to {RESULTS}/ (total {seconds:.0f}s)")


if __name__ == "__main__":
    main()
