"""Defense experiments: check the public defended files, build our own molded datasets, attack all of them.

Run run.py first: this script reads the tuned attacker settings from results/numbers.json and
adds its own results to that file under "defense". Explanations are in wf/defense.md.

The four datasets (same 10,000 visits, same rows):
  N  = normal (undefended)                P  = public defended files
  M1 = our one-way molding (public rule)  M2 = our two-way molding with fake bursts (paper rule)

M1 and M2 are built twice, once for each way of choosing partners:
  "random"       = every visit paired with a random visit of another website (pair_random)
  "similar_size" = websites of similar typical size paired up (pair_websites_by_size)

The f-string codes in the print lines ({x:>8.1%} and so on) are explained at the top of run.py.
"""

import json
import time
from pathlib import Path

import numpy as np

from wf.defense import (find_decoys, from_bursts, mold_one_way, mold_two_way, overhead, pair_random,
                        pair_websites_by_size, spread_times, to_bursts)
from run import knn_grid
from wf.evaluate import accuracy, clean_and_scale, fold_rows, predict_with_model, split_rows
from wf.features import feature_matrix
from wf.load import is_true_pair, load_traces

RESULTS = Path(__file__).resolve().parent / "results"
DECOY_SEARCH_SAMPLE = 300  # true pairs used for the decoy search (a spot check, not all 7,142)
SEED = 0
PAIRINGS = ["random", "similar_size"]

# The names of the 20 opening-cell features: first_1, first_2, ..., first_20
OPENING_FEATURES = []
for i in range(1, 21):
    OPENING_FEATURES.append(f"first_{i}")

# The five feature groups of features.md, plus burst count on its own
GROUPS = {
    "general": ["total_cells", "outgoing_cells", "incoming_cells", "outgoing_fraction", "total_time"],
    "ordering": ["out_order_mean", "out_order_std", "in_order_mean", "in_order_std"],
    "concentration": ["chunk_out_mean", "chunk_out_std", "chunk_out_median", "chunk_out_max"],
    "bursts": ["out_burst_count", "out_burst_mean", "out_burst_max", "in_burst_mean", "in_burst_max"],
    "opening": OPENING_FEATURES,
    "burst_count_only": ["out_burst_count"],
}


def test_accuracy(table, columns, model, settings, sites, cells_column, pipeline):
    """Train on the training rows of one dataset and score its test rows, using only the given columns.

    table is the dataset's feature table. model and settings are explained in
    predict_with_model() (wf/evaluate.py). pipeline holds the cleanup choices made by run.py.
    """
    train, test = split_rows(sites)   # the same rows as run.py, every time (fixed seed)
    lengths = table[:, cells_column]  # the total_cells column: one length per visit
    if model == "logreg":
        use_scaling = True            # logistic regression is always z-scored (see logreg.md)
    else:
        use_scaling = pipeline["zscore"]
    train_rows = table[train]                 # the training visits ...
    train_table = train_rows[:, columns]      # ... and only the wanted feature columns
    test_rows = table[test]                   # the test visits ...
    test_table = test_rows[:, columns]        # ... and only the wanted feature columns
    X_train, y_train, X_test = clean_and_scale(train_table, sites[train], lengths[train], test_table,
                                               pipeline["remove_outliers"], use_scaling)
    guesses = predict_with_model(model, settings, X_train, y_train, X_test)
    return accuracy(sites[test], guesses)


def attack_dataset(table, normal_table, knn_settings, logreg_settings, columns, columns_no_time,
                   sites, cells_column, pipeline):
    """Bandwidth overhead of one dataset, and the aware attacker's test accuracy on it.

    Every accuracy is measured twice: with all features, and without total_time (see defense.md).
    """
    real_cells = normal_table[:, cells_column].sum()   # all cells of the normal visits
    defended_cells = table[:, cells_column].sum()      # all cells of this dataset's visits
    row = {
        "overhead": overhead(real_cells, defended_cells),
        "knn": test_accuracy(table, columns, "knn", knn_settings, sites, cells_column, pipeline),
        "logreg": test_accuracy(table, columns, "logreg", logreg_settings, sites, cells_column, pipeline),
        "knn_without_total_time": test_accuracy(table, columns_no_time, "knn", knn_settings,
                                                sites, cells_column, pipeline),
        "logreg_without_total_time": test_accuracy(table, columns_no_time, "logreg", logreg_settings,
                                                   sites, cells_column, pipeline),
    }
    return row


def print_dataset_row(name, row, knn_settings):
    """Print one line of the dataset table."""
    k = knn_settings["k"]
    p = knn_settings["p"]
    line = f"  {name:<5}{row['overhead']:>9.1%}{k:>4}{p:>3}"
    line += f"{row['knn']:>8.1%}{row['logreg']:>8.1%}"
    line += f"{row['knn_without_total_time']:>13.1%}{row['logreg_without_total_time']:>16.1%}"
    print(line)


def main():
    run_start = time.time()
    with open(RESULTS / "numbers.json") as f:
        numbers = json.load(f)
    logreg_settings = numbers["logreg_best"]   # "lambda", "alpha" and "iterations" chosen by run.py
    pipeline = numbers["pipeline"]             # the cleanup choices made by run.py
    dropped = pipeline["dropped_features"]
    lambda_ = logreg_settings["lambda"]
    results = {}

    # Step 1: every visit as a list of burst sizes
    traces = load_traces()
    keys = sorted(traces["undefended"])  # same row order as feature_matrix()
    site_list = []
    normal_bursts = []
    public_bursts = []
    true_pair_list = []
    for key in keys:
        site, instance = key
        normal_times, normal_directions = traces["undefended"][key]
        public_times, public_directions = traces["defended"][key]
        site_list.append(site)
        normal_bursts.append(to_bursts(normal_directions))   # to_bursts() stops with an error
        public_bursts.append(to_bursts(public_directions))   # if a trace starts incoming
        true_pair_list.append(is_true_pair(normal_times, public_times))
    sites = np.array(site_list)
    true_pair = np.array(true_pair_list)     # True for each visit whose public file is the same recording
    true_rows = np.flatnonzero(true_pair)    # the row numbers of those visits
    print(f"{len(keys):,} visits, all start with an outgoing cell; {len(true_rows):,} true pairs")

    # Step 2: on every true pair, does the public file keep the burst count and only ever pad?
    same_burst_count = 0
    never_smaller = 0
    padded_bursts = 0
    all_bursts = 0
    for row in true_rows:
        normal = normal_bursts[row]
        public = public_bursts[row]
        if len(public) == len(normal):
            same_burst_count += 1
            same_or_bigger = public >= normal    # one True/False per burst
            if same_or_bigger.all():
                never_smaller += 1
            got_padding = public > normal        # one True/False per burst
            padded_bursts += int(got_padding.sum())
            all_bursts += len(normal)
    share_padded = padded_bursts / all_bursts
    line = f"\nPublic files, {len(true_rows):,} true pairs: burst count unchanged in {same_burst_count:,}; "
    line += f"every burst the same or bigger in {never_smaller:,}; {share_padded:.1%} of bursts padded"
    print(line)
    results["public_check_all_true_pairs"] = {
        "true_pairs": len(true_rows),
        "burst_count_unchanged": same_burst_count,
        "every_burst_same_or_bigger": never_smaller,
        "share_of_bursts_padded": share_padded,
    }

    # Step 3: for a sample of true pairs, search the normal visits for the decoy that explains the public file
    start = time.time()
    rng = np.random.default_rng(SEED)
    sample = rng.choice(true_rows, DECOY_SEARCH_SAMPLE, replace=False)   # 300 different true-pair rows
    not_padded = 0
    found = 0
    one_match_only = 0
    different_website = 0
    symmetric = 0
    symmetric_on_shared = 0
    for row in sample:
        page = normal_bursts[row]
        target = public_bursts[row]
        if np.array_equal(page, target):
            not_padded += 1  # nothing was added, so there is no decoy to look for
            continue
        matches = find_decoys(page, target, normal_bursts)
        if len(matches) == 0:
            continue
        found += 1
        if len(matches) == 1:
            one_match_only += 1
        decoy = matches[0]
        if sites[decoy] != sites[row]:
            different_website += 1
        # symmetric = the decoy's own public file was molded into the same burst list
        decoy_public = public_bursts[decoy]
        if np.array_equal(decoy_public, target):
            symmetric += 1
        shared = min(len(decoy_public), len(target))   # how many burst positions both lists have
        decoy_public_part = decoy_public[:shared]      # the first `shared` bursts of each list
        target_part = target[:shared]
        if np.array_equal(decoy_public_part, target_part):
            symmetric_on_shared += 1
    seconds = time.time() - start
    line = f"Decoy search on {len(sample)} true pairs ({seconds:.0f}s): {not_padded} had no padding; "
    line += f"decoy found for {found} ({one_match_only} with exactly one candidate); "
    line += f"{different_website} from a different website; "
    line += f"decoy's own public file is the same list in {symmetric} "
    line += f"(same on the bursts both have: {symmetric_on_shared})"
    print(line)
    results["public_check_decoy_search"] = {
        "sampled_true_pairs": len(sample),
        "not_padded": not_padded,
        "decoy_found": found,
        "exactly_one_candidate": one_match_only,
        "decoy_from_different_website": different_website,
        "decoy_public_file_is_same_list": symmetric,
        "decoy_public_file_same_on_shared_bursts": symmetric_on_shared,
    }

    # Step 4: features of the two datasets that do not depend on a pairing: N (normal) and P (public)
    X_normal, sites_again, instances, names = feature_matrix(traces["undefended"])
    X_public, sites_again, instances, names = feature_matrix(traces["defended"])
    train, test = split_rows(sites)  # the same rows as run.py
    cells_column = names.index("total_cells")
    total_cells = X_normal[:, cells_column]   # the total_cells column: number of cells of each normal visit
    # the feature columns the attacker uses: everything run.py did not drop
    columns = []
    for i in range(len(names)):
        if names[i] not in dropped:
            columns.append(i)
    # the same columns without total_time (the invented timestamps leak, see defense.md)
    columns_no_time = []
    for i in columns:
        if names[i] != "total_time":
            columns_no_time.append(i)

    # Aware attacker (trained and tested on the same kind of traffic) on N and P.
    # Their kNN settings were tuned in run.py.
    knn_settings_normal = numbers["knn_best"]
    knn_settings_public = numbers["knn_best_defended"]
    results["knn_settings"] = {"N": knn_settings_normal, "P": knn_settings_public}
    row_normal = attack_dataset(X_normal, X_normal, knn_settings_normal, logreg_settings, columns,
                                columns_no_time, sites, cells_column, pipeline)
    row_public = attack_dataset(X_public, X_normal, knn_settings_public, logreg_settings, columns,
                                columns_no_time, sites, cells_column, pipeline)
    results["datasets"] = {"N": row_normal, "P": row_public}
    normal_cells_true_pairs = X_normal[true_pair, cells_column].sum()   # cells of the true-pair visits only
    public_cells_true_pairs = X_public[true_pair, cells_column].sum()
    public_overhead_true_pairs = overhead(normal_cells_true_pairs, public_cells_true_pairs)
    results["public_overhead_true_pairs_only"] = public_overhead_true_pairs

    # Which feature groups still give the website away? kNN on one group at a time, for N and P
    # (each dataset's own k and p from above; not tuned again per group).
    results["feature_groups_knn"] = {}
    for group in GROUPS:
        group_columns = []
        for member in GROUPS[group]:
            group_columns.append(names.index(member))
        score_normal = test_accuracy(X_normal, group_columns, "knn", knn_settings_normal,
                                     sites, cells_column, pipeline)
        score_public = test_accuracy(X_public, group_columns, "knn", knn_settings_public,
                                     sites, cells_column, pipeline)
        results["feature_groups_knn"][group] = {"N": score_normal, "P": score_public}

    # Step 5: our own molding, once for each way of pairing the visits. M1 and M2 use the same pairs.
    results["pairings"] = {}
    for pairing_name in PAIRINGS:
        print(f"\n===== Pairing: {pairing_name} =====")
        if pairing_name == "random":
            partner = pair_random(sites, SEED)
            method = "pair_random"
            seed = SEED
        else:
            partner = pair_websites_by_size(sites, total_cells)
            method = "pair_websites_by_size"
            seed = None   # no randomness in this pairing
        pairing_results = {"method": method, "seed": seed}

        # 5a: mold every visit with its partner as the decoy, both ways
        molded_one_way = {}
        molded_two_way = {}
        identical_pairs = 0
        for row in range(len(keys)):
            key = keys[row]
            times = traces["undefended"][key][0]   # [0] = the times of the real visit
            page = normal_bursts[row]
            decoy = normal_bursts[partner[row]]
            one_way = mold_one_way(page, decoy)
            two_way = mold_two_way(page, decoy)
            # simulation: timestamps are invented, spread evenly over the real visit's duration (defense.md)
            first_time = times[0]
            last_time = times[-1]
            one_way_times = spread_times(first_time, last_time, one_way.sum())
            two_way_times = spread_times(first_time, last_time, two_way.sum())
            molded_one_way[key] = (one_way_times, from_bursts(one_way))
            molded_two_way[key] = (two_way_times, from_bursts(two_way))
            # check: the partner, molded with this visit as its decoy, must become the same burst list
            partner_two_way = mold_two_way(decoy, page)
            if np.array_equal(two_way, partner_two_way):
                identical_pairs += 1
        line = f"Molded {len(keys):,} visits both ways; two-way partners have identical burst lists in "
        line += f"{identical_pairs:,} of {len(keys):,}"
        print(line)
        pairing_results["two_way_partners_identical"] = identical_pairs

        # 5b: features of the two molded datasets
        X_one_way, sites_again, instances, names_again = feature_matrix(molded_one_way)
        X_two_way, sites_again, instances, names_again = feature_matrix(molded_two_way)

        # 5c: kNN settings. N and P were tuned in run.py; M1 and M2 get the same grid search here,
        # on their own training visits, so every dataset faces an attacker tuned for it.
        pairing_results["knn_settings"] = {}
        pairing_results["datasets"] = {}
        for name in ["M1", "M2"]:
            if name == "M1":
                table = X_one_way
            else:
                table = X_two_way
            print(f"\nkNN grid search, {name} training visits ({pairing_name} pairing)")
            table_columns = table[:, columns]        # every row, only the attacker's feature columns
            table_lengths = table[:, cells_column]   # the total_cells column
            folds = fold_rows(train, sites)
            grid_table, scores_by_p, knn_settings = knn_grid(table_columns, sites, table_lengths, folds)
            pairing_results[f"knn_grid_{name}"] = grid_table
            pairing_results["knn_settings"][name] = knn_settings
            # 5d: bandwidth overhead and the aware attacker on this dataset
            pairing_results["datasets"][name] = attack_dataset(table, X_normal, knn_settings, logreg_settings,
                                                               columns, columns_no_time, sites, cells_column,
                                                               pipeline)
        knn_settings_one_way = pairing_results["knn_settings"]["M1"]
        knn_settings_two_way = pairing_results["knn_settings"]["M2"]

        line = f"\nAware attacker (kNN tuned per dataset; logistic regression lambda={lambda_}) "
        line += f"and bandwidth overhead, {pairing_name} pairing"
        print(line)
        header = f"  {'data':<5}{'overhead':>9}{'k':>4}{'p':>3}{'kNN':>8}{'logreg':>8}"
        header += f"{'kNN no time':>13}{'logreg no time':>16}"
        print(header)
        print_dataset_row("N", row_normal, knn_settings_normal)
        print_dataset_row("P", row_public, knn_settings_public)
        print_dataset_row("M1", pairing_results["datasets"]["M1"], knn_settings_one_way)
        print_dataset_row("M2", pairing_results["datasets"]["M2"], knn_settings_two_way)
        print(f"  P overhead on true pairs only: {public_overhead_true_pairs:.1%}")

        # 5e: kNN on one feature group at a time (N and P columns were computed in step 4)
        pairing_results["feature_groups_knn"] = {}
        print(f"\nkNN accuracy using one feature group at a time, {pairing_name} pairing")
        print(f"  {'group':<18}{'N':>8}{'P':>8}{'M1':>8}{'M2':>8}")
        for group in GROUPS:
            group_columns = []
            for member in GROUPS[group]:
                group_columns.append(names.index(member))
            score_one_way = test_accuracy(X_one_way, group_columns, "knn", knn_settings_one_way,
                                          sites, cells_column, pipeline)
            score_two_way = test_accuracy(X_two_way, group_columns, "knn", knn_settings_two_way,
                                          sites, cells_column, pipeline)
            pairing_results["feature_groups_knn"][group] = {"M1": score_one_way, "M2": score_two_way}
            score_normal = results["feature_groups_knn"][group]["N"]
            score_public = results["feature_groups_knn"][group]["P"]
            line = f"  {group:<18}{score_normal:>8.1%}{score_public:>8.1%}"
            line += f"{score_one_way:>8.1%}{score_two_way:>8.1%}"
            print(line)

        results["pairings"][pairing_name] = pairing_results

    results["seconds"] = round(time.time() - run_start, 1)
    numbers["defense"] = results
    with open(RESULTS / "numbers.json", "w") as f:
        json.dump(numbers, f, indent=2)
    seconds = time.time() - run_start
    print(f"\nSaved to {RESULTS / 'numbers.json'} under \"defense\" (total {seconds:.0f}s)")


if __name__ == "__main__":
    main()
