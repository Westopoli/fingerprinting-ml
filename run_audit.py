"""What is inside the public defended files? (essay Sections 3.1, 4.2 and 4.4)

Recomputes the audit counts that the essay reports:
  1. what the undefended zip holds (websites, visits per website, open-world visits)
  2. how many defended files are the same recording as their undefended file, and how many are
     "copied" files that hold another website's visit
  3. for every copied file: which visit is inside it, and is the file byte-for-byte identical to
     that visit's own defended file?
  4. on the 2,000 test visits: what the aware kNN attacker predicts for the copied files

Run it after run.py (it reads the chosen k and p from results/numbers.json). Takes under a
minute. Results are saved to results/audit.json.
"""
import json
import re
import time
import zipfile

import numpy as np

from wf.evaluate import clean_and_scale, split_rows
from wf.features import feature_matrix
from wf.knn import knn_predict
from wf.load import UNDEFENDED_ZIP, is_true_pair, load_traces


def count_zip_contents():
    """Count the files in the undefended zip by kind of name."""
    visits_per_website = {}
    open_world_visits = 0
    with zipfile.ZipFile(UNDEFENDED_ZIP) as zf:
        for name in zf.namelist():
            base = name.split("/")[-1]
            if re.fullmatch(r"\d+-\d+\.cell", base):       # <website>-<visit>.cell
                website = base.split("-")[0]
                if website not in visits_per_website:
                    visits_per_website[website] = 0
                visits_per_website[website] += 1
            elif re.fullmatch(r"\d+\.cell", base):          # <number>.cell
                open_world_visits += 1
    counts = list(visits_per_website.values())
    return {
        "websites": len(counts),
        "website_visits": sum(counts),
        "fewest_visits_per_website": min(counts),
        "most_visits_per_website": max(counts),
        "open_world_visits": open_world_visits,
    }


def find_visit_inside(row, defended_times, undefended_times, rows_ending_at):
    """Which undefended visit (other than `row`) has all of its timestamps in this defended file?

    A padded visit ends at the same moment as the original, so the visits that end at the same
    time are tried first. If none of them fits, every visit is tried. Returns a row number or None.
    """
    in_file = set(defended_times[row].tolist())
    end_time = float(defended_times[row][-1])

    first_choices = rows_ending_at.get(end_time, [])
    for candidate in first_choices:
        if candidate != row and set(undefended_times[candidate].tolist()) <= in_file:
            return candidate
    for candidate in range(len(undefended_times)):
        if candidate != row and set(undefended_times[candidate].tolist()) <= in_file:
            return candidate
    return None


def main():
    start = time.time()
    results = {"undefended_zip": count_zip_contents()}
    print("Undefended zip:", results["undefended_zip"])

    traces = load_traces()
    keys = sorted(traces["undefended"])     # same row order as feature_matrix()
    sites = np.array([key[0] for key in keys])

    undefended_times = []
    defended_times = []
    defended_contents = []    # the exact bytes of each defended file's times and directions
    same_recording = []
    cell_counts = []
    for key in keys:
        times, directions = traces["undefended"][key]
        times_defended, directions_defended = traces["defended"][key]
        undefended_times.append(np.asarray(times))
        defended_times.append(np.asarray(times_defended))
        content = np.asarray(times_defended).tobytes() + np.asarray(directions_defended).tobytes()
        defended_contents.append(content)
        same_recording.append(is_true_pair(times, times_defended))
        cell_counts.append(len(directions))
    same_recording = np.array(same_recording)
    copied_rows = np.flatnonzero(~same_recording)

    # For the copied files: how much of their own undefended recording is in the defended file?
    largest_share = 0.0
    for row in copied_rows:
        found = np.isin(undefended_times[row], defended_times[row])
        share = float(found.mean())
        if share > largest_share:
            largest_share = share

    # Which defended files are byte-for-byte identical to another defended file?
    rows_with_content = {}
    for row in range(len(keys)):
        content = defended_contents[row]
        if content not in rows_with_content:
            rows_with_content[content] = []
        rows_with_content[content].append(row)
    files_with_identical_copy = 0
    for rows in rows_with_content.values():
        if len(rows) > 1:
            files_with_identical_copy += len(rows)

    # Which visit is inside each copied file?
    rows_ending_at = {}
    for row in range(len(keys)):
        end_time = float(undefended_times[row][-1])
        if end_time not in rows_ending_at:
            rows_ending_at[end_time] = []
        rows_ending_at[end_time].append(row)

    visit_inside = {}             # copied row -> row of the visit that is inside the file
    from_different_website = 0
    identical_to_that_visits_file = 0
    for row in copied_rows:
        inside = find_visit_inside(row, defended_times, undefended_times, rows_ending_at)
        if inside is None:
            continue
        visit_inside[int(row)] = inside
        if sites[inside] != sites[row]:
            from_different_website += 1
        if defended_contents[inside] == defended_contents[row]:
            identical_to_that_visits_file += 1

    results["files"] = {
        "visits_used": len(keys),
        "fewest_cells": int(min(cell_counts)),
        "most_cells": int(max(cell_counts)),
        "same_recording_files": int(same_recording.sum()),
        "copied_files": len(copied_rows),
        "largest_share_of_own_timestamps_in_a_copied_file": largest_share,
        "copied_files_with_the_visit_inside_found": len(visit_inside),
        "visit_inside_is_from_a_different_website": from_different_website,
        "copied_file_identical_to_that_visits_defended_file": identical_to_that_visits_file,
        "copied_files_not_identical": len(copied_rows) - identical_to_that_visits_file,
        "files_with_an_identical_copy": files_with_identical_copy,
    }
    for name, value in results["files"].items():
        print(f"  {name}: {value}")

    # The test visits: what does the aware kNN attacker say about the copied files?
    with open("results/numbers.json") as file:
        numbers = json.load(file)
    k = numbers["knn_best_defended"]["k"]
    p = numbers["knn_best_defended"]["p"]

    X_defended, _, _, names = feature_matrix(traces["defended"])
    lengths = X_defended[:, names.index("total_cells")]
    train, test = split_rows(sites)
    X_train, y_train, X_test = clean_and_scale(X_defended[train], sites[train], lengths[train], X_defended[test])
    guesses = knn_predict(X_train, y_train, X_test, k=k, p=p)

    training_rows = set(train.tolist())
    counts = {
        "test_visits": len(test),
        "correct": 0,
        "same_recording_test_files": 0,
        "same_recording_correct": 0,
        "copied_test_files": 0,
        "copied_correct_by_file_name": 0,
        "copied_guess_is_website_of_visit_inside": 0,
        "copied_with_an_identical_copy": 0,
        "copied_with_identical_copy_in_training": 0,
    }
    for position in range(len(test)):
        row = int(test[position])
        guess = guesses[position]
        guessed_file_name = guess == sites[row]
        if guessed_file_name:
            counts["correct"] += 1
        if same_recording[row]:
            counts["same_recording_test_files"] += 1
            if guessed_file_name:
                counts["same_recording_correct"] += 1
            continue

        counts["copied_test_files"] += 1
        if guessed_file_name:
            counts["copied_correct_by_file_name"] += 1
        inside = visit_inside[row]
        if guess == sites[inside]:
            counts["copied_guess_is_website_of_visit_inside"] += 1

        other_rows = []
        for other in rows_with_content[defended_contents[row]]:
            if other != row:
                other_rows.append(other)
        if len(other_rows) > 0:
            counts["copied_with_an_identical_copy"] += 1
            copy_in_training = False
            for other in other_rows:
                if other in training_rows:
                    copy_in_training = True
            if copy_in_training:
                counts["copied_with_identical_copy_in_training"] += 1

    results["aware_knn_on_test_visits"] = {"k": k, "p": p}
    results["aware_knn_on_test_visits"].update(counts)
    print(f"Aware kNN (k={k}, p={p}) on the defended test visits:")
    for name, value in counts.items():
        print(f"  {name}: {value}")

    results["seconds"] = round(time.time() - start, 1)
    with open("results/audit.json", "w") as file:
        json.dump(results, file, indent=1)
    print(f"Saved to results/audit.json ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
