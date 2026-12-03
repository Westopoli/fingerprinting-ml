"""How many gradient steps does logistic regression need? (essay Section 4.3)

Uses the same data, split, folds, cleanup and gradient function as run.py. Two differences:
the folds run in separate processes at the same time, and each model is scored at several step
counts during one long training run (the model after 20,000 steps of a 160,000-step run is the
same model a 20,000-step run would produce).

It takes about 7 hours on an Apple M1 Pro (30 trainings of 160,000 steps). Results are saved to
results/convergence.json.
"""
import os

# One thread per process, so the 7 processes do not fight over the same cores
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wf.evaluate import clean_and_scale, fold_rows, split_rows
from wf.features import feature_matrix
from wf.load import load_traces
from wf.logreg import gradient, one_hot, predict_one_vs_all

CHECKPOINTS = [10000, 20000, 40000, 80000, 160000]   # step counts at which the model is scored
LAMBDAS = [0, 0.1, 1]                                # penalty strengths to compare
ALPHA = 1.0                                          # learning rate, same as run.py
PROCESSES = 7                                        # folds trained at the same time


def accuracy(guesses, answers):
    correct = guesses == answers
    return float(correct.mean())


def train_one_fold(job):
    """Train one fold for the longest step count, scoring it at every checkpoint."""
    lambda_, fold_number, X_fit, y_fit, X_validate, y_validate = job
    classes = np.unique(y_fit)
    Y = one_hot(y_fit, classes)
    w = np.zeros((X_fit.shape[1], len(classes)))
    b = np.zeros(len(classes))

    rows = []
    for step in range(1, CHECKPOINTS[-1] + 1):
        dj_db, dj_dw = gradient(X_fit, Y, w, b, lambda_)
        w = w - ALPHA * dj_dw
        b = b - ALPHA * dj_db
        if step in CHECKPOINTS:
            training_guesses = predict_one_vs_all(X_fit, classes, w, b)
            validation_guesses = predict_one_vs_all(X_validate, classes, w, b)
            row = {
                "lambda": lambda_,
                "fold": fold_number,
                "steps": step,
                "training": accuracy(training_guesses, y_fit),
                "validation": accuracy(validation_guesses, y_validate),
            }
            rows.append(row)
    return rows


def main():
    start = time.time()
    traces = load_traces()
    X, sites, instances, names = feature_matrix(traces["undefended"])
    lengths = X[:, names.index("total_cells")]
    train, test = split_rows(sites)          # the test rows are never used here
    folds = fold_rows(train, sites)

    # One job per (penalty, fold); each fold is cleaned and scaled exactly as in run.py
    jobs = []
    for lambda_ in LAMBDAS:
        for fold_number, (fit_rows, validate_rows) in enumerate(folds):
            X_fit, y_fit, X_validate = clean_and_scale(
                X[fit_rows], sites[fit_rows], lengths[fit_rows], X[validate_rows])
            y_validate = sites[validate_rows]
            jobs.append((lambda_, fold_number, X_fit, y_fit, X_validate, y_validate))

    all_rows = []
    with ProcessPoolExecutor(max_workers=PROCESSES) as pool:
        for rows in pool.map(train_one_fold, jobs):
            all_rows.extend(rows)

    # Average the 10 folds for each (penalty, step count)
    table = {}
    for lambda_ in LAMBDAS:
        for steps in CHECKPOINTS:
            matching = []
            for row in all_rows:
                if row["lambda"] == lambda_ and row["steps"] == steps:
                    matching.append(row)
            training = np.mean([row["training"] for row in matching])
            validation = np.mean([row["validation"] for row in matching])
            key = f"lambda={lambda_}, steps={steps}"
            table[key] = {"training": float(training), "validation": float(validation)}
            print(f"lambda={lambda_:<4} steps={steps:>6}: "
                  f"training {training:.1%}  validation {validation:.1%}", flush=True)

    print(f"done in {time.time() - start:.0f}s")
    with open("results/convergence.json", "w") as file:
        json.dump(table, file, indent=1)


if __name__ == "__main__":
    main()
