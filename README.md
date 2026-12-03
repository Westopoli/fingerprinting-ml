# Website Fingerprinting: testing the Walkie-Talkie defense

A class project for Introduction to Machine Learning. It trains two attackers (k-nearest neighbors
and a logistic regression baseline) to guess which website a Tor user visited from the pattern of
encrypted traffic, then measures how well the Walkie-Talkie defense (Wang & Goldberg, USENIX
Security 2017) stops them. It also rebuilds the defense's padding step two ways and compares them
with the paper's public defended dataset.

## What you need

- Python 3.11 or newer
- About 4 GB of free disk space and 8 GB of memory
- The two dataset files (not stored in this repository because of their size)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download these two files from Tao Wang's dataset page, <https://www.cs.sfu.ca/~taowang/wf/data/>,
and put them in the `data/` folder without unzipping:

- `walkiebatch.zip` (normal visits)
- `walkiebatch-defended.zip` (the same visits with the defense applied)

## How to run

```bash
python run.py           # tuning and final attacker results (about 75 minutes)
python run_defense.py   # my own padding, compared with the public files (about 25 minutes; run after run.py)
pytest                  # tests (a few seconds)
```

Optional: `python run_audit.py` recounts what the public defended files contain (under a minute;
results saved in `results/audit.json`).

Optional: `python run_decoy_search.py` looks for the decoy behind every public defended file
(about 3 minutes; results already saved in `results/decoy_search.json`).

Optional: `python run_convergence.py` checks how logistic regression improves with more gradient
steps (up to 160,000). It takes about 7 hours; its results are already saved in
`results/convergence.json`.

The first run reads the zip files and saves a cache in `cache/` (about 1 minute, 900 MB). Later
runs load the cache in under a second.

What you get:

- Progress and results printed to the terminal
- `results/numbers.json`: every number used in the essay and slides
- `results/*.png`: the charts

The other files in `results/` are saved outputs, kept as a record:

| File | What it is |
|---|---|
| `numbers.json` | The official results (the 20,000-step run) |
| `numbers_20000_steps.json` | A copy of `numbers.json` |
| `numbers_10000_steps.json`, `numbers_1000_steps.json`, `numbers_before_refactor.json` | Results of earlier runs, before the step count was raised to 20,000. Not used in the essay. |
| `run_log_20000_steps.txt`, `run_defense_log_20000_steps.txt` | Terminal output of the official `run.py` and `run_defense.py` runs |
| `run_log_10000_steps.txt` | Terminal output of the earlier 10,000-step run |
| `audit.json`, `decoy_search.json`, `convergence.json` | Results of the three optional scripts |
| `experiment-map.html` | A one-page diagram of the four datasets; open it in a browser |

## Where things are

| Path | What it does |
|---|---|
| `run.py` | Loads data, builds features, tunes both models with 10-fold cross-validation, reports test accuracy |
| `run_defense.py` | Builds my one-way and two-way padded datasets and attacks all four datasets |
| `run_audit.py` | Optional: counts same-recording and copied files, finds the visit inside each copied file, and checks what kNN predicts for them |
| `run_decoy_search.py` | Optional: which decoy each public defended file was padded toward, searched over every visit in the zip |
| `run_convergence.py` | Optional: logistic regression accuracy at 10,000 to 160,000 gradient steps |
| `wf/load.py` | Reads the zip files, pairs normal and defended visits, checks which pairs are the same recording |
| `wf/features.py` | Turns one visit into 38 numbers |
| `wf/preprocess.py` | Outlier removal (1.5 × IQR), z-score scaling, correlation check |
| `wf/knn.py` | k-nearest neighbors: distance and majority vote |
| `wf/logreg.py` | Logistic regression with an L2 penalty, one model per website |
| `wf/evaluate.py` | Train/test split, cross-validation, accuracy, confusion matrix |
| `wf/defense.py` | Bursts, one-way and two-way padding, decoy pairing, bandwidth overhead |
| `wf/plots.py` | Charts |
| `tests/` | Tests for each module, including worked examples from the course slides |
| `essay/` | The written report (LaTeX, ACL format) |

Every `wf/<name>.py` has a `wf/<name>.md` next to it that explains the code in plain language and
names the course slide or paper each method comes from. A test (`tests/test_docs_sync.py`) fails
if a function is missing from its explanation file.

## What is hand-written and what is a library

- **Hand-written with numpy:** the 38 features, outlier removal, z-score scaling, Pearson
  correlation, k-nearest neighbors, logistic regression and gradient descent, one-vs-all,
  accuracy, the confusion matrix, cross-validation scoring, grid search, and all of the defense
  code.
- **scikit-learn:** two helper functions only, `train_test_split` (the 80/20 split) and
  `StratifiedKFold` (cutting the training data into 10 folds). No scikit-learn models are used.
- **matplotlib:** charts.

## Sources of code and ideas

- **AI assistance.** The code in this repository was written with the help of an AI coding
  assistant (Claude Code, by Anthropic), working under my direction. I chose the methods,
  reviewed and tested the code, and can explain each part. The explanation files (`wf/*.md`)
  and project notes were also drafted with AI assistance.
- **Homework 1.** `wf/logreg.py` uses the same equations as my Homework 1 solution (sigmoid,
  regularized cost, gradient, gradient descent), rewritten with whole-array numpy operations.
- **Feature list.** Adapted from Wang et al., "Effective Attacks and Provable Defenses for
  Website Fingerprinting" (USENIX Security 2014), and Hayes & Danezis, "k-fingerprinting"
  (USENIX Security 2016). No code was copied from either.
- **Defense rule.** The padding rule follows the description in Wang & Goldberg, "Walkie-Talkie"
  (USENIX Security 2017), Section 4.3. The code is my own.
- **Data.** Tao Wang's public website fingerprinting datasets (link above).

## Limits to keep in mind

The defended traffic is simulated: fake cells are added to recorded visits by a program, not sent
over a real network. Timing results are therefore not meaningful, and the numbers here do not
show how the defense would perform in a real browser. See the essay's Evaluation section.
