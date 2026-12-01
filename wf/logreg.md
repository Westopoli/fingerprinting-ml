# logreg.py — the baseline model

**Job:** a second, simpler attacker to compare kNN against: logistic regression with an L2
penalty. It is Homework 1 (`reference/Homework1.ipynb`) rewritten with whole-array numpy
operations, plus one-vs-all so it can pick among 100 websites. No library model.

**Analogy:** for each website there is a judge who only answers "is this visit my website, yes or
no?" Each judge gives every feature a weight, adds the weighted features up, and turns the total
into a confidence between 0 and 1. The most confident judge wins.

## How it works

1. **Sigmoid** (Homework 1, eq. 4): `g(z) = 1 / (1 + e^-z)` squashes any number into 0–1.
   The model's confidence is `f = g(w · x + b)`: `w` is one weight per feature, `b` one extra
   number.
2. **Cost** (Homework 1 `compute_cost_logistic_reg`, eq. 3): how wrong the model is, plus a
   penalty for large weights:

       J(w, b) = 1/m · Σ [ −y·log(f) − (1 − y)·log(1 − f) ]  +  λ/(2m) · Σ w²

   `m` is the number of training visits and `y` is 1 for "yes", 0 for "no".
3. **Gradient** (Homework 1 `compute_gradient_logistic_reg`, eq. 2 and 3): the slope of the cost,
   which says which way to nudge each weight:

       dJ/dw = 1/m · Σ (f − y)·x  +  λ/m · w          dJ/db = 1/m · Σ (f − y)

4. **Gradient descent** (Homework 1, gradient descent eq. 1): start with all weights at 0 and
   repeat `w = w − α · dJ/dw`, `b = b − α · dJ/db`. Like walking downhill in fog: feel the slope,
   take a step of size α, repeat.
5. **One-vs-all** (deck 08 slides 5–7): train one yes/no model per website (its visits are the
   "yes" examples, all others are "no"), then guess the website whose model is most confident.

Logistic regression and gradient descent come from Homework 1; the course slides do not teach
them directly. The slides cover the L2 penalty (deck 04 slides 53–54, taught there for linear
regression as "ridge") and choosing its strength on validation data (deck 04 slide 57).

## Regularization: what λ does

The penalty `λ/(2m) · Σ w²` makes large weights expensive, so the model is pushed toward smaller,
simpler weights (deck 04 slide 54). λ = 0 means no penalty. `b` is not penalized, as in
Homework 1. λ is chosen by cross-validation from {0, 0.01, 0.1, 1, 10} (`run.py`).

**Result** (10-fold cross-validation, chart `results/logreg_lambda.png`):

| λ | Training accuracy | Validation accuracy |
|---|---|---|
| 0 | 81.8% | 71.2% |
| 0.01 | 81.8% | 71.2% |
| 0.1 | 81.5% | 71.0% |
| 1 | 79.9% | 69.6% |
| 10 | 72.4% | 63.0% |

(10,000 gradient descent steps; see "Settings" below.)

λ = 0 wins, so the penalty does not help this model: small λ changes almost nothing and large λ
lowers both scores. That is what the course predicts when a model is not overfitting badly (38
features, about 7,000 training visits). The same λ is reused when the model is trained on
defended visits.

## What changed from Homework 1

- **Same equations, no per-example loops.** Homework 1 loops over every example and feature in
  Python. Here `X @ w` does all examples at once. `tests/test_logreg.py` checks that `cost()` and
  `gradient()` print the same numbers as the Homework 1 expected outputs (0.68508… and
  0.34179…, [0.1738…, 0.3200…, 0.1077…]).
- **100 models at once.** `gradient()` is handed a table `y` with one column per website
  (`one_hot()`) and a table `w` with one column of weights per website. The numpy lines are the
  same as for one model; a test checks that the answer equals doing one model at a time.

## Settings (and why)

- **Learning rate α = 1.0.** Features are z-scored first, so all of them are on the same scale
  and one step size suits every weight. In a trial on one fold, α = 0.1 and 0.3 were also stable
  but learned 3–10 times slower.
- **10,000 iterations** (`ITERATIONS` in `run.py`). One training run takes about 45 seconds, so
  the 5 × 10 runs of the λ grid take about 30 minutes and all of `run.py` about 41 minutes.
  The first version used 1,000 steps (its numbers are kept in
  `results/numbers_1000_steps.json`). Before and after:

  | | 1,000 steps | 10,000 steps |
  |---|---|---|
  | Chosen λ | 0 | 0 |
  | Validation accuracy (10-fold) | 63.8% | 71.2% |
  | Test: train normal → test normal | 64.2% | 70.9% |
  | Test: train defended → test defended | 35.4% | 39.2% |
  | Test: train normal → test defended | 31.0% | 32.6% |
  | λ grid runtime | about 3 minutes | about 30 minutes |

  **Is it converged at 10,000? No, not fully.** In a one-fold trial (first fold, λ = 0, α = 1)
  the model kept improving slowly:

  | Steps | Training accuracy | Validation accuracy | Cost (added over the 100 models) |
  |---|---|---|---|
  | 300 | 64.3% | 53.9% | 3.22 |
  | 1,000 | 72.7% | 62.6% | 2.57 |
  | 3,000 | 77.6% | 67.3% | 2.15 |
  | 10,000 | 81.9% | 69.4% | 1.79 |
  | 20,000 | 83.7% | 70.8% | 1.62 |
  | 30,000 | 84.8% | 72.0% | 1.54 |

  Going from 1,000 to 10,000 steps gained about 7 points; tripling again to 30,000 gained about
  2.6 more on this one fold, and the cost was still going down. So 10,000 steps is where most of
  the gain has been collected, not where learning stops. **The step count is a runtime choice,
  and it is ours** (the course and Homework 1 do not give a number). Logistic regression is the
  baseline; kNN stays the stronger attacker either way (77.1% on normal traffic). Stopping early
  also acts like a mild penalty of its own, which is one reason a larger λ does not help here.
- The inputs **must** be z-scored. Without scaling, `total_cells` (thousands) would make
  `w · x` huge and gradient descent would overshoot.

## Functions

- `sigmoid()` squashes a number (or array) into 0–1.
- `cost()` returns the regularized cost J for one yes/no model (Homework 1 eq. 3). Used in the
  tests to show gradient descent makes the cost go down.
- `gradient()` returns the two slopes `dJ/db` and `dJ/dw` (Homework 1 eq. 2 and 3), for one model
  or for many at once.
- `gradient_descent()` starts at zero and takes `iterations` downhill steps of size `alpha`. If
  `y` is one list of answers it makes one list of weights; if `y` is a table with one column per
  website it makes one column of weights per website.
- `one_hot()` turns website labels into a table with one yes/no column per website: it starts
  with all zeros and, one website at a time, writes 1 in that website's column for its visits.
- `train_one_vs_all()` trains all the yes/no models and returns the class list, the weight table
  `W` (38 rows × 100 columns) and `b` (100 numbers).
- `predict_one_vs_all()` guesses, for each visit, the website whose model is most confident.
- `logreg_predict()` trains and then predicts in one call, with the same inputs as
  `knn_predict` in `knn.py`, so both models plug into the same cross-validation loop.
