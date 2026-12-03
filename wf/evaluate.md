# evaluate.py — splitting and scoring

**Job:** decide which visits are used for training and which for testing, then score the guesses.

## The split (step 3)

- **80% train, 20% test.** The test visits are locked away and only used for the final score.
  Deck 012 slide 6 (train/validation/test) and deck 07 slides 8–21 (hold the test set out first).
- **Stratified:** every website gets exactly 20 test visits and 80 training visits, so no website
  is over- or under-represented.
- **Same file names before and after the defense.** The undefended and defended feature tables
  have rows in the same order, so the same test row numbers pick the files with the same names
  from both. For 7,142 of the 10,000 files that is the same recording; the other 2,858 defended
  files hold a padded visit to a different website (`load.md`), so results are also reported for
  the same-recording files alone.
- The random shuffle uses a fixed seed (0), so every run picks the same split.
- The shuffling itself is scikit-learn's `train_test_split` (bookkeeping, not course math).

## Cross-validation (model selection)

The test visits can only be used once, at the very end. To choose settings (k, p, λ, which
cleanup steps to keep) we need another honest score, so the training visits are cut into
**10 folds** (deck 012 slide 9). Ten times over, 9 folds train the model and the 10th, the
**validation** fold, scores it; the 10 scores are averaged. The Walkie-Talkie paper also used
10-fold cross-validation.

Analogy: 10 practice exams made from the homework problems. Each time you study 9 sets and quiz
yourself on the one you did not study. The real exam (the test set) stays sealed.

- **Stratified** (deck 07 slides 8–21): every fold holds 8 visits of every website. The fold
  cutting is scikit-learn's `StratifiedKFold` (bookkeeping, not course math), shuffled with seed 0.
- **Cleanup is fitted inside each fold.** The outlier fences (B2) and the z-score mean and std
  (C1) are learned from the fold's 9 training folds only, then applied to the validation fold
  (deck 09 slides 35 and 40). Fitting them on all the data first would let the validation fold
  leak into training.
- **Training accuracy** is reported next to validation accuracy. A big gap between the two means
  the model memorizes the training visits (deck 06 slide 34, deck 012 slides 46–47).
- **Grid search** (deck 012 slides 30–31) is two plain `for` loops in `run.py`: try every
  combination, keep the one with the best validation accuracy.

## Scoring

- **Accuracy** (deck 02 slide 30): correct guesses ÷ all guesses. Every website has the same
  number of test visits, so accuracy is not misleading here. Random guessing among 100 websites
  scores 1%.
- **Confusion matrix** (deck 02 slides 31–33): a 100 × 100 table. Row = the true website, column =
  the guessed website. Correct guesses land on the diagonal; everything off the diagonal is a
  mix-up between two websites.

## Functions

- `split_rows()` returns the training and test row numbers (80/20, 20 test visits per website).
- `fold_rows()` cuts the training rows into 10 stratified folds and returns 10 pairs of
  (training part, validation part) row numbers.
- `clean_and_scale()` does the cleanup for one train/other pair of tables: drops outlier rows
  from the training table (B2), then z-scores both tables with the training mean and std (C1).
  Either step can be switched off. It is used by the cross-validation loops and again for the
  final test numbers, so both go through exactly the same steps.
- `predict_with_model()` runs one model by name. It is given the word `"knn"` or `"logreg"` and
  a dictionary of that model's settings (`k` and `p`, or `lambda`, `alpha` and `iterations`), and
  with a plain if/else calls `knn_predict` (`knn.py`) or `logreg_predict` (`logreg.py`). It is
  bookkeeping (ours), so the cross-validation loop, the final test in `run.py` and
  `run_defense.py` all pick the model the same way.
- `cross_validate()` runs the 10 folds for one model setting and returns the mean training
  accuracy and mean validation accuracy. Steps for each fold: clean and scale with
  `clean_and_scale()`; stack the training rows on top of the validation rows; get a guess for
  every row from `predict_with_model()` (one call, so a model that needs training is trained
  once); score the first part against the training labels and the rest against the validation
  labels. kNN and logistic regression use the same loop.
- `cross_validate_knn()` gives the same numbers as `cross_validate()` with kNN, for a whole list
  of k at once. Finding the neighbors is the slow part and does not depend on k, so each fold
  sorts the neighbors once and then votes with the closest 1, 3, 5, … of them. This shortcut is
  ours (about 8 times faster); `tests/test_knn_evaluate.py` checks the two functions agree.
- `accuracy()` returns the fraction of correct guesses.
- `confusion_matrix()` counts guesses into the true-vs-guessed table: it walks the test visits one
  by one and adds 1 to the square at (true website, guessed website).
