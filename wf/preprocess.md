# preprocess.py — cleaning and scaling

**Job:** prepare data before a model sees it. Every step here learns its settings from the
**training** data only, then applies them unchanged to test data (deck 09 slides 35 and 40:
"learn on training data, transform training data, transform test data").

Contents, by decision:

| Decision | What | Status |
|---|---|---|
| B2 | drop outlier traces by length (IQR rule) | written |
| C1 | z-score scaling of feature vectors | written |
| D1 | Pearson correlation check between features | written; cross-validation decided to drop nothing (below) |

## B2: IQR outlier rule

From deck 03 slide 13. Sort a set of numbers and find:

- **Q1**: the value 25% of the way up
- **Q3**: the value 75% of the way up
- **IQR** = Q3 − Q1, the width of the "normal middle half"

Anything below **Q1 − 1.5 × IQR** or above **Q3 + 1.5 × IQR** is an outlier. (The slide says
"a value higher/lower than 1.5 × IQR"; measuring that distance from Q1 and Q3 is the standard
reading, and matches the boxplot on slide 14.)

Example: for the lengths 1, 2, 3, 4, 5, 6, 7, 8, 100, Q1 = 3 and Q3 = 7, so IQR = 4 and the
fences are 3 − 6 = −3 and 7 + 6 = 13. Only 100 is an outlier.

**Per website, not overall.** Some websites are always small (sites 12, 13 and 55 load fewer than
300 cells most of the time). One overall fence would throw those out even though they are
normal for that site. So the fences are computed separately for each website, borrowing the
course's "use the average of the same class" idea from deck 03 slide 25 and deck 09 slides 36–37.
That idea is taught for missing values; applying it to outliers is our adaptation.

**Training only.** Outliers are removed from the training set only. The test set is left as-is,
so the final score reflects real, messy traffic.

## C1: z-score scaling

**Why:** kNN measures distance between feature lists. `total_cells` runs into the thousands while
`first_3` is only ±1, so without scaling the distance is almost entirely `total_cells`, as if you
compared two people by weight in grams and height in kilometers. Deck 06 slide 27: "scale the data
to the same range first."

**How** (deck 09 slides 40–41, deck 03 slide 39): for each feature, subtract its mean and divide
by its standard deviation:

    x' = (x − mean) / std

Afterwards every feature has mean 0 and spread 1. Deck 03 slide 39's example: with mean 54,000 and
std 16,000, the value 73,600 becomes (73,600 − 54,000) / 16,000 = 1.225.

**Why z-score, not min-max:** min-max squeezes values into 0–1 using the smallest and largest
value, so one 49,000-cell trace would squash every normal trace close to 0. Deck 09 slide 41: z-score
is "less affected by outliers."

**Mean and std come from training data only**, then the same numbers are applied to test data.

**Features that never change** (std = 0) would divide by zero, so their std is set to 1 and they
become all zeros. A column of zeros adds nothing to a kNN distance, so it is harmlessly ignored.
In our data `first_1` and `first_2` are always `1` (every visit opens with two outgoing cells).

## D1: Pearson correlation

**Why:** some features nearly repeat each other. Two thermometers in the same room always agree,
so the second one adds no information but still counts twice in a kNN distance. Course sources:
deck 09 slide 44 ("remove irrelevant or redundant features") and slide 45 ("many features are
highly correlated"). The course textbook covers it directly: Han, Kamber & Pei, *Data Mining:
Concepts and Techniques*, 3rd ed., §3.3.2 "Redundancy and Correlation Analysis."

**How** (deck 03 slides 31–33): Pearson r runs from −1 to +1. +1 means two features rise
together perfectly, 0 means unrelated, −1 means one rises as the other falls. Slide 33's recipe
is to z-score both features, then multiply them value by value and average the products. Deck 03
slide 35's stock example (A = 2, 3, 5, 4, 6 and B = 5, 8, 10, 11, 14) gives r = 0.9407.

**What gets dropped:** the course gives the tool but no |r| cutoff, so the cutoff is tested, not
assumed. The rule (ours): for every pair with |r| above a threshold, drop the second feature of
the pair, unless one of the two is already dropped (`features_to_drop()`). `run.py` tries the
thresholds 0.95 and 0.90 (two round numbers, our choice) and keeps a drop only if 10-fold
cross-validation accuracy does not fall (deck 012 slide 9). Correlations are measured on the
training visits only.

**Result:** nothing is dropped. With the tuned kNN (k = 1, p = 1) validation accuracy was 78.1%
with all 38 features, 77.5% after dropping the 5 features above 0.95, and 75.7% after dropping
the 7 above 0.90. Near-duplicate features still helped a little, so all 38 stay.

## Do B2 and C1 earn their place?

The same cross-validation, with one step switched off at a time (tuned kNN, `run.py` step 5):

| Pipeline | Validation accuracy |
|---|---|
| B2 + C1 (both on) | 78.10% |
| without B2 (no outlier removal) | 77.91% |
| without C1 (no z-score) | 77.29% |

Both steps help, by small margins (0.2 and 0.8 points), so both stay. Differences this small are
within what a different random fold split could change; they are reported, not oversold.

## Functions

- `iqr_fences()` takes a list of numbers and returns `(low, high)`, the two outlier fences.
  Quartiles come from `np.percentile`, which interpolates between neighbors when a quartile
  falls between two values.
- `iqr_keep_mask()` takes trace lengths and their website numbers and returns `True` for each
  trace inside its own website's fences, `False` for outliers.
- `zscore_fit()` learns each feature's mean and standard deviation from training data (std 0 is
  replaced by 1).
- `zscore_apply()` scales any data with those learned numbers: `(x − mean) / std`.
- `correlation_matrix()` returns Pearson r for every pair of features, using slide 33's
  "standardize, then dot product" recipe.
- `pair_strength()` returns |r| for one `(feature a, feature b, r)` pair. It is the sorting rule
  `most_correlated_pairs()` hands to Python's `sorted` (bookkeeping, ours).
- `most_correlated_pairs()` lists the pairs with the largest |r|, strongest first. Steps: get the
  r table from `correlation_matrix()`; list every pair of two different features once (two
  `for` loops); sort the list by `pair_strength()`, largest first; keep the first `top` pairs.
- `features_to_drop()` names one feature of every pair with |r| above a threshold: the second of
  the pair, strongest pairs first, skipping pairs that already lost a feature.
