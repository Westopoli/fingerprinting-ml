# plots.py — charts for the presentation

**Job:** draw the slide charts and save them as PNG files in `results/`. `run.py` calls these;
nothing else depends on them.

Style: the deck's "engineer's sketchbook" look (`presentation.md`, Visual style): warm paper
background, monospace text, gray box fills. Indigo (`#4E54B0`) = sent by the user, ochre (`#C2701F`)
= sent by the website, the same in every chart; the pair passes the dataviz palette validator
(lightness, contrast and color-blind checks) on the paper background. The correlation heatmap
uses indigo → paper → brick red for −1 → 0 → +1; the confusion matrices use paper → indigo.

The scaling and correlation charts are fitted on all 10,000 undefended traces, for illustration.
The model itself (`run.py` step 3 onward) fits scaling on training data only.

## Functions

- `plot_trace_strip()` → `trace_strip.png`. The first 120 cells of one visit as colored squares,
  undefended above defended. Shows what a trace is (the foundation for the features) and what the
  defense does to it (bursts get longer).
- `plot_trace_lengths()` → `trace_lengths.png`. One boxplot per website (deck 03 slide 14 style),
  sorted by median length, log scale. Dots are the IQR outliers (decision B2). Shows that websites
  differ a lot in size, and why fences are computed per website.
- `plot_scaling()` → `scaling.png`. A few features as boxplots before and after z-scoring (C1). On
  the raw side, the small features are squashed flat next to the big ones; afterwards all share
  one scale.
- `plot_correlation()` → `correlation.png`. Pearson r for every pair of the 38 features (D1). Deep
  red squares off the diagonal are near-duplicate features.

- `plot_knn_grid()` → `knn_grid.png` (undefended training visits) and `knn_grid_defended.png`
  (public defended training visits). Cross-validation accuracy against k, one color per distance
  (indigo p = 1, ochre p = 2); solid = validation, dashed = training. Same picture as deck 06
  slide 34: training accuracy is 100% at k = 1 and falls as k grows.
- `plot_lambda_curve()` → `logreg_lambda.png`. Logistic regression training (dashed) and
  validation (solid) accuracy against the L2 penalty λ (deck 04 slide 57: pick it on validation
  data). The λ values are evenly spaced on the axis because 0 cannot sit on a log scale.
- `plot_confusion_pair()` → `confusion.png`. The undefended and defended confusion matrices side by
  side (tuned kNN trained on undefended visits, then tested on undefended and on public defended
  test visits), each square shaded by the share of that website's test visits guessed as the column's
  website. A dark diagonal means mostly correct; scattered light dots mean confusion.
