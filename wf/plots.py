"""Charts for the presentation, saved as PNG files in results/. See plots.md."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# "Engineer's sketchbook" palette (presentation.md, Visual style); checked with the dataviz validator
PAPER = "#F7F3EA"      # warm off-white background
SENT = "#4E54B0"       # indigo: cells the user sends
RECEIVED = "#C2701F"   # ochre: cells the website sends
INK = "#4A4740"        # axis text and neutral marks
GRID = "#DCD6C8"
BOX_FILL = "#E4E2DD"   # light warm gray, like the slide panels
# color scale for the correlation chart: indigo (-1) -> paper (0) -> brick red (+1)
DIVERGING = LinearSegmentedColormap.from_list("r", [SENT, "#EFEAE0", "#A83A32"])

# the look every chart shares: font, colors, no top/right border, picture sharpness
plt.rcParams.update({
    "font.family": "monospace", "font.monospace": ["DejaVu Sans Mono"], "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": PAPER,
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "savefig.dpi": 200, "savefig.bbox": "tight",
    "legend.labelcolor": INK,
})


def plot_trace_strip(before, after, path, n_cells=120):
    """The first cells of one visit as a strip of colored squares, undefended above defended."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 2.6))   # two charts, one above the other
    traces = [before, after]
    titles = ["Undefended", "Defended (Walkie-Talkie)"]
    for i in range(2):
        ax = axes[i]
        directions = traces[i]
        cells = directions[:n_cells]   # only the first n_cells cells
        # one color per cell: indigo if the user sent it, ochre if the website sent it
        colors = []
        for direction in cells:
            if direction == 1:
                colors.append(SENT)
            else:
                colors.append(RECEIVED)
        x_positions = np.arange(len(cells))
        ax.bar(x_positions, 1, width=0.85, color=colors)
        ax.set_xlim(-1, n_cells)
        ax.set_yticks([])
        ax.set_ylabel(titles[i], rotation=0, ha="right", va="center")
        ax.spines["left"].set_visible(False)
    axes[0].set_xticks([])
    axes[1].set_xlabel("cell position (first 120 cells)")
    # two empty bars, drawn only so the legend has an entry for each color
    axes[0].bar([0], [0], color=SENT, label="sent by user")
    axes[0].bar([0], [0], color=RECEIVED, label="sent by website")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.05), ncol=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def plot_trace_lengths(lengths, sites, path):
    """One boxplot of trace length per website, sorted by median, with the IQR outliers shown as dots."""
    # the trace lengths of each website, and each website's median length
    lengths_per_site = []
    medians = []
    for site in np.unique(sites):
        in_site = sites == site            # True for the visits of this website
        site_lengths = lengths[in_site]
        lengths_per_site.append(site_lengths)
        medians.append(np.median(site_lengths))
    # put the websites in order of median length, smallest first
    order = np.argsort(medians, kind="stable")
    sorted_lengths = []
    for position in order:
        sorted_lengths.append(lengths_per_site[position])

    fig, ax = plt.subplots(figsize=(12, 4))
    box_style = {"facecolor": BOX_FILL, "edgecolor": SENT}
    outlier_style = {"marker": "o", "markersize": 3, "markerfacecolor": RECEIVED, "markeredgecolor": "none"}
    ax.boxplot(sorted_lengths, widths=0.6, patch_artist=True,
               boxprops=box_style, medianprops={"color": SENT},
               whiskerprops={"color": INK}, capprops={"color": INK},
               flierprops=outlier_style)
    # an empty line, drawn only so the legend can explain the dots
    ax.plot([], [], "o", color=RECEIVED, markersize=4, label="outlier visit (beyond 1.5 × IQR)")
    ax.legend(loc="upper left", frameon=False)
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("100 websites, sorted by median trace length")
    ax.set_ylabel("cells per visit (log scale)")
    ax.grid(axis="y", color=GRID)
    fig.savefig(path)
    plt.close(fig)


def plot_scaling(X_raw, X_scaled, names, features, path):
    """The same features before and after z-scoring, as horizontal boxplots on two panels."""
    # the column number of each feature to show
    columns = []
    for feature in features:
        columns.append(names.index(feature))

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)   # two charts side by side
    tables = [X_raw, X_scaled]
    titles = ["Raw values", "After z-score"]
    box_style = {"facecolor": BOX_FILL, "edgecolor": SENT}
    for i in range(2):
        ax = axes[i]
        X = tables[i]
        # one list of values per feature
        values_per_feature = []
        for column in columns:
            values_per_feature.append(X[:, column])   # every row of that one column
        ax.boxplot(values_per_feature, vert=False, showfliers=False, widths=0.55,
                   patch_artist=True, boxprops=box_style,
                   medianprops={"color": SENT}, whiskerprops={"color": INK}, capprops={"color": INK})
        ax.set_title(titles[i], color=INK, loc="left")
        ax.grid(axis="x", color=GRID)
    tick_positions = range(1, len(features) + 1)
    axes[0].set_yticks(tick_positions, features)
    fig.savefig(path)
    plt.close(fig)


def plot_correlation(r, names, path):
    """Heatmap of Pearson r for every pair of features: red = rise together, blue = opposite."""
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(r, cmap=DIVERGING, vmin=-1, vmax=1)
    tick_positions = range(len(names))
    ax.set_xticks(tick_positions, names, rotation=90, fontsize=7)
    ax.set_yticks(tick_positions, names, fontsize=7)
    ax.spines[:].set_visible(False)   # hide all four borders
    fig.colorbar(image, ax=ax, shrink=0.7, label="Pearson r")
    fig.savefig(path)
    plt.close(fig)


def plot_confusion_pair(before, after, accuracy_before, accuracy_after, path):
    """Two confusion matrices side by side, as the share of each website's test visits.

    Rows = true website, columns = guessed website. A sharp diagonal means correct guesses.
    """
    # color scale: paper (0) -> light indigo -> indigo -> dark indigo (1)
    blues = LinearSegmentedColormap.from_list("b", [PAPER, "#A9ACD9", SENT, "#23264F"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))   # two charts side by side
    tables = [before, after]
    titles = [f"Undefended: {accuracy_before:.0%} correct", f"Defended: {accuracy_after:.0%} correct"]
    for i in range(2):
        ax = axes[i]
        table = tables[i]
        # divide each row by its total: counts become the share of that website's test visits
        row_totals = table.sum(axis=1, keepdims=True)
        shares = table / row_totals
        image = ax.imshow(shares, cmap=blues, vmin=0, vmax=1)
        ax.set_title(titles[i], color=INK, loc="left")
        ax.set_xlabel("guessed website")
        ax.set_ylabel("true website")
        ax.set_xticks([0, 25, 50, 75, 99])
        ax.set_yticks([0, 25, 50, 75, 99])
        ax.spines[:].set_visible(False)   # hide all four borders
    fig.colorbar(image, ax=axes, shrink=0.8, label="share of that website's test visits")
    fig.savefig(path)
    plt.close(fig)


def plot_knn_grid(ks, scores_by_p, path):
    """Cross-validation accuracy against k, one color per distance p (deck 06 slide 34 style).

    scores_by_p is {p: (training accuracies, validation accuracies)}, each listed in the order of ks.
    Solid line = validation, dashed line = training.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [SENT, RECEIVED]   # first p in indigo, second p in ochre
    p_values = sorted(scores_by_p)
    for i in range(len(p_values)):
        p = p_values[i]
        color = colors[i]
        train_scores, validation_scores = scores_by_p[p]
        ax.plot(ks, validation_scores, "o-", color=color, label=f"validation, p = {p}")
        ax.plot(ks, train_scores, "o--", color=color, alpha=0.5, label=f"training, p = {p}")
    ax.set_xticks(ks)
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("accuracy (10-fold cross-validation)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)


def plot_lambda_curve(lambdas, train_scores, validation_scores, path):
    """Logistic regression training and validation accuracy against lambda, the L2 penalty strength.

    The lambdas are drawn evenly spaced (0 cannot sit on a log axis).
    """
    positions = np.arange(len(lambdas))   # 0, 1, 2, ...: one evenly spaced spot per lambda
    labels = []
    for value in lambdas:
        labels.append(str(value))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(positions, validation_scores, "o-", color=SENT, label="validation")
    ax.plot(positions, train_scores, "o--", color=SENT, alpha=0.5, label="training")
    ax.set_xticks(positions, labels)
    ax.set_xlabel("lambda (L2 penalty strength)")
    ax.set_ylabel("accuracy (10-fold cross-validation)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.close(fig)
