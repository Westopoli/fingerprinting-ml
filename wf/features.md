# features.py — turning a trace into numbers

**Job:** a trace is a list of thousands of cells, and every trace has a different length. Models
need every example described by the same list of numbers. This file turns each trace into
**38 numbers** ("features"), always in the same order.

Analogy: you don't describe a friend by every pixel of a photo; you say "tall, red hair,
glasses." Features are that short description, for website traffic.

Only cell **direction** (`1` sent, `-1` received) and the total time are used. Tor cells are all
the same size, so packet-size features carry no information here (Wang et al. 2014 §4.2 says so
directly), and they are left out.

## The 38 features

| Group | Feature | Meaning | Source |
|---|---|---|---|
| General | `total_cells` | number of cells | Wang 2014 §4.2; k-FP |
| | `outgoing_cells` | cells sent by the user | Wang 2014 §4.2; k-FP |
| | `incoming_cells` | cells received from the website (k-FP's single most useful feature) | Wang 2014 §4.2; k-FP |
| | `outgoing_fraction` | outgoing ÷ total | k-FP |
| | `total_time` | seconds from first to last cell | Wang 2014 §4.2; k-FP |
| Ordering | `out_order_mean`, `out_order_std` | where in the trace the outgoing cells sit: mean and spread of their positions | Wang 2014 §4.2 (positions); k-FP (summarize by mean/std) |
| | `in_order_mean`, `in_order_std` | the same for incoming cells | k-FP |
| Concentration | `chunk_out_mean`, `chunk_out_std`, `chunk_out_median`, `chunk_out_max` | cut the trace into chunks of 30 cells, count outgoing cells in each chunk, summarize the counts | Wang 2014 §4.2 (chunks of 30); k-FP (these four summaries) |
| Bursts | `out_burst_count`, `out_burst_mean`, `out_burst_max` | how many outgoing bursts, average and largest size | Wang 2014 §4.2 (burst count/mean/max); Walkie-Talkie §4.1 (burst definition) |
| | `in_burst_mean`, `in_burst_max` | average and largest incoming burst | Walkie-Talkie §4.1 |
| Opening | `first_1` … `first_20` | direction of each of the first 20 cells (0 if the trace is shorter) | Wang 2014 §4.2 |

**Sources:**
- Wang, Cai, Nithyanand, Johnson & Goldberg, *Effective Attacks and Provable Defenses for Website
  Fingerprinting*, USENIX Security 2014, §4.2. The 30-cell chunks and first-20 cells were
  confirmed against the reference code (`pylls/go-knn`, `fextractor.go`).
- Hayes & Danezis, *k-fingerprinting: A Robust Scalable Website Fingerprinting Technique* (k-FP),
  USENIX Security 2016 (arXiv:1509.00789), "Feature Importance" list. Wang 2014 keeps the position
  of every one of the first 300 outgoing cells (600-plus numbers). k-FP shows that the mean and
  standard deviation of those positions rank 4th and 7th most useful, so we keep just those.
  k-FP uses chunks of 20; we keep Wang's 30.
- Wang & Goldberg, *Walkie-Talkie*, USENIX Security 2017, §4.1: a burst is a run of cells going
  the same direction. Wang 2014 defines bursts slightly differently. We use the Walkie-Talkie
  definition because that is exactly what the defense pads, so the features line up with what
  the defense changes.

## Where the method comes from: course, papers, and our own choices

- **Course (the method):** turn every example into a fixed-length list of numbers (deck 09 slides
  15–17 and 27: "convert each document/image into a fixed-length vector"). Counting things in
  each example is the course's bag-of-words idea (deck 09 slide 17). The summaries used (mean,
  median, max, standard deviation) are deck 03 slides 11 and 13.
- **Papers (what to measure on traffic):** the course has no website-traffic features, so the
  feature list comes from the three papers above.
- **Our own choices (say "we adapted" if asked):**
  1. Wang's 30-cell chunks combined with k-FP's four chunk summaries (k-FP used 20-cell chunks).
  2. `in_burst_mean` and `in_burst_max`: incoming bursts are part of the Walkie-Talkie burst
     definition (§4.1), but neither paper lists them as classifier features. We added them
     because the defense pads incoming bursts too.
  3. Short traces are padded with `0` in `first_1` … `first_20`; Wang's code uses a placeholder
     symbol, and kNN needs a number.

**Standard deviation** here is the population version (divide by n), numpy's default. Deck 03
slide 13 shows both versions.

Some features overlap (e.g. `chunk_out_mean` is close to `outgoing_fraction` × 30). That is
intended: decision D1 (`preprocess.py`) checks correlations and drops a feature only if
cross-validation accuracy doesn't fall without it.

## Worked example

A tiny trace of 7 cells, `directions = [1, 1, -1, -1, -1, 1, -1]`, `times = [0, 0.1, 0.2, 0.3,
0.4, 0.5, 0.9]`:

| Feature | Value | Why |
|---|---|---|
| `total_cells` / `outgoing_cells` / `incoming_cells` | 7 / 3 / 4 | count the 1s and -1s |
| `outgoing_fraction` | 0.4286 | 3 ÷ 7 |
| `total_time` | 0.9 | 0.9 − 0 |
| `out_order_mean`, `out_order_std` | 2.0, 2.1602 | outgoing cells sit at positions 0, 1, 5 |
| `in_order_mean`, `in_order_std` | 3.75, 1.479 | incoming cells sit at positions 2, 3, 4, 6 |
| `chunk_out_*` | 3, 0, 3, 3 | only one chunk (fewer than 30 cells), holding 3 outgoing |
| bursts | out: count 2, mean 1.5, max 2; in: mean 2, max 3 | bursts are `[1,1]`, `[-1,-1,-1]`, `[1]`, `[-1]` |
| `first_1` … `first_20` | 1, 1, -1, -1, -1, 1, -1, then thirteen 0s | trace is shorter than 20 |

`tests/test_math.py` checks these exact values.

## Functions

- `bursts()` splits a direction list into runs of the same direction and returns each run's
  direction and length. Steps: find every place where the direction flips; the cell after a flip
  starts a new burst (the first burst starts at cell 0); a burst ends where the next one starts;
  length = end − start.
- `mean_and_std()` returns the mean and standard deviation of a list, or `(0, 0)` if the list is
  empty (e.g. a trace with no incoming cells).
- `trace_features()` computes the 38 features for one trace and returns them as
  `{name: value}`, so a single trace can be printed and read. It works through the five groups
  in order; the chunk counts are a plain loop that takes 30 cells at a time and counts the
  outgoing ones.
- `feature_matrix()` runs `trace_features()` on every trace and returns `X` (10,000 rows × 38
  columns), the website number and visit number of each row, and the feature names. About
  2.5 seconds for 10,000 traces, so its output is not cached.
