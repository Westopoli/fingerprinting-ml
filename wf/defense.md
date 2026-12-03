# defense.py — burst molding (the Walkie-Talkie defense)

**Job:** make a visit to one website look like a visit to another, by adding fake cells. This is
our own version of the defense, written from the Walkie-Talkie paper (Wang & Goldberg, USENIX
Security 2017, §4.1 and §4.3). `run_defense.py` uses it to build defended datasets and to check
how the public defended files were made.

**None of this is from the course slides.** The method is the paper's; the places where we made
our own choice are marked "ours" below.

## Bursts

A **burst** is a run of cells going the same way (paper §4.1). A trace is then just a list of
burst sizes:

    directions  1  1 -1 -1 -1  1      ->   bursts [2, 3, 1]

Every one of the 20,000 traces starts with an outgoing cell (`to_bursts()` checks this and stops
with an error otherwise). So position 0, 2, 4, … in a burst list is always outgoing and position
1, 3, 5, … is always incoming, and two visits can be compared burst by burst.

## Molding: pad to the bigger one

The **page** is the real visit. The **decoy** is a visit to a different website. For each
position, the molded burst is the bigger of the two (paper §4.3):

    page   [3, 12, 1, 8]
    decoy  [5,  9, 2, 8]
    molded [5, 12, 2, 8]      2 + 0 + 1 + 0 = 3 fake cells added to the page

Analogy: two friends dress as each other's twin by both putting on the taller hat, the longer
coat and the bigger shoes. If both do it, they look the same.

The two rules differ only when the visits have a different number of bursts:

| | `mold_one_way()` | `mold_two_way()` |
|---|---|---|
| Follows | the padding step found in the public defended files (it reproduces 3,957 of the 7,076 padded true pairs exactly; see the checks below) | the paper, §4.3 |
| Decoy longer than the page | the decoy is cut off; the page keeps its burst count | the page gets **fake bursts** (bursts made only of fake cells) |
| Page longer than the decoy | the page's extra bursts are left as they are | the decoy gets fake bursts |
| Example | page `[3, 5]`, decoy `[2, 7, 4, 6]` → `[3, 7]` | page `[5, 2]`, decoy `[3, 8, 4]` → `[5, 8, 4]` |
| Do both visits end up identical? | no: the decoy's own copy is `[3, 7, 4, 6]` | yes, always: one shared list |

With the one-way rule the number of bursts is never changed. In M1 both visits of a pair are
molded this way, each with the other as its decoy, so the two files agree on every burst both
have and differ only in the extra bursts of the longer one (checked: 10,000 of 10,000 visits,
both pairings). An M2 file is the M1 file plus fake bursts, so M1 against M2 measures exactly
what fake bursts add. With the two-way rule the page and its decoy become the same list, so an attacker
who sees that list cannot tell which of the two it was (paper §5.4.1: at most 50% correct).

## Pairing

`pair_random()` pairs every **visit** (not every website) with one visit of a different website,
one-to-one, so the 10,000 visits form 5,000 pairs. It shuffles the visits with a fixed seed, pairs
the first half with the second half, and whenever a pair turns out to be two visits of the same
website it swaps partners with another random pair. Random pairing is from the paper (§4.3.2).

**Ours:** pairing single visits and the swap trick. Random pairing is the weaker, more expensive
option (WFDefProxy, Gong et al. 2021), so its overhead numbers are on the high side.

### Similar-size pairing (ours)

`pair_websites_by_size()` is a second way to choose partners, with no randomness and no seed.
It pairs **websites** first and visits second:

1. List the websites.
2. For each website, find its **typical size**: the median of `total_cells` over that website's
   100 visits.
3. Rank the websites from smallest to largest typical size.
4. Walk the ranking two at a time, so neighbors become a pair: 1st + 2nd, 3rd + 4th, …
5. Inside a pair of websites A and B, visit n of A partners with visit n of B, in both
   directions.

Small example: four websites with typical sizes 10, 50, 12 and 48 are ranked 10, 12, 48, 50, so
the pairs are (10 with 12) and (48 with 50). `tests/test_defense.py` checks exactly this.

Analogy: for a three-legged race you line the class up by height and tie neighbors together.
Two people of about the same height need little adjusting; a random partner might be a head
taller.

**Where it comes from, and what is ours:**

- **Inspired by** Walkie-Talkie §4.3.2, which pairs websites so that the padding overhead is as
  small as possible. That needs a search over pairs of websites.
- **Ours:** "closest typical size" as a simpler stand-in for "least padding overhead". Two
  websites of about the same size should need little padding to look alike, and ranking by one
  number needs no search. It is not the paper's method and is not guaranteed to give the least
  overhead.
- **Ours:** the median, not the mean. One failed page load (a visit with very few or very many
  cells) moves a mean a lot but barely moves a median, so it does not change which websites
  count as similar.
- **Ours:** the medians use all 100 visits of each website, test visits included. Pairing is the
  defender's choice, made before any attack, and the attacker never sees the medians. So this is
  not a leak of test data into the attacker's training.
- **Ours:** visit n with visit n. Any one-to-one match inside the two websites would do; this
  is the simplest one. Two websites with exactly the same typical size keep their website-number
  order in the ranking.
- **Limit:** the ranking pairs neighbors, so the 1st and 2nd may be much closer in size than
  the 99th and 100th. Each website has exactly one partner website, so with two-way molding an
  attacker can at best narrow a visit down to two websites (the 50% ceiling).

`run_defense.py` builds M1 and M2 once with each pairing ("random" and "similar_size") and
reports both.

## This is a simulation: the timestamps are invented

The molding is done on finished recordings, not on a live network. The paper did the same
(§5.1: "we will simulate burst molding after collecting data").

A molded trace needs a time for every cell, because the feature `total_time` is last time minus
first time. Our rule (**ours**, the simplest we could defend): `spread_times()` keeps the real
visit's first and last timestamp and spreads all cells evenly between them.

- `total_time` of a molded visit is therefore exactly the real visit's `total_time`. On a real
  network fake bursts would take extra time. (The paper reports about 34% time overhead in total,
  most of it from taking turns, not from padding.)
- The time of each single cell is made up. No feature other than `total_time` uses time, so
  nothing else is affected.
- **Leak to know about:** a page and its two-way decoy have identical bursts but each keeps its
  own `total_time`. An attacker can use that one number to tell them apart, which would not work
  the same way on a real network. `run_defense.py` therefore reports every accuracy twice: with
  all features, and without `total_time`.
- Time overhead is not reported, only bandwidth overhead (Tik-Tok, Rahman et al. 2020, calls
  simulated Walkie-Talkie timestamps "essentially arbitrary").

## Bandwidth overhead

`overhead()` = extra cells ÷ real cells (paper §5). Example: 100 real cells padded to 130 is 0.3,
or 30%.

## Checking the public defended files

A **true pair** is a visit whose defended file contains every timestamp of its normal file
(`is_true_pair` in `load.py`): 7,142 of 10,000. On those, `run_defense.py` checks:

1. On all true pairs: is the burst count unchanged, and is every burst the same size or bigger?
2. On a sample of 300 true pairs: `find_decoys()` tries each of the 10,000 normal visits as the
   decoy and keeps those for which `mold_one_way(page, decoy)` gives exactly the public file's
   burst list. It then counts how many decoys are from a different website, and in how many
   cases the decoy's own public file was molded into the same list ("symmetric").

This is a spot check, not a full reproduction. A decoy that is not among our 10,000 loaded
visits (the zip has more) cannot be found. The search idea is **ours**.

`run_decoy_search.py` repeats the search on **all** 7,142 true pairs and also tries the visits
the project does not load: the 1,760 unused visits and the 10,399 open-world visits in the same
zip. It uses the same rule (`mold_one_way`), with a lookup table so it finishes in about three
minutes. Results are in `results/decoy_search.json`:

- 66 files have no padding. Of the other 7,076, a decoy was found among the 10,000 loaded visits
  for 3,957 (exactly one candidate for 3,701; a different website for 3,924).
- In 1,392 of those the decoy has more bursts than the page, and the public file still has the
  page's burst count. That is the cut-off of `mold_one_way`.
- The unused and open-world visits explain only 8 more files. For 3,111 files no decoy was found
  anywhere, so how they were padded is unknown.
- 2,329 padded files have a byte-for-byte identical copy under another name. In 1,287 of them
  the visit that name belongs to is a matching decoy: one visit was padded toward the other and
  saved under both names.
- 2,644 files have a decoy but no identical copy, and in 2,630 of them the decoy's own public
  file has a different burst list. Those pairs were not made to match.

## Results (from `run_defense.py`, stored in `results/numbers.json` under "defense")

N and P numbers are stored under `datasets`; M1 and M2 numbers under `pairings`, once under
`random` and once under `similar_size`.

Public-file checks: on all 7,142 true pairs the burst count is unchanged and every burst is the
same size or bigger (42.6% of bursts get padding). In the 300-pair sample, 5 had no padding, a
decoy was found for 177 (155 with exactly one candidate), 175 of those decoys are from a
different website, and the decoy's own public file is the same burst list in 46.

Aware attacker (trained and tested on the same kind of traffic, same 80/20 rows; kNN's k and p
tuned by cross-validation on each dataset's training visits; logistic regression with 20,000
steps; random guessing is 1%). N and P do not depend on a pairing. M1 and M2 are built once with
each pairing; in all four molded datasets the two-way partners have identical burst lists in
10,000 of 10,000 visits (checked in `run_defense.py`).

| Dataset | Pairing | Overhead | kNN | Logistic regression | kNN, no `total_time` | Logistic, no `total_time` |
|---|---|---|---|---|---|---|
| N normal | – | 0% | 77.1% (k=1, p=1) | 72.1% | 75.1% | 67.8% |
| P public defended | – | 30.3% | 40.4% (k=9, p=1) | 40.1% | 36.9% | 36.3% |
| M1 our one-way | random | 57.2% | 32.3% (k=13, p=1) | 32.9% | 28.5% | 27.8% |
| M2 our two-way | random | 75.5% | 25.1% (k=13, p=1) | 28.3% | 19.8% | 22.5% |
| M1 our one-way | similar size | 50.3% | 63.9% (k=3, p=1) | 63.3% | 55.9% | 52.1% |
| M2 our two-way | similar size | 62.8% | 49.2% (k=5, p=2) | 52.9% | 16.4% | 28.0% |

kNN using one feature group at a time (each dataset's own k and p):

| Group | N | P | M1 random | M2 random | M1 similar size | M2 similar size |
|---|---|---|---|---|---|---|
| general | 57.0% | 25.9% | 22.1% | 18.9% | 43.1% | 41.9% |
| ordering | 60.5% | 25.8% | 17.2% | 13.0% | 37.1% | 11.2% |
| concentration | 30.8% | 13.1% | 11.0% | 8.8% | 16.8% | 5.1% |
| bursts | 78.8% | 42.4% | 36.8% | 27.0% | 64.1% | 17.8% |
| opening | 10.6% | 5.9% | 3.9% | 3.0% | 5.2% | 4.6% |
| burst count only | 4.0% | 6.9% | 7.5% | 3.4% | 5.8% | 5.7% |

Things to say honestly about these tables:

- **Similar-size pairing is cheaper but protects much less.** Overhead falls (M1 57.2% → 50.3%,
  M2 75.5% → 62.8%), but the attacker does far better (M1 kNN 32.3% → 63.9%, M2 kNN 25.1% →
  49.2%). With random pairing a website's visits are molded with 100 different partners, which
  smears the website's fingerprint. With similar-size pairing a website always has the same one
  partner website, so its molded visits still look alike, and the attacker only has to choose
  between two websites.
- **M2 with similar-size pairing: kNN sits just under 50% and logistic regression is over it
  (52.9%). That is the `total_time` leak, not a broken defense.** The two partners have
  identical bursts, but each keeps its own real `total_time` (see "the timestamps are invented"
  above), and the general group alone scores 41.9%. Without `total_time` the same attackers get
  16.4% (kNN) and 28.0% (logistic regression), under the ceiling. On a real network the
  partners' timing would differ in ways this simulation does not show (two websites answer at
  different speeds, and fake bursts take time), so neither set of numbers says what a deployed
  defense would leak. The numbers without `total_time` show what the bursts alone give away.
- M2 with random pairing stays under the 50% ceiling, with and without `total_time`.
- M1 vs. M2 is the fair comparison inside one pairing (same visits, same pairs, only the rule
  differs). Random: fake bursts lower kNN accuracy from 32.3% to 25.1% and cost 18 more points of
  overhead. Similar size: 63.9% to 49.2% for 12.5 more points.
- P vs. M1 do **not** match under either pairing (30% overhead vs. 57% or 50%; 40% kNN accuracy
  vs. 32% or 64%), so the public files were not made with either of our pairings. We reproduced
  the padding rule on the pairs where a decoy was found, not the way decoys were chosen.
- Burst count on its own is a weak fingerprint everywhere (3.4% to 7.5%). The burst *group* is
  the strongest on N, P and both M1 datasets. On M2 with similar-size pairing it drops to 17.8%
  while the general group (which holds `total_time`) stays at 41.9%: more evidence of the leak.
- With k = 1 the kNN is fooled by M2 almost every time the partner is in the training set (it
  finds the identical twin, which has the other website's label). That is why k is tuned per
  dataset instead of reusing the normal-traffic k = 1.
- The kNN "no `total_time`" columns reuse the k and p tuned with `total_time` present; they are
  not tuned again.

## Functions

- `to_bursts()` turns cell directions into a list of burst sizes; errors if the trace does not
  start with an outgoing cell.
- `from_bursts()` turns burst sizes back into cell directions (outgoing first, then alternating).
- `mold_one_way()` pads each burst of the page up to the decoy's burst in the same position;
  never adds bursts.
- `mold_two_way()` returns the one burst list both visits become: the bigger burst at every
  position, with fake bursts for the shorter visit.
- `spread_times()` makes the invented timestamps: evenly spaced from the real start to the real
  end.
- `pair_random()` pairs every visit with one visit of a different website, with a fixed seed.
- `pair_websites_by_size()` pairs websites that are neighbors when ranked by typical size (median
  cells per visit), then pairs their visits one to one. No randomness.
- `find_decoys()` lists the candidate visits that, used as the decoy, reproduce a given defended
  burst list.
- `overhead()` returns extra cells ÷ real cells.
