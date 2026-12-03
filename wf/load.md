# load.py — reading the traces

**Job:** turn the two dataset zip files into Python data the rest of the project can use.

## What the raw data looks like

Each zip holds one text file per page visit, named `<site>-<visit>.cell`, e.g. `12-34.cell` is
the 35th visit to website number 12. Each line of a file is one Tor cell:

```
0.0003120899200439453	1
0.6765739917755127	-1
```

- first number: time in seconds since the visit started
- second number: direction, `1` = sent by the user, `-1` = received from the website

- `data/walkiebatch.zip`: undefended visits
- `data/walkiebatch-defended.zip`: files with the same names after the Walkie-Talkie defense.
  7,142 of the 10,000 are the same recording with fake cells added; the other 2,858 hold a
  padded visit to a different website (see `is_true_pair()` below and the essay, Section 4.2)

## What we keep (decision A1)

Only visits that exist in **both** zips: 100 websites × 100 visits = 10,000 pairs. The
undefended zip has extra websites and visits with no defended twin; those are skipped so every
undefended file has a defended file of the same name. Source: deck 03 slide 25, "ignore the tuple."

## Functions

- `parse_name()` turns a filename into `(site, instance)`, e.g. `"12-34.cell"` → `(12, 34)`.
- `parse_trace()` reads one file into two numpy arrays: `times` (decimals) and `directions`
  (`1` / `-1`).
- `read_zip()` reads a list of files out of one zip and returns
  `{(site, instance): (times, directions)}`.
- `shared_filenames()` lists the files present in both zips (decision A1). It stops with an
  error if a defended file has no undefended twin, which would mean the data is not what we
  think it is.
- `is_true_pair()` answers: is this defended file the same recording as its undefended file? It
  is `True` when every undefended timestamp also appears in the defended file. The defense is
  simulated by inserting fake cells into a finished recording, so real cells keep their
  timestamps. 7,142 of the 10,000 pairs pass. The other 2,858 defended files hold the padded visit
  of a *different* website: every timestamp of some other website's undefended visit is found in
  them, and 2,350 are byte-for-byte identical to that other visit's defended file. The public
  dataset merges a pair by saving one padded visit under both websites' names (checked
  2026-12-01; `run_audit.py` recomputes these counts into `results/audit.json`). The test is our own (not from the course or the paper); defended
  results are reported on all visits and on the true pairs only.
- `load_traces()` is the one most code calls. It returns
  `{"undefended": {...}, "defended": {...}}`, both keyed by `(site, instance)`.

## The cache

Reading 20,000 text files takes about a minute, so `load_traces()` saves its result to
`cache/traces.pkl` the first time and reloads that file afterwards (a few seconds). The cache is
never edited by hand. If the data or this file's parsing changes, delete `cache/traces.pkl` and
the next run rebuilds it.
