"""Read the Walkie-Talkie trace zips into memory. See load.md."""

import pickle
import zipfile
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
UNDEFENDED_ZIP = PROJECT_DIR / "data" / "walkiebatch.zip"
DEFENDED_ZIP = PROJECT_DIR / "data" / "walkiebatch-defended.zip"
CACHE_FILE = PROJECT_DIR / "cache" / "traces.pkl"


def parse_name(filename):
    """'12-34.cell' -> (12, 34): website number, visit number."""
    name_without_ending = filename.removesuffix(".cell")   # '12-34'
    site_text, instance_text = name_without_ending.split("-")
    site = int(site_text)
    instance = int(instance_text)
    return site, instance


def parse_trace(file):
    """Each line is '<time>\\t<direction>'. Returns (times, directions) as numpy arrays."""
    rows = np.loadtxt(file, ndmin=2)   # a table with one row per cell and two columns
    times = rows[:, 0]                 # first column: the time of each cell
    direction_column = rows[:, 1]      # second column: +1 (outgoing) or -1 (incoming)
    directions = direction_column.astype(np.int8)   # store as small whole numbers
    return times, directions


def read_zip(zip_path, filenames):
    """Read the given trace files from one zip. Returns {(site, instance): (times, directions)}."""
    traces = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in filenames:
            key = parse_name(name)
            with zf.open(name) as file:
                traces[key] = parse_trace(file)
    return traces


def shared_filenames(undefended_zip, defended_zip):
    """Decision A1: keep only the traces that exist in both zips (the 100 sites x 100 visits)."""
    # Trace files are named like '12-34.cell'. Anything without a '-' is not a trace file.
    defended = set()
    with zipfile.ZipFile(defended_zip) as zf:
        for name in zf.namelist():
            if "-" in name:
                defended.add(name)

    undefended = set()
    with zipfile.ZipFile(undefended_zip) as zf:
        for name in zf.namelist():
            if "-" in name:
                undefended.add(name)

    # defended files that have no undefended file with the same name
    missing = defended - undefended
    if missing:
        examples = sorted(missing)
        first_three = examples[:3]
        raise ValueError(f"{len(missing)} defended traces have no undefended twin, e.g. {first_three}")

    # sort by (website number, visit number) instead of by text, so '2-0' comes before '10-0'
    return sorted(defended, key=parse_name)


def is_true_pair(undefended_times, defended_times):
    """True if every timestamp of the undefended visit also appears in the defended file.

    That means the defended file is the same recording with fake cells added. About 29% of the
    defended files fail this: they hold the padded visit of a different website (the public
    dataset saves one padded visit under both websites' names).
    """
    # one True/False per undefended timestamp: is it somewhere in the defended file?
    found = np.isin(undefended_times, defended_times)
    every_one_found = found.all()
    return bool(every_one_found)


def load_traces(undefended_zip=UNDEFENDED_ZIP, defended_zip=DEFENDED_ZIP, cache_file=CACHE_FILE):
    """Return {"undefended": {...}, "defended": {...}}, both keyed by (site, instance).

    The first call reads both zips (about a minute) and saves the result to cache_file.
    Later calls just reload that file. Delete it to force a fresh read.
    """
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    names = shared_filenames(undefended_zip, defended_zip)
    undefended_traces = read_zip(undefended_zip, names)
    defended_traces = read_zip(defended_zip, names)
    traces = {"undefended": undefended_traces, "defended": defended_traces}

    cache_folder = cache_file.parent
    cache_folder.mkdir(exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(traces, f)
    return traces
