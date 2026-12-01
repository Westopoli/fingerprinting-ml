"""Turn one trace into a fixed list of numbers. See features.md."""

import numpy as np

CHUNK_SIZE = 30   # cells per chunk for the concentration features (Wang et al. 2014)
FIRST_N = 20      # how many opening cell directions to keep (Wang et al. 2014)


def bursts(directions):
    """Split a trace into bursts: runs of cells going the same way.

    [1, 1, -1, -1, -1, 1] -> directions [1, -1, 1], lengths [2, 3, 1]
    """
    # change[i] = direction of cell i+1 minus direction of cell i: 0 if the same, not 0 if it flips
    change = np.diff(directions)
    # positions where the direction flips: each one is the last cell of a burst
    last_cells = np.flatnonzero(change)
    # the cell right after a flip is the first cell of the next burst
    later_starts = last_cells + 1
    # the very first burst starts at cell 0
    starts = np.concatenate(([0], later_starts))
    # a burst ends where the next one starts; the last burst ends at the end of the trace
    ends = np.concatenate((later_starts, [len(directions)]))
    lengths = ends - starts
    # the direction of a burst is the direction of its first cell
    burst_directions = directions[starts]
    return burst_directions, lengths


def mean_and_std(values):
    """Mean and standard deviation, or (0, 0) for an empty list."""
    if len(values) == 0:
        return 0.0, 0.0
    mean = float(np.mean(values))
    std = float(np.std(values))
    return mean, std


def trace_features(times, directions):
    """Return {feature name: value} for one trace, in a fixed order."""
    total_cells = len(directions)
    outgoing = directions == 1     # True for each cell the user sends
    incoming = directions == -1    # True for each cell the website sends

    # General
    outgoing_cells = int(outgoing.sum())
    incoming_cells = int(incoming.sum())
    outgoing_fraction = outgoing.mean()
    total_time = times[-1] - times[0]   # last timestamp minus first timestamp

    # Ordering: where in the trace (cell 0, 1, 2, ...) do the outgoing and the incoming cells sit?
    positions = np.arange(total_cells)
    outgoing_positions = positions[outgoing]
    incoming_positions = positions[incoming]
    out_order_mean, out_order_std = mean_and_std(outgoing_positions)
    in_order_mean, in_order_std = mean_and_std(incoming_positions)

    # Concentration: cut the trace into chunks of 30 cells and count the outgoing cells in each
    counts = []
    for chunk_start in range(0, total_cells, CHUNK_SIZE):
        chunk = outgoing[chunk_start:chunk_start + CHUNK_SIZE]   # the next 30 cells (fewer at the end)
        counts.append(chunk.sum())
    outgoing_per_chunk = np.array(counts)
    chunk_out_mean = outgoing_per_chunk.mean()
    chunk_out_std = outgoing_per_chunk.std()
    chunk_out_median = float(np.median(outgoing_per_chunk))
    chunk_out_max = int(outgoing_per_chunk.max())

    # Bursts: sizes of the outgoing bursts and of the incoming bursts
    burst_directions, burst_lengths = bursts(directions)
    is_out_burst = burst_directions == 1
    is_in_burst = burst_directions == -1
    out_bursts = burst_lengths[is_out_burst]
    in_bursts = burst_lengths[is_in_burst]
    out_burst_mean, out_burst_std = mean_and_std(out_bursts)   # the std is not used as a feature
    in_burst_mean, in_burst_std = mean_and_std(in_bursts)
    if len(out_bursts) > 0:
        out_burst_max = int(out_bursts.max())
    else:
        out_burst_max = 0
    if len(in_bursts) > 0:
        in_burst_max = int(in_bursts.max())
    else:
        in_burst_max = 0

    features = {
        # General
        "total_cells": total_cells,
        "outgoing_cells": outgoing_cells,
        "incoming_cells": incoming_cells,
        "outgoing_fraction": outgoing_fraction,
        "total_time": total_time,
        # Ordering
        "out_order_mean": out_order_mean,
        "out_order_std": out_order_std,
        "in_order_mean": in_order_mean,
        "in_order_std": in_order_std,
        # Concentration
        "chunk_out_mean": chunk_out_mean,
        "chunk_out_std": chunk_out_std,
        "chunk_out_median": chunk_out_median,
        "chunk_out_max": chunk_out_max,
        # Bursts
        "out_burst_count": len(out_bursts),
        "out_burst_mean": out_burst_mean,
        "out_burst_max": out_burst_max,
        "in_burst_mean": in_burst_mean,
        "in_burst_max": in_burst_max,
    }
    # Opening cells: direction of each of the first 20 cells, 0 if the trace is shorter
    for i in range(FIRST_N):
        name = f"first_{i + 1}"
        if i < total_cells:
            features[name] = int(directions[i])
        else:
            features[name] = 0
    return features


def feature_matrix(traces):
    """Turn {(site, instance): (times, directions)} into arrays the models can use.

    Returns X (one row per trace, one column per feature), sites, instances, and the
    feature names in column order. Rows are sorted by (site, instance).
    """
    keys = sorted(traces)

    # one dictionary of features per trace
    rows = []
    for key in keys:
        times, directions = traces[key]
        rows.append(trace_features(times, directions))

    # the feature names, in the order trace_features() filled them in
    names = list(rows[0])

    # change each dictionary into a plain list of numbers, always in the same column order
    table = []
    for row in rows:
        values = []
        for name in names:
            values.append(row[name])
        table.append(values)
    X = np.array(table, dtype=float)

    # the website number and visit number of each row
    site_list = []
    instance_list = []
    for key in keys:
        site, instance = key
        site_list.append(site)
        instance_list.append(instance)
    sites = np.array(site_list)
    instances = np.array(instance_list)
    return X, sites, instances, names
