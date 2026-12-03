"""Which decoy was each public defended file padded toward? (essay Section 4.2)

For every same-recording file (a defended file that is its own undefended recording plus fake
cells), look for a visit that, used as the decoy under the one-way rule, turns the undefended
burst list into exactly the defended burst list.

Three groups of visits are searched as possible decoys:
  used         the 10,000 undefended visits the project uses
  unused       the 1,760 undefended visits of the same kind that have no defended file
  open_world   the 10,399 undefended "open-world" visits (one visit each to other websites)

It also checks the identical pairs: when a defended file is byte-for-byte the same as another
defended file, is that other file's own undefended visit the decoy?

Takes about two minutes. Results are saved to results/decoy_search.json.
"""
import json
import re
import time
import zipfile

import numpy as np

from wf.defense import mold_one_way, to_bursts
from wf.load import UNDEFENDED_ZIP, is_true_pair, load_traces, parse_trace

FIRST_BURSTS = 80   # how many leading bursts of each candidate are kept in the lookup table


def read_other_visits(used_keys):
    """Read the undefended visits the project does not use. Returns (unused, open_world) burst lists."""
    used_names = set()
    for site, instance in used_keys:
        used_names.add(f"{site}-{instance}.cell")

    unused = []
    open_world = []
    with zipfile.ZipFile(UNDEFENDED_ZIP) as zf:
        for name in zf.namelist():
            base = name.split("/")[-1]
            if not base.endswith(".cell"):
                continue
            if base in used_names:
                continue
            with zf.open(name) as file:
                times, directions = parse_trace(file)
            burst_list = to_bursts(directions)
            looks_like_site_visit = re.fullmatch(r"\d+-\d+\.cell", base) is not None
            if looks_like_site_visit:
                unused.append(burst_list)        # named <website>-<visit>.cell
            else:
                open_world.append(burst_list)    # named <number>.cell
    return unused, open_world


def first_bursts_table(candidates):
    """One row per candidate holding its first FIRST_BURSTS burst sizes (0 where it has fewer)."""
    table = np.zeros((len(candidates), FIRST_BURSTS), dtype=int)
    for row in range(len(candidates)):
        candidate = candidates[row]
        count = min(len(candidate), FIRST_BURSTS)
        table[row, :count] = candidate[:count]
    return table


def matching_decoys(page, target, candidates, table):
    """Rows of candidates for which mold_one_way(page, candidate) is exactly target.

    Shortcut: at the first burst that was padded, the decoy's burst must equal the target's
    burst. The table finds the few candidates that pass that test; only those are checked fully.
    """
    was_padded = target > page
    first_padded = int(np.flatnonzero(was_padded)[0])
    wanted = target[first_padded]

    if first_padded < FIRST_BURSTS:
        possible = np.flatnonzero(table[:, first_padded] == wanted)
    else:
        possible = range(len(candidates))

    found = []
    for row in possible:
        molded = mold_one_way(page, candidates[row])
        if np.array_equal(molded, target):
            found.append(int(row))
    return found


def main():
    start = time.time()
    traces = load_traces()
    keys = sorted(traces["undefended"])

    sites = []
    undefended_bursts = []
    defended_bursts = []
    defended_contents = []    # the exact bytes of each defended file's times and directions
    same_recording = []
    for key in keys:
        undefended_times, undefended_directions = traces["undefended"][key]
        defended_times, defended_directions = traces["defended"][key]
        sites.append(key[0])
        undefended_bursts.append(to_bursts(undefended_directions))
        defended_bursts.append(to_bursts(defended_directions))
        content = np.asarray(defended_times).tobytes() + np.asarray(defended_directions).tobytes()
        defended_contents.append(content)
        same_recording.append(is_true_pair(undefended_times, defended_times))

    # Which defended files are byte-for-byte identical to another defended file?
    rows_with_content = {}
    for row in range(len(keys)):
        content = defended_contents[row]
        if content not in rows_with_content:
            rows_with_content[content] = []
        rows_with_content[content].append(row)
    identical_partner = {}
    for rows in rows_with_content.values():
        if len(rows) == 2:
            first, second = rows
            identical_partner[first] = second
            identical_partner[second] = first

    unused_bursts, open_world_bursts = read_other_visits(keys)
    used_table = first_bursts_table(undefended_bursts)
    unused_table = first_bursts_table(unused_bursts)
    open_world_table = first_bursts_table(open_world_bursts)
    print(f"{len(keys):,} used visits, {len(unused_bursts):,} unused, {len(open_world_bursts):,} open-world "
          f"({time.time() - start:.0f}s)")

    counts = {
        "same_recording_files": 0,
        "not_padded": 0,
        "decoy_among_used_visits": 0,
        "exactly_one_candidate_among_used_visits": 0,
        "decoy_from_a_different_website": 0,
        "decoy_has_more_bursts_than_the_page": 0,
        "decoy_only_among_unused_visits": 0,
        "decoy_only_among_open_world_visits": 0,
        "no_decoy_found_anywhere": 0,
        "padded_files_with_an_identical_copy": 0,
        "copy_holder_is_a_matching_decoy": 0,
        "decoy_found_but_no_identical_copy": 0,
        "decoy_file_has_a_different_burst_list": 0,
    }

    for row in range(len(keys)):
        if not same_recording[row]:
            continue
        counts["same_recording_files"] += 1
        page = undefended_bursts[row]
        target = defended_bursts[row]
        if np.array_equal(page, target):
            counts["not_padded"] += 1     # nothing was added, so there is no decoy to look for
            continue

        among_used = matching_decoys(page, target, undefended_bursts, used_table)
        if row in among_used:
            among_used.remove(row)        # a visit is not its own decoy
        among_unused = matching_decoys(page, target, unused_bursts, unused_table)
        among_open_world = matching_decoys(page, target, open_world_bursts, open_world_table)

        has_copy = row in identical_partner
        if has_copy:
            counts["padded_files_with_an_identical_copy"] += 1
            copy_holder = identical_partner[row]   # the visit whose name holds the identical file
            if copy_holder in among_used:
                counts["copy_holder_is_a_matching_decoy"] += 1

        if len(among_used) > 0:
            counts["decoy_among_used_visits"] += 1
            if len(among_used) == 1:
                counts["exactly_one_candidate_among_used_visits"] += 1
            decoy = among_used[0]
            if sites[decoy] != sites[row]:
                counts["decoy_from_a_different_website"] += 1
            if len(undefended_bursts[decoy]) > len(page):
                counts["decoy_has_more_bursts_than_the_page"] += 1
            if not has_copy:
                counts["decoy_found_but_no_identical_copy"] += 1
                # Was the decoy's own defended file padded to match after all? Compare the two
                # defended burst lists on the bursts both have. Every matching candidate is
                # tried, so a "no" is safe.
                some_decoy_file_matches = False
                for candidate in among_used:
                    candidate_file = defended_bursts[candidate]
                    shared = min(len(candidate_file), len(target))
                    if np.array_equal(candidate_file[:shared], target[:shared]):
                        some_decoy_file_matches = True
                if not some_decoy_file_matches:
                    counts["decoy_file_has_a_different_burst_list"] += 1
        elif len(among_unused) > 0 and len(among_open_world) == 0:
            counts["decoy_only_among_unused_visits"] += 1
        elif len(among_open_world) > 0 and len(among_unused) == 0:
            counts["decoy_only_among_open_world_visits"] += 1
        elif len(among_unused) == 0 and len(among_open_world) == 0:
            counts["no_decoy_found_anywhere"] += 1

    for name, value in counts.items():
        print(f"  {name}: {value:,}")
    counts["unused_visits_searched"] = len(unused_bursts)
    counts["open_world_visits_searched"] = len(open_world_bursts)
    counts["seconds"] = round(time.time() - start, 1)
    with open("results/decoy_search.json", "w") as file:
        json.dump(counts, file, indent=1)
    print(f"Saved to results/decoy_search.json ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
