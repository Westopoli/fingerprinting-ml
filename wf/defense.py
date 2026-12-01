"""Burst molding, the Walkie-Talkie defense, as a simulation. See defense.md."""

import numpy as np

from wf.features import bursts


def to_bursts(directions):
    """Cell directions -> burst sizes. [1, 1, -1, -1, -1, 1] -> [2, 3, 1].

    Every trace starts with an outgoing burst, so position 0, 2, 4, ... is always outgoing and
    position 1, 3, 5, ... is always incoming. That lets two burst lists be compared position
    by position.
    """
    if directions[0] != 1:
        raise ValueError("trace does not start with an outgoing cell")
    burst_directions, lengths = bursts(directions)
    return lengths


def from_bursts(burst_sizes):
    """Burst sizes -> cell directions. [2, 3, 1] -> [1, 1, -1, -1, -1, 1]."""
    signs = np.ones(len(burst_sizes), dtype=np.int8)   # one +1 (outgoing) per burst to start with
    signs[1::2] = -1  # every second burst (position 1, 3, 5, ...) is incoming
    # write each burst's sign once for every cell in that burst
    return np.repeat(signs, burst_sizes)


def mold_one_way(page, decoy):
    """The rule the public defended files follow: pad each burst of the page up to the decoy's burst.

    The decoy is cut off at the page's burst count, so no fake bursts are added.
    page [3, 5], decoy [2, 7, 4, 6] -> [3, 7]
    """
    molded = []
    for position in range(len(page)):          # one burst position at a time, only as far as the page goes
        page_burst = page[position]
        if position < len(decoy):
            decoy_burst = decoy[position]
        else:
            decoy_burst = 0                    # the decoy has no burst at this position
        # keep the bigger of the two bursts
        if page_burst > decoy_burst:
            bigger = page_burst
        else:
            bigger = decoy_burst
        molded.append(bigger)
    return np.array(molded)


def mold_two_way(page, decoy):
    """The paper's rule (Walkie-Talkie section 4.3): both visits become the bigger of the two, burst by burst.

    The shorter visit gets fake bursts at the end, so both end up as this one shared list.
    page [5, 2], decoy [3, 8, 4] -> [5, 8, 4]
    """
    # how many bursts the longer of the two visits has
    longest = len(page)
    if len(decoy) > longest:
        longest = len(decoy)
    molded = []
    for position in range(longest):            # one burst position at a time
        if position < len(page):
            page_burst = page[position]
        else:
            page_burst = 0                     # the page has no burst here: a fake burst will fill it
        if position < len(decoy):
            decoy_burst = decoy[position]
        else:
            decoy_burst = 0                    # the decoy has no burst here
        # keep the bigger of the two bursts
        if page_burst > decoy_burst:
            bigger = page_burst
        else:
            bigger = decoy_burst
        molded.append(bigger)
    return np.array(molded)


def spread_times(start, end, n_cells):
    """Invented timestamps for a molded trace: n_cells spread evenly from start to end."""
    return np.linspace(start, end, n_cells)


def pair_random(sites, seed=0):
    """Pair every visit with one visit of a different website, at random (Walkie-Talkie section 4.3.2).

    Returns partner, where partner[i] is the row paired with row i (and partner[partner[i]] == i).
    Needs an even number of rows and at least two websites.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sites))   # all row numbers, shuffled
    half = len(sites) // 2
    first = order[:half]    # first half of the shuffled rows
    second = order[half:]   # second half; first[i] and second[i] are a pair
    for i in range(half):
        j = i
        # If pair i is two visits of the same website, swap partners with another random pair j.
        # Keep drawing a new j until both pairs would be two different websites after the swap.
        while True:
            pair_i_same_website = sites[first[i]] == sites[second[j]]
            pair_j_same_website = sites[first[j]] == sites[second[i]]
            if not pair_i_same_website and not pair_j_same_website:
                break
            j = rng.integers(half)
        # swap the partners of pair i and pair j (nothing changes when j == i)
        old_partner_of_i = second[i]
        second[i] = second[j]
        second[j] = old_partner_of_i
    partner = np.empty(len(sites), dtype=int)
    for i in range(half):
        partner[first[i]] = second[i]
        partner[second[i]] = first[i]
    return partner


def pair_websites_by_size(sites, total_cells):
    """Pair websites of similar typical size, then pair their visits one to one. No randomness.

    Returns partner, where partner[i] is the row paired with row i (and partner[partner[i]] == i).
    Needs an even number of websites, all with the same number of visits.
    """
    websites = np.unique(sites)

    # the typical size of each website: the median number of cells over its visits
    typical_sizes = []
    for website in websites:
        is_this_website = sites == website            # True for the visits of this website
        cells_of_this_website = total_cells[is_this_website]
        typical_size = np.median(cells_of_this_website)
        typical_sizes.append(typical_size)

    # rank the websites from smallest to largest typical size
    # (kind="stable": two websites with the same typical size stay in website-number order)
    ranking = np.argsort(typical_sizes, kind="stable")   # positions in `websites`, smallest first
    ranked_websites = websites[ranking]

    # walk the ranking two at a time, so neighbors become a pair: 1st + 2nd, 3rd + 4th, ...
    partner = np.empty(len(sites), dtype=int)
    for position in range(0, len(ranked_websites), 2):
        website_a = ranked_websites[position]
        website_b = ranked_websites[position + 1]
        rows_a = np.flatnonzero(sites == website_a)   # row numbers of website A's visits, in order
        rows_b = np.flatnonzero(sites == website_b)   # row numbers of website B's visits, in order
        # visit n of website A partners with visit n of website B, in both directions
        for n in range(len(rows_a)):
            partner[rows_a[n]] = rows_b[n]
            partner[rows_b[n]] = rows_a[n]
    return partner


def find_decoys(page, target, candidates):
    """Which candidates, used as the decoy, turn the page into exactly the target burst list?

    Returns the positions in candidates for which mold_one_way(page, candidate) == target.
    """
    found = []
    for position in range(len(candidates)):
        candidate = candidates[position]
        molded = mold_one_way(page, candidate)
        if np.array_equal(molded, target):
            found.append(position)
    return found


def overhead(real_cells, defended_cells):
    """Bandwidth overhead: extra cells divided by real cells (Walkie-Talkie section 5)."""
    extra_cells = defended_cells - real_cells
    return extra_cells / real_cells
