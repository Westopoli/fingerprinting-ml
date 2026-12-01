"""defense.py checked on small cases worked out by hand (shown in defense.md)."""

import numpy as np
import pytest

from wf.defense import (
    find_decoys,
    from_bursts,
    mold_one_way,
    mold_two_way,
    overhead,
    pair_random,
    pair_websites_by_size,
    spread_times,
    to_bursts,
)
from wf.load import is_true_pair


def test_to_bursts_and_back():
    directions = np.array([1, 1, -1, -1, -1, 1], dtype=np.int8)
    assert to_bursts(directions).tolist() == [2, 3, 1]
    assert from_bursts([2, 3, 1]).tolist() == directions.tolist()


def test_to_bursts_refuses_a_trace_that_starts_incoming():
    with pytest.raises(ValueError):
        to_bursts(np.array([-1, 1, 1]))


def test_mold_pads_to_the_bigger_burst():
    page, decoy = [3, 12, 1, 8], [5, 9, 2, 8]
    assert mold_one_way(page, decoy).tolist() == [5, 12, 2, 8]
    assert mold_two_way(page, decoy).tolist() == [5, 12, 2, 8]


def test_one_way_cuts_the_decoy_off_and_adds_no_bursts():
    assert mold_one_way([3, 5], [2, 7, 4, 6]).tolist() == [3, 7]
    assert mold_one_way([2, 7, 4, 6], [3, 5]).tolist() == [3, 7, 4, 6]  # the decoy's own copy differs


def test_two_way_adds_fake_bursts_and_is_the_same_for_both():
    assert mold_two_way([5, 2], [3, 8, 4]).tolist() == [5, 8, 4]
    assert mold_two_way([3, 8, 4], [5, 2]).tolist() == [5, 8, 4]


def test_molding_does_not_change_its_inputs():
    page = np.array([3, 5])
    mold_one_way(page, [9, 9])
    mold_two_way(page, [9, 9, 9])
    assert page.tolist() == [3, 5]


def test_spread_times_keeps_start_and_end():
    assert spread_times(2.0, 4.0, 5).tolist() == [2.0, 2.5, 3.0, 3.5, 4.0]


def test_pair_random_pairs_every_visit_with_a_different_website():
    sites = np.repeat(np.arange(5), 4)  # 5 websites x 4 visits
    partner = pair_random(sites, seed=0)
    rows = np.arange(len(sites))
    assert (partner[partner] == rows).all()       # pairs are mutual
    assert (sites[partner] != sites).all()        # never the same website
    assert sorted(partner) == rows.tolist()       # every visit used exactly once
    assert (pair_random(sites, seed=0) == partner).all()  # same seed, same pairs


def test_pair_websites_by_size_pairs_neighbors_in_size():
    # four websites x 3 visits; typical (median) sizes 10, 50, 12, 48
    sites = np.repeat(np.arange(4), 3)
    total_cells = np.array([9, 10, 900,   49, 50, 51,   11, 12, 13,   47, 48, 49])  # 900 = one odd visit
    partner = pair_websites_by_size(sites, total_cells)
    rows = np.arange(len(sites))
    assert (partner[partner] == rows).all()                   # pairs are mutual
    assert sites[partner].tolist() == [2, 2, 2, 3, 3, 3, 0, 0, 0, 1, 1, 1]  # 10 with 12, 48 with 50
    assert partner.tolist() == [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]       # visit n with visit n
    assert (pair_websites_by_size(sites, total_cells) == partner).all()     # no randomness


def test_find_decoys():
    page, target = np.array([3, 5]), np.array([3, 7])
    candidates = [np.array([2, 7, 4, 6]), np.array([4, 7]), np.array([1, 7])]
    assert find_decoys(page, target, candidates) == [0, 2]


def test_overhead():
    assert overhead(100, 130) == 0.3


def test_is_true_pair():
    assert is_true_pair(np.array([0.0, 0.5]), np.array([0.0, 0.2, 0.5, 0.9]))
    assert not is_true_pair(np.array([0.0, 0.5]), np.array([0.0, 0.2, 0.6]))
