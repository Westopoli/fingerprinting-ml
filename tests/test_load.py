import io
import zipfile

import numpy as np
import pytest

from wf.load import load_traces, parse_name, parse_trace, shared_filenames


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)


def test_parse_name():
    assert parse_name("12-34.cell") == (12, 34)


def test_parse_trace():
    times, directions = parse_trace(io.StringIO("0.0\t1\n0.5\t-1\n0.75\t-1\n"))
    assert np.allclose(times, [0.0, 0.5, 0.75])
    assert directions.tolist() == [1, -1, -1]


def test_parse_trace_single_line():
    times, directions = parse_trace(io.StringIO("0.0\t1\n"))
    assert times.shape == (1,) and directions.tolist() == [1]


def test_only_shared_traces_are_kept(tmp_path):
    undefended, defended = tmp_path / "u.zip", tmp_path / "d.zip"
    make_zip(undefended, {"0-0.cell": "0.0\t1\n", "0-1.cell": "0.0\t1\n", "5-0.cell": "0.0\t-1\n", "7.cell": "0.0\t1\n"})
    make_zip(defended, {"0-0.cell": "0.0\t1\n0.1\t1\n", "0-1.cell": "0.0\t1\n"})

    traces = load_traces(undefended, defended, cache_file=tmp_path / "cache.pkl")

    assert sorted(traces["undefended"]) == [(0, 0), (0, 1)]
    assert sorted(traces["defended"]) == [(0, 0), (0, 1)]
    assert len(traces["defended"][(0, 0)][1]) == 2  # padding cell kept


def test_cache_is_reused(tmp_path):
    undefended, defended, cache = tmp_path / "u.zip", tmp_path / "d.zip", tmp_path / "cache.pkl"
    make_zip(undefended, {"0-0.cell": "0.0\t1\n"})
    make_zip(defended, {"0-0.cell": "0.0\t1\n"})
    first = load_traces(undefended, defended, cache_file=cache)
    undefended.unlink()  # if the cache is used, the missing zip doesn't matter
    assert load_traces(undefended, defended, cache_file=cache).keys() == first.keys()


def test_defended_trace_without_twin_is_an_error(tmp_path):
    undefended, defended = tmp_path / "u.zip", tmp_path / "d.zip"
    make_zip(undefended, {"0-0.cell": "0.0\t1\n"})
    make_zip(defended, {"0-0.cell": "0.0\t1\n", "9-9.cell": "0.0\t1\n"})
    with pytest.raises(ValueError):
        shared_filenames(undefended, defended)
