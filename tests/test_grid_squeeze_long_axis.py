"""Installed-wheel regression for Slicer.grid_squeeze at the 2**20-row boundary.

Run outside the checkout with python -I -m pytest -q test_grid_squeeze_long_axis.py.
This checks numerical results. Proving native branch execution needs a trace or
coverage of sort_buckets in GUDHI's packed_complex_impl.h.
"""

import numpy as np
import pytest

import multipers as mp


LIMIT = 1 << 20
CASES = [(dtype, LIMIT + delta) for dtype in (np.float64, np.int64) for delta in (-1, 0, 1)]
CASES += [(np.int32, LIMIT + 1), (np.float32, LIMIT + 1)]


@pytest.mark.parametrize("dtype,rows", CASES)
def test_grid_squeeze_long_axis(dtype, rows):
    if dtype in (np.int64, np.float32) and dtype not in mp.slicer.available_dtype:
        pytest.skip(f"{dtype.__name__} Slicers unavailable")

    # Repeated, shuffled keys on one axis and mostly identical keys on the other.
    grades = np.zeros((rows, 2), dtype=dtype)
    grades[:, 0] = (np.arange(rows, dtype=np.int32) * 1009) % 65537 - 32768
    grades[::4093, 1] = grades[::4093, 0]
    if dtype == np.int64:
        # Consecutive integers here would collide if converted through float64.
        grades[:, 0] += 2**53 + 32768
        grades[:3, 0] = (2**53, 2**53 + 1, 2**53 + 2)
        grades[:3, 1] = (-2**53, -2**53 - 1, -2**53 - 2)
    elif np.issubdtype(dtype, np.floating):
        grades[:4, 1] = (-np.inf, -0.0, +0.0, np.inf)

    # Isolated vertices share one empty boundary. No Cartesian grid is built.
    ctor = mp.Slicer(return_type_only=True, backend="matrix", dtype=dtype)
    squeezed = ctor([()] * rows, np.zeros(rows, np.int32), grades).grid_squeeze()
    ranks = squeezed.get_filtrations()
    assert ranks.shape == grades.shape and ranks.dtype == np.int32
    assert len(squeezed.filtration_grid) == grades.shape[1]
    for j, axis in enumerate(squeezed.filtration_grid):
        column = grades[:, j]
        expected = np.unique(column)
        assert axis.dtype == dtype
        # Either sign of zero is valid for a run of numerically equal keys.
        np.testing.assert_array_equal(axis, expected)
        np.testing.assert_array_equal(ranks[:, j], np.searchsorted(expected, column))
        np.testing.assert_array_equal(axis[ranks[:, j]], column)
