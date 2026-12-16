"""Public ``Slicer.filtration_bounds`` contract, in particular ``finite=True``."""

import warnings

import numpy as np
import pytest

import multipers as mp


def _slicer(dtype, grades):
    grades = np.asarray(grades, dtype=dtype)
    return mp.Slicer(return_type_only=True, dtype=dtype)(
        [[]] * len(grades), np.zeros(len(grades), dtype=np.int32), grades
    )


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_integer_finite_bounds_skip_dtype_sentinels(dtype):
    lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    # Axis 0 has no finite grade, axis 1 mixes sentinels and finite grades, axis 2 is finite.
    slicer = _slicer(dtype, [[lo, 3, 4], [hi, hi, -1], [hi, -2, 3], [lo, lo, 0]])
    bounds = slicer.filtration_bounds(finite=True)
    assert bounds.dtype == dtype
    # The empty axis keeps the empty reduction [+inf, -inf], as GUDHI's native bounds do.
    np.testing.assert_array_equal(bounds, [[hi, -2, -1], [lo, 3, 4]])
    np.testing.assert_array_equal(
        slicer.filtration_bounds(), [[lo, lo, -1], [hi, hi, 4]]
    )


def test_int64_finite_bounds_are_exact():
    lo, hi = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    big = [[2**53 + 1, -(2**53) - 1], [2**62 + 3, 7], [hi, lo]]
    bounds = _slicer(np.int64, big).filtration_bounds(finite=True)
    assert bounds.dtype == np.int64
    assert bounds.tolist() == [[2**53 + 1, -(2**53) - 1], [2**62 + 3, 7]]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_finite_bounds_skip_infinities(dtype):
    inf = np.inf
    slicer = _slicer(dtype, [[-inf, 0.5, 4.0], [inf, inf, -1.0], [inf, -2.5, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bounds = slicer.filtration_bounds(finite=True)
    assert bounds.dtype == dtype
    np.testing.assert_array_equal(bounds, [[np.nan, -2.5, -1.0], [np.nan, 0.5, 4.0]])


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("kcritical", [False, True])
def test_empty_bounds_keep_shape_and_dtype(dtype, kcritical):
    slicer_type = mp.Slicer(return_type_only=True, dtype=dtype, kcritical=kcritical)
    if kcritical:
        empty = np.empty((0, 2), dtype=dtype)
        slicer = slicer_type([[], []], np.zeros(2, dtype=np.int32), [empty, empty])
    else:
        slicer = slicer_type([], np.zeros(0, dtype=np.int32), np.empty((0, 2), dtype))
    for finite in (False, True):
        bounds = slicer.filtration_bounds(finite=finite)
        assert bounds.shape == (2, 0) and bounds.dtype == dtype


def test_squeezed_finite_bounds_stay_in_storage_coordinates():
    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    slicer = _slicer(np.int32, [[0, hi], [2, 1], [lo, 0], [1, 1]])
    slicer.filtration_grid = (np.array([0.0, 0.5, 4.0]), np.array([10.0, 20.0]))
    assert slicer.is_squeezed
    bounds = slicer.filtration_bounds(finite=True)
    # Grid indices, not the grid values [[0, 10], [4, 20]].
    assert bounds.dtype == np.int32
    np.testing.assert_array_equal(bounds, [[0, 0], [2, 1]])
