"""Stored Slicer grade dtypes: the VALUE_TYPES rows of this build, admission, conversion and pickles.

Expectations derive from ``available_dtype``, so these tests also hold for builds that enable only the required
int32 and float64 rows.
"""

import pickle

import numpy as np
import pytest

import multipers as mp
import multipers.multiparameter_module_approximation as mma
import multipers.simplex_tree_multi as mpst
from multipers import _slicer_nanobind as _nb
from multipers.slicer import _from_packed

CANONICAL = ("int32", "int64", "float32", "float64")
ENABLED = tuple(_nb.available_dtype)
DISABLED = tuple(name for name in CANONICAL if name not in ENABLED)


def _slicer(dtype=np.float64, values=None):
    values = np.array([[0, 1], [1, 0], [2, 3]]) if values is None else values
    return mp.Slicer(return_type_only=True, dtype=dtype)([[], [], [0, 1]], np.array([0, 0, 1], np.int32), values)


def test_enabled_rows_are_required_and_canonical():
    assert {"int32", "float64"} <= set(ENABLED)
    assert ENABLED == tuple(name for name in CANONICAL if name in ENABLED)
    assert {np.dtype(d) for d in ENABLED} == {np.dtype(d) for d in mpst.available_dtype}
    assert {np.dtype(d) for d in mp.slicer.available_dtype} == {np.dtype(d) for d in ENABLED}


@pytest.mark.parametrize("name", ENABLED)
def test_enabled_dtype_construction_astype_and_pickle(name):
    s = _slicer(np.dtype(name))
    assert np.dtype(s.dtype) == np.dtype(name)
    assert np.dtype(mp.Slicer(return_type_only=True, dtype=np.dtype(name)).keywords["dtype"]) == np.dtype(name)
    restored = pickle.loads(pickle.dumps(s))
    assert np.dtype(restored.dtype) == np.dtype(name)
    np.testing.assert_array_equal(restored.get_filtrations(), s.get_filtrations())
    for other in ENABLED:
        assert np.dtype(s.astype(dtype=np.dtype(other)).dtype) == np.dtype(other)


@pytest.mark.parametrize("name", DISABLED)
def test_disabled_dtype_fails_by_name(name):
    with pytest.raises(ValueError, match=f"'{name}'"):
        _nb._slicer_config(False, False, np.dtype(name).type, "UNORDERED_SET", "Matrix", "Contiguous")
    with pytest.raises(ValueError):
        _slicer(np.dtype(name))
    with pytest.raises(ValueError):
        _slicer().astype(dtype=np.dtype(name))
    # A pickled configuration naming a disabled dtype is rejected before its payload is read.
    version, config, metadata, native = _slicer().__getstate__()
    target = mp.slicer.Slicer_type.__new__(mp.slicer.Slicer_type)
    with pytest.raises(ValueError, match=f"'{name}'"):
        target.__setstate__((version, {**config, "dtype": name}, metadata, native))


def test_pickled_payload_must_store_the_configured_dtype():
    version, config, metadata, native = _slicer(np.float64).__getstate__()
    target = mp.slicer.Slicer_type.__new__(mp.slicer.Slicer_type)
    with pytest.raises(RuntimeError, match="disagrees"):
        target.__setstate__((version, {**config, "dtype": "int32"}, metadata, native))


def test_any_input_dtype_converts_to_the_stored_dtype():
    reference = _slicer(np.float64)
    for values in (np.array([[0, 1], [1, 0], [2, 3]], np.float32), np.array([[0, 1], [1, 0], [2, 3]], np.int64)):
        s = _slicer(np.float64, values)
        assert np.dtype(s.dtype) == np.float64
        np.testing.assert_array_equal(s.get_filtrations(), reference.get_filtrations())
    infinity = np.iinfo(np.int64).max
    s = _slicer(np.int32, np.array([[0, 1], [1, 0], [2, infinity]], np.int64))
    assert np.dtype(s.dtype) == np.int32
    assert s.get_filtrations()[2, 1] == np.iinfo(np.int32).max
    with pytest.raises(ValueError):
        _slicer(np.int32, np.array([[0, 1], [1, 0], [2, 2**40]], np.int64))


def test_scalar_slices_of_any_input_dtype():
    s = _slicer(np.float64)
    s.initialize_persistence_computation(one_filtration=np.array([0, 1, 2], np.float64))
    expected = s.get_barcode()
    for slice_values in (np.array([0, 1, 2], np.float32), np.array([0, 1, 2], np.int64), np.array([0, 1, 2], np.int32)):
        s.initialize_persistence_computation(one_filtration=slice_values)
        for bars, reference in zip(s.get_barcode(), expected):
            np.testing.assert_array_equal(bars, reference)


@pytest.mark.parametrize("name", ENABLED)
def test_squeezed_and_unsqueezed_slicers_use_enabled_storage(name):
    s = _slicer(np.dtype(name))
    for squeezed in (s.grid_squeeze(), s.grid_squeeze(strategy="regular", resolution=3)):
        assert np.dtype(squeezed.dtype).name in ENABLED
        assert all(np.dtype(np.asarray(axis).dtype).name in ENABLED for axis in squeezed.filtration_grid)
        assert np.dtype(squeezed.unsqueeze().dtype).name in ENABLED
    exact = s.grid_squeeze(strategy="regular", resolution=3, coordinates=False)
    assert np.dtype(exact.dtype) == np.dtype(name)


def _unsqueezed(grid):
    return _slicer(np.float64).grid_squeeze().unsqueeze(grid)


def test_unsqueeze_stores_disabled_floats_as_float64_and_keeps_infinity():
    for dtype in (np.float16, np.float32):
        out = _unsqueezed([np.array([0, 1, 2], dtype), np.array([0, 1, 3], dtype)])
        stored = np.dtype(dtype) if np.dtype(dtype).name in ENABLED else np.dtype(np.float64)
        assert np.dtype(out.dtype) == stored
    # Mixed axes share one dtype: integer values and their infinity stay exact in float64.
    out = _unsqueezed([np.array([0, 1, 2], np.int32), np.array([0.5, 1, np.inf])])
    assert np.dtype(out.dtype) == np.float64
    np.testing.assert_array_equal(out.get_filtrations(), [[0, 1], [1, 0.5], [2, np.inf]])


def test_unsqueeze_stores_integer_axes_exactly():
    small = [np.array([0, 1, 5], np.int64), np.array([0, 1, 3], np.int64)]
    out = _unsqueezed(small)
    assert np.dtype(out.dtype) == (np.dtype(np.int64) if "int64" in ENABLED else np.dtype(np.int32))
    np.testing.assert_array_equal(out.get_filtrations(), [[0, 1], [1, 0], [5, 3]])
    if "int64" in ENABLED:
        return
    large = [np.array([0, 1, 2**40], np.int64), np.array([0, 1, 3], np.int64)]
    out = _unsqueezed(large)
    assert np.dtype(out.dtype) == np.float64
    assert out.get_filtrations()[2, 0] == 2**40
    with pytest.raises(ValueError, match="exactly representable"):
        _unsqueezed([np.array([0, 1, 2**53 + 1], np.int64), np.array([0, 1, 3], np.int64)])


def test_packed_slicers_store_float64_with_int64_offsets():
    topology = np.array([0, 0, 0, 2], np.int64), np.array([0, 1], np.int32), np.array([0, 0, 1], np.int32)
    values = np.array([[0, 1], [1, 0], [2, 3]], np.float64)
    one = _from_packed(*topology, values)
    assert np.dtype(one.dtype) == np.float64
    multi = _from_packed(*topology, np.array([0, 1, 2, 3], np.int64), values)
    offsets, flat = multi.get_filtrations(packed=True)
    assert np.dtype(multi.dtype) == np.float64 and multi.is_kcritical
    assert np.dtype(offsets.dtype) == np.int64 and np.dtype(flat.dtype) == np.float64
    with pytest.raises(TypeError):
        _from_packed(*topology, values.astype(np.float32))


def test_packed_modules_use_enabled_mma_dtypes():
    corners = np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]])
    offsets = np.array([0, 1], np.int64)
    module = mma._module_from_packed(corners[0], corners[1], offsets, offsets, np.array([0], np.int32))
    assert np.dtype(module.dtype) == np.float64
    f32 = [corner.astype(np.float32) for corner in corners]
    if np.dtype(np.float32) in mma.AVAILABLE_MMA_FLOAT_DTYPES:
        assert np.dtype(mma._module_from_packed(*f32, offsets, offsets, np.array([0], np.int32)).dtype) == np.float32
    else:
        with pytest.raises(TypeError, match="float32 are not enabled"):
            mma._module_from_packed(*f32, offsets, offsets, np.array([0], np.int32))
