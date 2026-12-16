"""Stored Slicer grade dtypes: the VALUE_TYPES rows of this build, admission, conversion and pickles.

Expectations derive from ``available_dtype``, so these tests also hold for builds that enable only the required
int32 and float64 rows.
"""

import pickle

import numpy as np
import pytest

import multipers as mp
import multipers.multiparameter_module_approximation as mma
import multipers.ops as mpops
import multipers.simplex_tree_multi as mpst
from multipers import _slicer_nanobind as _nb
from multipers.slicer import _from_packed

CANONICAL = ("int32", "int64", "float32", "float64")
ENABLED = tuple(_nb.available_dtype)
DISABLED = tuple(name for name in CANONICAL if name not in ENABLED)


def _slicer(dtype=np.float64, values=None, **kwargs):
    values = np.array([[0, 1], [1, 0], [2, 3]]) if values is None else values
    return mp.Slicer(return_type_only=True, dtype=dtype, **kwargs)(
        [[], [], [0, 1]], np.array([0, 0, 1], np.int32), values
    )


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


@pytest.mark.parametrize("name", CANONICAL)
def test_readonly_strided_scalar_slices(name):
    s = _slicer(backend="matrix", vineyard=True)
    values = np.array([[5, -1, 2, -1, 0], [7, -1, 3, -1, 0]], dtype=name)[:, ::-2]
    values.flags.writeable = False
    batch = s.compute_persistence(values)
    for i, method in enumerate((s.initialize_persistence_computation, s.update_persistence_computation)):
        method(one_filtration=values[i])
        expected = [[0, np.inf], [2, 5] if i == 0 else [3, 7]]
        np.testing.assert_array_equal(_rows(s.get_barcode()[0]), expected)
        np.testing.assert_array_equal(_rows(batch[i][0]), expected)


def test_stateful_scalar_sequences_and_current_slice():
    s = _slicer(backend="matrix", vineyard=True)
    first, second = [0, 1, 3], (0, 2, 5)
    batch = s.compute_persistence([first, second])
    assert s.initialize_persistence_computation(True, one_filtration=first) is s
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), _rows(batch[0][0]))
    assert s.update_persistence_computation(ignore_infinite_filtration_values=False, one_filtration=second) is s
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), _rows(batch[1][0]))
    s.initialize_persistence_computation(one_filtration=None)
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), _rows(batch[1][0]))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_scalar_slices_decode_infinities_in_the_input_dtype(dtype):
    s = _slicer(np.float64)
    values = np.array([np.iinfo(dtype).min, 1, np.iinfo(dtype).max], dtype)
    s.initialize_persistence_computation(one_filtration=values)
    expected = [[-np.inf, np.inf], [1, np.inf]]
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), expected)
    np.testing.assert_array_equal(_rows(s.compute_persistence(values)[0]), expected)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.float16, np.bool_])
def test_slice_and_grid_inputs_reject_implicit_conversion(dtype):
    s = _slicer()
    values = np.array([0, 1, 2], dtype)
    with pytest.raises(TypeError):
        s.initialize_persistence_computation(one_filtration=values)
    with pytest.raises(TypeError):
        s.compute_persistence(values)
    with pytest.raises(TypeError):
        s.coarsen_on_grid_copy([np.arange(3, dtype=np.int32), values])


@pytest.mark.parametrize("bad_axis", [np.array(1), np.array([[0, 1, 2]])])
def test_scalar_slices_and_grid_axes_require_one_dimension(bad_axis):
    s = _slicer()
    with pytest.raises(TypeError):
        s.initialize_persistence_computation(one_filtration=bad_axis)
    with pytest.raises(TypeError):
        s.coarsen_on_grid_inplace([bad_axis, bad_axis], True)


def test_native_batch_requires_a_matrix():
    with pytest.raises(TypeError):
        _slicer()._compute_persistence_on_slices(np.arange(3))


@pytest.mark.parametrize("name", ENABLED)
def test_readonly_strided_grid_projects_physical_grades(name):
    axis = np.array([3, -1, 1, -1, 0], dtype=name)[::-2]
    axis.flags.writeable = False
    q = _slicer().grid_squeeze([axis, axis])
    q.filtration_grid = (axis, axis)
    # Line times are real, in the result dtype of the line and the axes: float64 for integers.
    line = np.zeros(2, name), np.ones(2, name)
    dtype = np.dtype(name) if np.issubdtype(name, np.floating) else np.dtype(np.float64)
    for bars in (q.push_to_line(*line).compute_persistence()[0], q.persistence_on_line(*line)[0]):
        assert bars.dtype == dtype
        np.testing.assert_array_equal(_rows(bars), np.array([[1, 3], [1, np.inf]], dtype=dtype))


@pytest.mark.parametrize("backend", ["torch", "jax.numpy"])
def test_cpu_tensor_grid_and_scalar_slices(backend):
    xp = pytest.importorskip(backend)
    if backend == "torch":
        axis = xp.tensor([0.0, 1.0, 3.0], dtype=xp.float64, device="cpu", requires_grad=True)
    else:
        axis = xp.asarray([0, 1, 3], dtype=xp.int32)
    s = _slicer()
    q = s.grid_squeeze([axis, axis])
    assert isinstance(q.filtration_grid[0], type(axis))
    if backend == "torch":
        assert q.filtration_grid[0].requires_grad
    expected = [[0, np.inf], [1, 3]]
    np.testing.assert_array_equal(_rows(s.compute_persistence(axis)[0]), expected)
    s.initialize_persistence_computation(one_filtration=axis)
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), expected)
    s.update_persistence_computation(one_filtration=axis + 1)
    np.testing.assert_array_equal(_rows(s.get_barcode()[0]), _rows(s.compute_persistence(axis + 1)[0]))
    # Geometric line times are real, even on an integer grid.
    np.testing.assert_array_equal(_rows(q.push_to_line([0, 0]).compute_persistence()[0]), [[1, 3], [1, np.inf]])


@pytest.mark.parametrize("name", ENABLED)
def test_squeezed_and_unsqueezed_slicers_use_enabled_storage(name):
    s = _slicer(np.dtype(name))
    for squeezed in (s.grid_squeeze(), s.grid_squeeze(strategy="regular", resolution=3)):
        assert np.dtype(squeezed.dtype).name in ENABLED
        assert all(np.dtype(np.asarray(axis).dtype).name in ENABLED for axis in squeezed.filtration_grid)
        assert np.dtype(squeezed.unsqueeze().dtype).name in ENABLED
    exact = s.grid_squeeze(strategy="regular", resolution=3, coordinates=False)
    assert np.dtype(exact.dtype) == np.dtype(name)


def _rows(bars):
    bars = np.asarray(bars).reshape(-1, 2)
    return bars[np.lexsort(bars.T[::-1])]


@pytest.mark.parametrize("vineyard", [False, True])
@pytest.mark.parametrize("name", ENABLED)
def test_graph_stores_every_enabled_dtype(name, vineyard):
    dtype = np.dtype(name)
    ctor = mp.Slicer(return_type_only=True, dtype=dtype, backend="graph", vineyard=vineyard)
    assert np.dtype(ctor.keywords["dtype"]) == dtype
    s = _slicer(dtype, backend="graph", vineyard=vineyard)
    assert (s.pers_backend, s.is_vine, np.dtype(s.dtype)) == ("Graph", vineyard, dtype)
    np.testing.assert_array_equal(s.get_filtrations(), [[0, 1], [1, 0], [2, 3]])
    assert np.asarray(s.get_filtrations()).dtype == dtype
    restored = pickle.loads(pickle.dumps(s))
    assert (restored.pers_backend, restored.is_vine, np.dtype(restored.dtype)) == ("Graph", vineyard, dtype)
    for other in ENABLED:
        out = s.astype(dtype=np.dtype(other))
        assert (out.pers_backend, out.is_vine, np.dtype(out.dtype)) == ("Graph", vineyard, np.dtype(other))
    squeezed = s.grid_squeeze()
    assert all(np.asarray(axis).dtype == dtype for axis in squeezed.filtration_grid)
    decoded = squeezed.unsqueeze()
    assert (decoded.pers_backend, decoded.is_vine, np.dtype(decoded.dtype)) == ("Graph", vineyard, dtype)
    np.testing.assert_array_equal(decoded.get_filtrations(), s.get_filtrations())
    slices = np.array([[0, 1, 2], [1, 0, 1], [2, 2, 2]])
    matrix = s.astype(pers_backend="Matrix")
    for graph_bars, matrix_bars in zip(s.compute_persistence(slices), matrix.compute_persistence(slices)):
        for graph_degree, matrix_degree in zip(graph_bars, matrix_bars):
            np.testing.assert_array_equal(_rows(graph_degree), _rows(matrix_degree))
    # The Graph minimal presentation reads every stored dtype.
    presentation = mpops.minimal_presentation(s, degree=0, backend="graph", full_resolution=False)
    reference = mpops.minimal_presentation(s.astype(dtype=np.float64), degree=0, backend="graph", full_resolution=False)
    np.testing.assert_array_equal(
        np.asarray(presentation.get_filtrations(), np.float64), np.asarray(reference.get_filtrations(), np.float64)
    )
    np.testing.assert_array_equal(presentation.get_dimensions(), reference.get_dimensions())


def test_graph_stores_exact_int64_grades():
    if "int64" not in ENABLED:
        pytest.skip("int64 Slicers unavailable")
    large = 2**53 + 1
    values = np.array([[0, 1], [1, 0], [large, 3]], np.int64)
    for vineyard in (False, True):
        s = _slicer(np.int64, values, backend="graph", vineyard=vineyard)
        assert s.get_filtrations()[2, 0] == large
        squeezed = s.grid_squeeze()
        assert squeezed.filtration_grid[0][-1] == large
        decoded = squeezed.unsqueeze()
        assert (decoded.pers_backend, np.dtype(decoded.dtype)) == ("Graph", np.dtype(np.int64))
        np.testing.assert_array_equal(decoded.get_filtrations(), values)


def _unsqueezed(grid, **kwargs):
    return _slicer(np.float64, **kwargs).grid_squeeze().unsqueeze(grid)


@pytest.mark.parametrize("backend", ["gudhicohomology", "graph"])
def test_unsqueeze_stores_disabled_floats_as_float64(backend):
    out = _unsqueezed([np.array([0, 1, 2], np.float32), np.array([0, 1, 3], np.float32)], backend=backend)
    assert np.dtype(out.dtype) == (np.dtype(np.float32) if "float32" in ENABLED else np.dtype(np.float64))
    assert out.pers_backend.lower() == backend
    np.testing.assert_array_equal(out.get_filtrations(), [[0, 1], [1, 0], [2, 3]])


@pytest.mark.parametrize("backend", ["gudhicohomology", "graph"])
def test_unsqueeze_stores_disabled_integers_as_checked_int32(backend):
    out = _unsqueezed([np.array([0, 1, 5], np.int64), np.array([0, 1, 3], np.int64)], backend=backend)
    assert np.dtype(out.dtype) == (np.dtype(np.int64) if "int64" in ENABLED else np.dtype(np.int32))
    assert out.pers_backend.lower() == backend
    np.testing.assert_array_equal(out.get_filtrations(), [[0, 1], [1, 0], [5, 3]])
    large = [np.array([0, 1, 2**53 + 1], np.int64), np.array([0, 1, 3], np.int64)]
    if "int64" in ENABLED:
        assert _unsqueezed(large, backend=backend).get_filtrations()[2, 0] == 2**53 + 1
    else:
        with pytest.raises(ValueError):
            _unsqueezed(large, backend=backend)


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
