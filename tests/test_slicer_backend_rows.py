"""Persistence-backend rows of the native Slicer: selection, descriptors, exact pickles and cross-image identity.

The rows are the enabled (provider, column, vineyard) choices of libmultipers_core. These tests derive the expected rows
from ``available_pers_backend`` and ``available_columns``, so they also hold for builds that enable a subset of them.
"""

import itertools
import pickle
import re

import numpy as np
import pytest

import multipers as mp
import multipers._multi_critical_interface as _multi_critical_interface
import multipers.ops as mpops
from multipers import _slicer_nanobind as _nb

NAMES = ("Matrix", "Clement", "Graph", "GudhiCohomology")
COLUMNS = ("UNORDERED_SET", "VECTOR", "INTRUSIVE_SET")
REQUIRED = {("Matrix", "UNORDERED_SET", False), ("Matrix", "UNORDERED_SET", True), ("Graph", "UNORDERED_SET", False),
            ("Graph", "UNORDERED_SET", True), ("GudhiCohomology", "UNORDERED_SET", False)}
# The packed chain and slice of _slicer(...) after push_to_line([0.5, 0]): no backend information is serialized.
NATIVE_HEX = (
    "0100000002000000040000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000"
    "0000000001000000030000000000000000000000000000000100000003000000000000000000000002000000000000000300000000000000"
    "0006000000000000000000000000000000000000000000f03f000000000000f03f0000000000000000000000000000004000000000000008"
    "4000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000300000000000000000000000000f03f000000000000e03f0000000000000840"
)


def _valid(name, column, vineyard):
    if name == "Matrix":
        return True
    if name == "Clement":
        return vineyard
    if name == "Graph":
        return column == "UNORDERED_SET"
    return column == "UNORDERED_SET" and not vineyard


def _enabled(name, column, vineyard):
    return (
        name in _nb.available_pers_backend
        and column in _nb.available_columns
        and _valid(name, column, vineyard)
    )


ROWS = [row for row in itertools.product(NAMES, COLUMNS, (False, True)) if _enabled(*row)]
DISABLED = [row for row in itertools.product(NAMES, COLUMNS, (False, True)) if not _enabled(*row)]


def _slicer(name="Matrix", column="UNORDERED_SET", vineyard=False):
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=np.float64)
    for simplex, grade in [([0], [0, 1]), ([1], [1, 0]), ([0, 1], [2, 3])]:
        st.insert(simplex, grade)
    s = mp.Slicer(st, backend=name, column_type=column, vineyard=vineyard)
    s.push_to_line(np.array([0.5, 0.0]))
    return s


def test_required_rows_are_enabled():
    assert set(_nb.available_pers_backend) <= set(NAMES)
    assert set(_nb.available_columns) <= set(COLUMNS)
    assert REQUIRED <= set(ROWS)


@pytest.mark.parametrize(("name", "column", "vineyard"), ROWS)
def test_row_descriptor_and_exact_pickle(name, column, vineyard):
    s = _slicer(name, column, vineyard)
    assert (s.pers_backend, s.col_type, s.is_vine) == (name, column, vineyard)
    version, config, metadata, native = s.__getstate__()
    assert version == 1
    assert list(config.items()) == [
        ("dtype", "float64"),
        ("is_vineyard", vineyard),
        ("is_k_critical", False),
        ("col", column),
        ("pers_backend", name),
        ("filtration_container", "Contiguous"),
        ("_matrix_form", 2 if name == "Clement" else 1),
    ]
    assert _nb._slicer_descriptor(s) == {key: value for key, value in config.items() if key != "_matrix_form"}
    assert np.asarray(native).tobytes().hex() == NATIVE_HEX
    data = pickle.dumps(s, protocol=5)
    loaded = pickle.loads(data)
    assert pickle.dumps(loaded, protocol=5) == data
    assert (loaded.pers_backend, loaded.col_type, loaded.is_vine) == (name, column, vineyard)
    np.testing.assert_array_equal(loaded.get_filtrations(), s.get_filtrations())


@pytest.mark.parametrize(("name", "column", "vineyard"), ROWS)
def test_forged_matrix_form_is_rejected(name, column, vineyard):
    s = _slicer(name, column, vineyard)
    version, config, metadata, native = s.__getstate__()
    form = config["_matrix_form"]
    for forged in (0, 3 - form, 3):
        target = type(s).__new__(type(s))
        with pytest.raises(RuntimeError, match="matrix form"):
            target.__setstate__((version, {**config, "_matrix_form": forged}, metadata, native))


@pytest.mark.parametrize(("name", "column", "vineyard"), DISABLED)
def test_disabled_or_invalid_rows_fail_by_name(name, column, vineyard):
    # The message names what this build cannot select: the provider, or else the requested column.
    if name in _nb.available_pers_backend and column not in _nb.available_columns:
        expected = f"'{re.escape(column)}' columns"
    else:
        expected = re.escape(name)
    with pytest.raises(ValueError, match=expected):
        _nb._slicer_config(vineyard, False, np.float64, column, name, "Contiguous")
    with pytest.raises(ValueError):
        _slicer(name, column, vineyard)


def test_unknown_names_fail_by_name():
    with pytest.raises(ValueError, match="Unknown persistence backend 'nope'"):
        _nb._slicer_config(False, False, np.float64, "UNORDERED_SET", "nope", "Contiguous")
    with pytest.raises(ValueError, match="does not support 'LIST' columns"):
        _nb._slicer_config(False, False, np.float64, "LIST", "Matrix", "Contiguous")
    # Names and columns are case-insensitive; descriptors use the display spelling.
    config = _nb._slicer_config(True, False, np.float64, "unordered_set", "mAtRiX", "Contiguous")
    assert (config["pers_backend"], config["col"], config["is_vineyard"]) == ("Matrix", "UNORDERED_SET", True)


def test_converted_slicers_keep_their_row():
    for name, column, vineyard in ROWS:
        s = _slicer(name, column, vineyard)
        for out in (s.copy(), mp.Slicer(s), s.astype(dtype=np.int32)):
            assert (out.pers_backend, out.col_type, out.is_vine) == (name, column, vineyard)
    s = _slicer("Matrix", "UNORDERED_SET", False)
    out = s.astype(vineyard=True, pers_backend="Matrix")
    assert (out.pers_backend, out.col_type, out.is_vine) == ("Matrix", "UNORDERED_SET", True)


def test_slicers_published_by_other_images_resolve_to_core_rows():
    # Other extensions publish Slicers with a core row's factory, or with their source's; _slicer_nanobind then
    # identifies the row by factory, so the factory pointers agree across the co-shipped images.
    s = _slicer("GudhiCohomology")
    presentation = mpops.minimal_presentation(s, degree=0, backend="graph", full_resolution=False)
    assert (presentation.pers_backend, presentation.col_type, presentation.is_vine) == (
        "Graph",
        "UNORDERED_SET",
        True,
    )
    resolution = mpops.minimal_presentation(s, degree=0, backend="graph", full_resolution=True)
    assert (resolution.pers_backend, resolution.col_type, resolution.is_vine) == ("Matrix", "UNORDERED_SET", False)
    for out in (presentation, resolution):
        assert pickle.loads(pickle.dumps(out)).pers_backend == out.pers_backend
    if not _multi_critical_interface.available():
        pytest.skip("multi_critical is unavailable.")
    for name, column, vineyard in ROWS:
        source = mp.Slicer(
            return_type_only=True, kcritical=True, dtype=np.float64, backend=name, column_type=column, vineyard=vineyard
        )([[], [0]], np.array([0, 1], dtype=np.int32), np.array([[[0.0, 0.0]], [[1.0, 1.0]]]))
        out = mpops.one_criticalify(source, degree=0, force_resolution=True)
        assert (out.pers_backend, out.col_type, out.is_vine) == (name, column, vineyard)
