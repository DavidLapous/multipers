"""Persistence-backend rows of the native Slicer: selection, descriptors, exact pickles and cross-image identity.

The rows are the enabled (provider, column, vineyard) choices of libmultipers_core. These tests derive the expected rows
from ``available_pers_backend`` and ``available_columns``, so they also hold for builds that enable a subset of them.
Matrix and Clement select a column, ``UNORDERED_SET`` when omitted. Graph and GudhiCohomology have no column: they
ignore any supplied or inherited column string, and their descriptors, ``col_type`` and pickles report ``None``.
"""

import io
import itertools
import pickle
import re

import numpy as np
import pytest

import multipers as mp
import multipers._multi_critical_interface as _multi_critical_interface
import multipers.ops as mpops
import multipers.slicer as mps
from multipers import _slicer_nanobind as _nb

NAMES = ("Matrix", "Clement", "Graph", "GudhiCohomology")
COLUMNS = ("UNORDERED_SET", "VECTOR", "INTRUSIVE_SET")
COLUMNLESS = ("Graph", "GudhiCohomology")
REQUIRED = {("Matrix", "UNORDERED_SET", False), ("Matrix", "UNORDERED_SET", True), ("Graph", None, False),
            ("Graph", None, True), ("GudhiCohomology", None, False)}
# What a columnless row ignores: an omitted column, every column name in either case, and unknown strings.
IGNORED_COLUMNS = (None, *COLUMNS, *(column.lower() for column in COLUMNS), "LIST", "irrelevant string")
# The packed chain and slice of _slicer(...) after push_to_line([0.5, 0]): no backend information is serialized.
NATIVE_HEX = (
    "0100000002000000040000000000000000000000000000000000000000000000000000000000000002000000000000000200000000000000"
    "0000000001000000030000000000000000000000000000000100000003000000000000000000000002000000000000000300000000000000"
    "0006000000000000000000000000000000000000000000f03f000000000000f03f0000000000000000000000000000004000000000000008"
    "4000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000300000000000000000000000000f03f000000000000e03f0000000000000840"
)


def _valid(name, column, vineyard):
    if name in COLUMNLESS:
        return column is None and (name == "Graph" or not vineyard)
    return column is not None and (name == "Matrix" or vineyard)


def _enabled(name, column, vineyard):
    return (
        name in _nb.available_pers_backend
        and (column is None or column in _nb.available_columns)
        and _valid(name, column, vineyard)
    )


CANDIDATES = list(itertools.product(NAMES, (*COLUMNS, None), (False, True)))
ROWS = [row for row in CANDIDATES if _enabled(*row)]
COLUMN_ROWS = [row for row in ROWS if row[1] is not None]
COLUMNLESS_ROWS = [row for row in ROWS if row[1] is None]
# A disabled column, provider or mode; an omitted Matrix or Clement column selects UNORDERED_SET instead.
DISABLED = [row for row in CANDIDATES if not _enabled(*row) and (row[1] is None) == (row[0] in COLUMNLESS)]


def _tree():
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=np.float64)
    for simplex, grade in [([0], [0, 1]), ([1], [1, 0]), ([0, 1], [2, 3])]:
        st.insert(simplex, grade)
    return st


def _slicer(name="Matrix", column="UNORDERED_SET", vineyard=False):
    s = mp.Slicer(_tree(), backend=name, column_type=column, vineyard=vineyard)
    s.push_to_line(np.array([0.5, 0.0]))
    return s


def _row(s):
    return s.pers_backend, s.col_type, s.is_vine


def _legacy_pickle(s):
    """Protocol-5 bytes of ``s`` as an earlier writer stored them, with an ``"UNORDERED_SET"`` column."""

    def reduce(obj):
        constructor, args, (version, config, metadata, native), *rest = obj.__reduce_ex__(5)
        return (constructor, args, (version, {**config, "col": "UNORDERED_SET"}, metadata, native), *rest)

    buffer = io.BytesIO()
    pickler = pickle.Pickler(buffer, protocol=5)
    pickler.dispatch_table = {type(s): reduce}
    pickler.dump(s)
    return buffer.getvalue()


def test_required_rows_are_enabled():
    assert set(_nb.available_pers_backend) <= set(NAMES)
    # Only selectable Matrix and Clement columns are listed.
    assert set(_nb.available_columns) <= set(COLUMNS)
    assert REQUIRED <= set(ROWS)


@pytest.mark.parametrize(("name", "column", "vineyard"), ROWS)
def test_row_descriptor_and_exact_pickle(name, column, vineyard):
    s = _slicer(name, column, vineyard)
    assert _row(s) == (name, column, vineyard)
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
    assert _row(loaded) == (name, column, vineyard)
    np.testing.assert_array_equal(loaded.get_filtrations(), s.get_filtrations())
    assert mp.slicer.to_simplextree(s) == _tree()
    barcode = s.persistence_on_line([0, 0], [1, 1], ignore_infinite_filtration_values=False)
    np.testing.assert_array_equal(sorted(map(tuple, barcode[0])), [[1, 3], [1, np.inf]])
    np.testing.assert_array_equal(barcode[1], np.empty((0, 2)))


@pytest.mark.parametrize(("name", "column", "vineyard"), ROWS)
def test_forged_matrix_form_is_rejected(name, column, vineyard):
    s = _slicer(name, column, vineyard)
    version, config, metadata, native = s.__getstate__()
    form = config["_matrix_form"]
    for forged in (0, 3 - form, 3):
        target = type(s).__new__(type(s))
        with pytest.raises(RuntimeError, match="matrix form"):
            target.__setstate__((version, {**config, "_matrix_form": forged}, metadata, native))


@pytest.mark.parametrize(("name", "column", "vineyard"), COLUMNLESS_ROWS)
def test_legacy_column_strings_load_as_columnless(name, column, vineyard):
    # Earlier writers stored col="UNORDERED_SET" for these rows; it is read, ignored and rewritten as None.
    s = _slicer(name, column, vineyard)
    config = s.__getstate__()[1]
    legacy = pickle.loads(_legacy_pickle(s))
    assert _row(legacy) == (name, None, vineyard)
    assert legacy.__getstate__()[1] == config
    assert np.asarray(legacy.__getstate__()[3]).tobytes().hex() == NATIVE_HEX
    assert pickle.dumps(legacy, protocol=5) == pickle.dumps(s, protocol=5)


@pytest.mark.parametrize(("name", "column", "vineyard"), DISABLED)
def test_disabled_or_invalid_rows_fail_by_name(name, column, vineyard):
    # The message names what this build cannot select: the provider or its vineyard mode, or else the column.
    if any(_enabled(name, other, vineyard) for other in COLUMNS):
        expected = f"'{re.escape(column)}' columns"
    else:
        expected = re.escape(name)
    with pytest.raises(ValueError, match=expected):
        _nb._slicer_config(vineyard, False, np.float64, column, name, "Contiguous")
    with pytest.raises(ValueError):
        _slicer(name, column, vineyard)


def test_unknown_names_and_columns_fail_by_name():
    with pytest.raises(ValueError, match="Unknown persistence backend 'nope'"):
        _nb._slicer_config(False, False, np.float64, None, "nope", "Contiguous")
    for name, column, vineyard in COLUMN_ROWS:
        if column != "UNORDERED_SET":
            continue
        expected = ", ".join(other for other in _nb.available_columns if _enabled(name, other, vineyard))
        with pytest.raises(ValueError, match=f"does not support 'LIST' columns in this build; expected {expected}\\."):
            _nb._slicer_config(vineyard, False, np.float64, "LIST", name, "Contiguous")
        with pytest.raises(ValueError, match="Unimplemented combo"):
            mp.Slicer(_tree(), backend=name, column_type="LIST", vineyard=vineyard)
    # Names and columns are case-insensitive; descriptors use the display spelling.
    config = _nb._slicer_config(True, False, np.float64, "unordered_set", "mAtRiX", "Contiguous")
    assert (config["pers_backend"], config["col"], config["is_vineyard"]) == ("Matrix", "UNORDERED_SET", True)


def test_omitted_columns_and_public_defaults():
    st = _tree()
    for name, column, vineyard in COLUMN_ROWS:
        if column != "UNORDERED_SET":
            continue
        assert _nb._slicer_config(vineyard, False, np.float64, None, name, "Contiguous")["col"] == "UNORDERED_SET"
        assert _row(mp.Slicer(st, backend=name.lower(), vineyard=vineyard)) == (name, "UNORDERED_SET", vineyard)
        assert _row(_nb.Slicer(st, pers_backend=name, is_vineyard=vineyard)) == (name, "UNORDERED_SET", vineyard)
    # Native NumPy normalization accepts every dtype spelling, None included.
    assert mps.get_matrix_slicer(False, False, None, None, "matrix", "contiguous").keywords == {
        "dtype": "float64",
        "is_vineyard": False,
        "is_k_critical": False,
        "col": "UNORDERED_SET",
        "pers_backend": "Matrix",
        "filtration_container": "Contiguous",
    }
    # Public Slicer: GudhiCohomology without vineyards, Matrix with them. Native and packed constructors: Matrix.
    assert _row(mp.Slicer(st)) == _row(mp.Slicer()) == ("GudhiCohomology", None, False)
    assert _row(mp.Slicer(st, vineyard=True)) == ("Matrix", "UNORDERED_SET", True)
    assert _row(_nb.Slicer()) == _row(_nb.Slicer(st)) == ("Matrix", "UNORDERED_SET", False)
    packed = mps._from_packed(
        np.array([0, 0, 0, 2], dtype=np.int64),
        np.array([0, 1], dtype=np.int32),
        np.array([0, 0, 1], dtype=np.int32),
        np.array([[0, 1], [1, 0], [2, 3]], dtype=np.float64),
    )
    assert _row(packed) == ("Matrix", "UNORDERED_SET", False)
    assert packed == mp.Slicer(st)


@pytest.mark.parametrize(("name", "column", "vineyard"), COLUMNLESS_ROWS)
def test_columnless_rows_ignore_columns(name, column, vineyard):
    canonical = _slicer(name, column, vineyard)
    data = pickle.dumps(canonical, protocol=5)
    for spelling in IGNORED_COLUMNS:
        config = _nb._slicer_config(vineyard, False, np.float64, spelling, name.swapcase(), "Contiguous")
        assert (config["pers_backend"], config["col"], config["is_vineyard"]) == (name, None, vineyard)
        assert mps.get_matrix_slicer(vineyard, False, np.float64, spelling, name, "Contiguous").keywords == config
        s = _slicer(name.lower(), spelling, vineyard)
        assert _row(s) == (name, None, vineyard)
        assert _nb._slicer_descriptor(s) == _nb._slicer_descriptor(canonical)
        assert s.__getstate__()[1] == canonical.__getstate__()[1]
        assert pickle.dumps(s, protocol=5) == data
        assert canonical.astype(col=spelling) is canonical
        assert _row(_nb.Slicer(canonical, col=spelling)) == (name, None, vineyard)
        if name == "GudhiCohomology":
            with pytest.raises(ValueError, match="GudhiCohomology does not support vineyards"):
                _nb._slicer_config(True, False, np.float64, spelling, name, "Contiguous")


@pytest.mark.parametrize(("name", "column", "vineyard"), COLUMN_ROWS)
def test_conversions_drop_and_restore_columns(name, column, vineyard):
    s = _slicer(name, column, vineyard)
    for target, mode in (("Graph", vineyard), ("GudhiCohomology", False)):
        # The source column is inherited by each conversion, then ignored by the columnless target.
        converted = [
            s.astype(pers_backend=target, vineyard=mode),
            mp.Slicer(s, backend=target.lower(), vineyard=mode),
            _nb.Slicer(s, pers_backend=target, is_vineyard=mode),
        ]
        if target == "GudhiCohomology" and vineyard:
            converted.append(mp.Slicer(s, vineyard=False))  # the default non-vineyard provider
        for out in converted:
            assert _row(out) == (target, None, mode)
            assert _nb._slicer_descriptor(out)["col"] is None and out.__getstate__()[1]["col"] is None
            np.testing.assert_array_equal(out.get_filtrations(), s.get_filtrations())
        # Back to a provider with columns: an omitted column is UNORDERED_SET, an explicit one is selected.
        out = converted[0]
        for back in (
            out.astype(pers_backend=name, vineyard=vineyard),
            mp.Slicer(out, backend=name, vineyard=vineyard),
            _nb.Slicer(out, pers_backend=name, is_vineyard=vineyard),
        ):
            assert _row(back) == (name, "UNORDERED_SET", vineyard)
        back = out.astype(pers_backend=name, vineyard=vineyard, col=column.lower())
        assert _row(back) == (name, column, vineyard)
        assert _nb._slicer_descriptor(back) == _nb._slicer_descriptor(s)
    # Matrix and Clement switch between their enabled columns.
    for other in _nb.available_columns:
        out = s.astype(col=other.lower())
        assert _row(out) == (name, other, vineyard)
        assert (out is s) == (other == column)


def test_converted_slicers_keep_their_row():
    for name, column, vineyard in ROWS:
        s = _slicer(name, column, vineyard)
        assert s.astype() is s
        assert s.astype(pers_backend=name.upper(), col=column and column.lower()) is s
        for out in (s.copy(), mp.Slicer(s), _nb.Slicer(s), pickle.loads(pickle.dumps(s)), s.astype(dtype=np.int32)):
            assert _row(out) == (name, column, vineyard)
            assert out.__getstate__()[1]["col"] == column
    s = _slicer("Matrix", "UNORDERED_SET", False)
    out = s.astype(vineyard=True, pers_backend="Matrix")
    assert _row(out) == ("Matrix", "UNORDERED_SET", True)


def test_equality_compares_values_and_descriptors_name_rows():
    slicers = [_slicer(*row) for row in ROWS]
    # Native equality compares the filtered complexes only; each row keeps its own descriptor.
    assert all(s == slicers[0] for s in slicers)
    assert len({tuple(_nb._slicer_descriptor(s).items()) for s in slicers}) == len(ROWS)


def test_slicers_published_by_other_images_resolve_to_core_rows():
    # Other extensions publish Slicers with a core row's factory, or with their source's; _slicer_nanobind then
    # identifies the row by factory, so the factory pointers agree across the co-shipped images.
    s = _slicer("GudhiCohomology", None)
    presentation = mpops.minimal_presentation(s, degree=0, backend="graph", full_resolution=False)
    assert _row(presentation) == ("Graph", None, True)
    resolution = mpops.minimal_presentation(s, degree=0, backend="graph", full_resolution=True)
    assert _row(resolution) == ("Matrix", "UNORDERED_SET", False)
    for out in (presentation, resolution):
        loaded = pickle.loads(pickle.dumps(out))
        assert _row(loaded) == _row(out)
        assert loaded.__getstate__()[1] == out.__getstate__()[1]
    if not _multi_critical_interface.available():
        pytest.skip("multi_critical is unavailable.")
    for name, column, vineyard in ROWS:
        source = mp.Slicer(
            return_type_only=True, kcritical=True, dtype=np.float64, backend=name, column_type=column, vineyard=vineyard
        )([[], [0]], np.array([0, 1], dtype=np.int32), np.array([[[0.0, 0.0]], [[1.0, 1.0]]]))
        out = mpops.one_criticalify(source, degree=0, force_resolution=True)
        assert _row(out) == (name, column, vineyard)
