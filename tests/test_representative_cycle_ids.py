import pickle

import numpy as np
import pytest

import multipers as mp
from multipers import _2pac_interface, _mpfree_interface

_MPFREE_AVAILABLE = _mpfree_interface.available()
_TWOPAC_AVAILABLE = _2pac_interface.available()


class _LegacyGeneratorBasisPickle:
    def __init__(self, basis):
        self.basis = basis

    def __reduce__(self):
        basis = self.basis
        return (
            type(basis),
            (
                basis.degree,
                basis.columns,
                basis.row_boundaries,
                basis.row_grades,
                basis.column_grades,
            ),
        )


def _parallel_edge_slicer():
    # The late isolated vertex makes the backend's flat barcode order
    # interleave dimensions, while the public barcode remains dimension-major.
    boundaries = [[], [], [], [0, 1], [0, 1]]
    dimensions = np.asarray([0, 0, 0, 1, 1], dtype=np.int32)
    filtration = np.asarray([0.0, 0.0, 3.0, 1.0, 2.0], dtype=np.float64)
    slicer = mp.Slicer(return_type_only=True, vineyard=True, dtype=np.float64)(
        boundaries,
        dimensions,
        np.column_stack((filtration, filtration)),
    )
    return slicer, filtration


def _all_cycles(slicer, *, update):
    count = sum(len(bars) for bars in slicer.get_barcode())
    return [
        tuple(slicer.get_representative_cycle(i, update=update)) for i in range(count)
    ]


def test_bar_specific_cell_ids_cover_finite_and_essential_bars():
    slicer, filtration = _parallel_edge_slicer()
    slicer.compute_persistence(one_filtration=filtration)

    assert [bars.tolist() for bars in slicer.get_barcode()] == [
        [[0.0, np.inf], [0.0, 1.0], [3.0, np.inf]],
        [[2.0, np.inf]],
    ]
    for index, expected in enumerate(([0], [0, 1], [2], [3, 4])):
        np.testing.assert_array_equal(slicer.get_representative_cycle(index), expected)
    np.testing.assert_array_equal(
        slicer.get_representative_cycle(-1, update=False), [3, 4]
    )

    for index, expected in ((3, [[0, 1], [0, 1]]), (0, [[]]), (1, [[], []])):
        boundaries = slicer.get_representative_cycle(
            index, update=False, format="boundaries"
        )
        assert [boundary.tolist() for boundary in boundaries] == expected

    with pytest.raises(IndexError, match="out of range"):
        slicer.get_representative_cycle(4)
    with pytest.raises(IndexError, match="out of range"):
        slicer.get_representative_cycle(-5)
    with pytest.raises(ValueError, match="format"):
        slicer.get_representative_cycle(0, format="cells")


def test_grouped_cell_ids_preserve_order_duplicates_and_match_singular():
    slicer, filtration = _parallel_edge_slicer()
    slicer.compute_persistence(one_filtration=filtration)
    indices = (3, 0, -1, 1)

    expected = [
        tuple(slicer.get_representative_cycle(index, update=True)) for index in indices
    ]
    actual = [
        tuple(cycle)
        for cycle in slicer.get_representative_cycle_ids(indices, update=True)
    ]

    assert actual == expected
    assert slicer.get_representative_cycle_ids((), update=True) == []
    with pytest.raises(IndexError, match="out of range"):
        slicer.get_representative_cycle_ids((0, 4), update=True)
    with pytest.raises(IndexError, match="out of range"):
        slicer.get_representative_cycle_ids((0, -5), update=True)

    owned = slicer.get_representative_cycle_ids((3, 3), update=True)
    retained = owned[1].copy()
    assert all(not cycle.flags.writeable for cycle in owned)
    with pytest.raises(ValueError):
        owned[0][:] = 99
    copied = owned[0].copy()
    copied[:] = 99
    np.testing.assert_array_equal(owned[1], retained)
    np.testing.assert_array_equal(slicer.get_representative_cycle(3), retained)


# row_cell_indices is not monotone: ids come back sorted, boundaries in row order.
@pytest.mark.parametrize(
    "left,right,expected_rows,expected_ids",
    [
        ([0, 1], [1, 2], [[10], [12]], [102, 104]),
        ([0], [0], [], []),
        ([0, 0, 1], [1, 2, 2], [], []),
        ([2, 0], [], [[10], [12]], [102, 104]),
    ],
)
def test_generator_basis_expansion_cancels_shared_and_repeated_rows(
    left, right, expected_rows, expected_ids
):
    slicer, filtration = _parallel_edge_slicer()
    slicer._generator_basis = {
        "degree": 1,
        "columns": [[], [], [], left, right],
        "row_boundaries": [[10], [11], [12]],
        "row_cell_indices": [104, 100, 102],
    }
    slicer.compute_persistence(one_filtration=filtration)
    np.testing.assert_array_equal(
        slicer.get_representative_cycle(3, format="cell_ids"), expected_ids
    )
    assert [
        row.tolist()
        for row in slicer.get_representative_cycle(3, update=False, format="boundaries")
    ] == expected_rows
    grouped = slicer.get_representative_cycle_ids((3, -1, 3), update=True)
    assert [cycle.tolist() for cycle in grouped] == [expected_ids] * 3
    unexpanded = slicer.get_representative_cycle_ids(
        (3,), update=True, expand_generator_basis=False
    )
    assert [cycle.tolist() for cycle in unexpanded] == [[3, 4]]


def test_bar_specific_update_refreshes_only_current_representatives():
    boundaries = [
        [],
        [],
        [],
        [],
        [],
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 2],
        [1, 3],
        [2, 3],
        [5, 6, 8],
        [5, 7, 9],
        [6, 7, 10],
        [8, 9, 10],
        [11, 12, 13, 14],
    ]
    dimensions = np.asarray([0] * 5 + [1] * 6 + [2] * 4 + [3], dtype=np.int32)
    initial = np.arange(len(boundaries), dtype=np.float64)
    slicer = mp.Slicer(return_type_only=True, vineyard=True, dtype=np.float64)(
        boundaries,
        dimensions,
        np.column_stack((initial, initial)),
    )
    slicer.compute_persistence(one_filtration=initial)
    initial_cycles = _all_cycles(slicer, update=True)

    updated = np.asarray(
        [2, 1, 0, 4, 3, 5, 7, 6, 9, 10, 8, 12, 11, 14, 13, 15],
        dtype=np.float64,
    )
    slicer.update_persistence_computation(one_filtration=updated)
    refreshed_cycles = _all_cycles(slicer, update=True)

    assert _all_cycles(slicer, update=False) == refreshed_cycles
    assert refreshed_cycles != initial_cycles


@pytest.mark.parametrize(
    ("backend", "available"),
    [
        ("mpfree", _MPFREE_AVAILABLE),
        ("2pac-homology", _TWOPAC_AVAILABLE),
    ],
)
@pytest.mark.parametrize("use_chunk", [False, True])
def test_generator_basis_expands_equal_boundary_rows_to_distinct_cell_ids(
    backend, available, use_chunk
):
    if not available:
        pytest.skip(f"{backend} backend unavailable")

    source, _ = _parallel_edge_slicer()
    minpres = source.minpres(
        degree=1,
        backend=backend,
        force=True,
        use_chunk=use_chunk,
        keep_generators=True,
    )
    basis = minpres._generator_basis

    assert basis["row_cell_indices"] == [3, 4]
    assert basis["row_boundaries"] == [[0, 1], [0, 1]]
    source_boundaries = source.get_boundaries()
    for cell_id, boundary in zip(basis["row_cell_indices"], basis["row_boundaries"]):
        assert source_boundaries[cell_id].tolist() == boundary

    filtration = np.asarray(minpres.get_filtrations())[:, 0]
    minpres.compute_persistence(one_filtration=filtration)
    np.testing.assert_array_equal(minpres.get_representative_cycle(0), [3, 4])
    np.testing.assert_array_equal(
        minpres.get_representative_cycle(0, update=False, expand_generator_basis=False),
        [0],
    )
    expanded_boundaries = minpres.get_representative_cycle(
        0, update=False, format="boundaries"
    )
    assert [boundary.tolist() for boundary in expanded_boundaries] == [
        [0, 1],
        [0, 1],
    ]

    restored = pickle.loads(pickle.dumps(minpres))
    assert restored._generator_basis["row_cell_indices"] == [3, 4]
    restored.compute_persistence(one_filtration=filtration)
    np.testing.assert_array_equal(restored.get_representative_cycle(0), [3, 4])


@pytest.mark.skipif(not _MPFREE_AVAILABLE, reason="mpfree backend unavailable")
def test_legacy_generator_basis_keeps_boundary_compatibility():
    source, _ = _parallel_edge_slicer()
    minpres = source.minpres(
        degree=1,
        backend="mpfree",
        force=True,
        use_chunk=False,
        keep_generators=True,
    )
    basis = minpres._generator_basis
    old_shape_basis = pickle.loads(pickle.dumps(_LegacyGeneratorBasisPickle(basis)))
    assert old_shape_basis["row_cell_indices"] == []
    legacy = {
        key: basis[key]
        for key in (
            "degree",
            "columns",
            "row_boundaries",
            "row_grades",
            "column_grades",
        )
    }
    minpres._generator_basis = legacy
    filtration = np.asarray(minpres.get_filtrations())[:, 0]
    minpres.compute_persistence(one_filtration=filtration)

    assert minpres._generator_basis["row_cell_indices"] == []
    with pytest.raises(RuntimeError, match="row_cell_indices"):
        minpres.get_representative_cycle(0)
    np.testing.assert_array_equal(
        minpres.get_representative_cycle(0, update=False, expand_generator_basis=False),
        [0],
    )
    boundaries = minpres.get_representative_cycle(0, update=False, format="boundaries")
    assert [boundary.tolist() for boundary in boundaries] == [[0, 1], [0, 1]]


@pytest.mark.skipif(not _MPFREE_AVAILABLE, reason="mpfree backend unavailable")
def test_generator_basis_rejects_unsupported_generator_transforms():
    source, _ = _parallel_edge_slicer()
    minpres = source.minpres(
        degree=1,
        backend="mpfree",
        force=True,
        use_chunk=False,
        keep_generators=True,
    )

    with pytest.raises(ValueError, match="does not transport"):
        minpres.to_colexical()
    with pytest.raises(ValueError, match="does not transport"):
        minpres.permute_generators(list(range(len(minpres))))
    with pytest.raises(ValueError, match="does not transport"):
        minpres.compute_kernel_projective_cover()
