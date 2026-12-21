import numpy as np
import pytest

import multipers as mp
import multipers.invariants as inv
from multipers import _aida_interface, _end_curves_interface, _persistence_algebra_interface

needs_aida = pytest.mark.skipif(not _aida_interface.available(), reason="AIDA backend unavailable.")
needs_pa = pytest.mark.skipif(
    not _persistence_algebra_interface.available(), reason="Persistence-Algebra backend unavailable."
)

# H1 presentation: three generators, and two relations g0 + g1 at incomparable grades.
BOUNDARIES = [[], [], [], [0, 1], [0, 1]]
DIMENSIONS = [1, 1, 1, 2, 2]
LEX_GENERATORS = [[-4.0, -1.0], [-1.0, -4.0], [0.25, -0.5]]  # lexicographic but not colexicographic
DIRECTIONS = [(1.0, 1.0), (1.0, 2.0), (2.0, 1.0)]
# One generator killed at (2, 0), (1, 1) and (0, 2): syzygies at the joins of consecutive relations,
# written in the colexicographic relation basis.
SYZYGIES = (
    [[], [0], [0], [0], [1, 2], [2, 3]],
    [0, 1, 1, 1, 2, 2],
    [[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.0, 2.0], [2.0, 1.0], [1.0, 2.0]],
)


def _presentation(boundaries, dimensions, grades, degree):
    slicer = mp.Slicer(return_type_only=True, dtype=np.float64)(
        boundaries,
        np.asarray(dimensions, dtype=np.int32),
        np.asarray(grades, dtype=np.float64).reshape(-1, 2),
    )
    slicer._mark_minpres(degree)
    return slicer


def _grades(slicers):
    return sorted(
        (int(dimension), tuple(grade))
        for s in slicers
        for dimension, grade in zip(
            s.get_dimensions(), np.asarray(s.get_filtrations(unsqueeze=s.is_squeezed)).tolist()
        )
    )


def _barcode(slicers, direction):
    bars = []
    for s in slicers:
        barcode = s.persistence_on_line(np.array([-4.0, -4.0]), np.asarray(direction))
        bars += [tuple(bar) for bar in (barcode[1] if len(barcode) > 1 else []) if bar[0] < bar[1]]
    return sorted(bars)


@needs_aida
def test_aida_equal_degree_relations_load_decomposition_table():
    # A batch of two relations needs the precomputed dimension-two table.
    source = _presentation(
        [[], [], [0], [1]], [1, 1, 2, 2], [[0, 1], [1, 0], [2, 2], [2, 2]], degree=1
    )
    summands = mp.ops.aida(source)
    assert len(summands) == 2
    assert _grades(summands) == _grades([source])
    for direction in DIRECTIONS:
        assert _barcode(summands, direction) == _barcode([source], direction)


@needs_aida
@pytest.mark.parametrize(
    "generators, relations",
    [
        (LEX_GENERATORS, [[0.25, 1.0], [1.0, 0.25]]),
        ([LEX_GENERATORS[1], LEX_GENERATORS[0], LEX_GENERATORS[2]], [[1.0, 0.25], [0.25, 1.0]]),
        # The free generator g2 shares g1's grade: equal neighbouring grades are still sorted.
        ([LEX_GENERATORS[0], LEX_GENERATORS[1], LEX_GENERATORS[1]], [[0.25, 1.0], [1.0, 0.25]]),
    ],
    ids=["lex", "colex", "tied-generators"],
)
def test_aida_without_sorting_accepts_one_compatible_order(generators, relations):
    source = _presentation(BOUNDARIES, DIMENSIONS, generators + relations, degree=1)
    summands = mp.ops.aida(source, sort=False)
    assert len(summands) == 2
    assert _grades(summands) == _grades([source])
    for direction in DIRECTIONS:
        assert _barcode(summands, direction) == _barcode([source], direction)


@needs_aida
@pytest.mark.parametrize(
    "relations",
    [[[1.0, 1.0], [0.5, 0.5]], [[1.0, 0.25], [0.25, 1.0]]],
    ids=["unsorted-relations", "lex-generators-colex-relations"],
)
def test_aida_without_sorting_rejects_inputs_without_one_compatible_order(relations):
    source = _presentation(BOUNDARIES, DIMENSIONS, LEX_GENERATORS + relations, degree=1)
    with pytest.raises(ValueError, match="compatible linear order"):
        mp.ops.aida(source, sort=False)
    summands = mp.ops.aida(source)
    for direction in DIRECTIONS:
        assert _barcode(summands, direction) == _barcode([source], direction)


@needs_aida
@pytest.mark.parametrize("sort", [False, True])
def test_aida_relation_uses_degree_local_rows(sort):
    # Cell 0 has lower degree, so global cell 1 is row 0 of the presentation.
    source = _presentation(
        [[], [], [], [], [1]],
        [0, 1, 1, 1, 2],
        [[0.0, 0.0], [0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [3.0, 3.0]],
        degree=1,
    )
    killed_births = [
        tuple(s.get_filtrations()[row])
        for s in mp.ops.aida(source, sort=sort)
        for dimension, boundary in zip(s.get_dimensions(), s.get_boundaries())
        if dimension == 2
        for row in boundary
    ]
    assert killed_births == [(0.0, 0.0)]


@needs_aida
def test_aida_squeezed_summands_keep_physical_grades():
    source = _presentation(BOUNDARIES, DIMENSIONS, LEX_GENERATORS + [[0.25, 1.0], [1.0, 0.25]], degree=1)
    summands = mp.ops.aida(source.grid_squeeze())
    assert summands and all(summand.is_squeezed for summand in summands)
    assert _grades(summands) == _grades([source])


@needs_pa
@pytest.mark.parametrize(
    "boundaries, dimensions, grades, expected",
    [
        ([[]], [0], [[-1.0, -4.0]], ([[]], [0], [[-1.0, -4.0]])),
        ([[], [0]], [0, 1], [[0.0, 0.0], [1.0, 1.0]], ([[], [0]], [0, 1], [[0.0, 0.0], [1.0, 1.0]])),
        ([[], [0], [0], [0]], [0, 1, 1, 1], [[0.0, 0.0], [0.0, 2.0], [1.0, 1.0], [2.0, 0.0]], SYZYGIES),
        ([[], [0], [0], [0]], [0, 1, 1, 1], [[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.0, 2.0]], SYZYGIES),
    ],
    ids=["free", "relation-without-syzygy", "syzygies-lex-input", "syzygies-colex-input"],
)
def test_persistence_algebra_minimal_resolution(boundaries, dimensions, grades, expected):
    source = _presentation(boundaries, dimensions, grades, degree=0)
    resolution = _persistence_algebra_interface.minimal_presentation(source, degree=0, full_resolution=True)
    assert [[int(row) for row in boundary] for boundary in resolution.get_boundaries()] == expected[0]
    np.testing.assert_array_equal(resolution.get_dimensions(), expected[1])
    np.testing.assert_array_equal(resolution.get_filtrations(), expected[2])


@pytest.mark.skipif(
    not _end_curves_interface.death_available(), reason="Persistence-Algebra/AIDA backend unavailable."
)
def test_death_curves_after_change_of_basis():
    # g0 dies at (2, 0) and (0, 1); g0 + g1 then kills g1 at (1, 3) and (3, 1).
    presentation = _presentation(
        [[], [], [0], [0], [0, 1], [0, 1]],
        [0, 0, 1, 1, 1, 1],
        [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 1.0], [1.0, 3.0], [3.0, 1.0]],
        degree=0,
    )
    curves = sorted(np.asarray(curve).tolist() for curve in inv.death_curves(presentation))
    assert curves == [[[0.0, 1.0], [2.0, 1.0], [2.0, 0.0]], [[1.0, 3.0], [3.0, 3.0], [3.0, 1.0]]]
