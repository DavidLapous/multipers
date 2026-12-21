from itertools import product
from pathlib import Path

import numpy as np
import pytest

import multipers as mp

_aida_interface = pytest.importorskip("multipers._aida_interface")
if not _aida_interface.available():
    pytest.skip("AIDA backend unavailable.", allow_module_level=True)

import multipers.ops as mpo
from multipers import _end_curves_interface, _mpfree_interface
from multipers.invariants.end_curves import birth_curves, death_curves

# Three incomparable row grades. The second column grade adds k relations that
# AIDA can only split by searching the decompositions of GF(2)^k.
_ROWS = [[2, 0]] * 3 + [[1, 1]] * 3 + [[0, 2]] * 3
_BASE = [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
_EXTRA = {
    2: [[1, 4], [4, 5]],
    4: [[3, 4, 5], [1, 2], [0, 5], [0, 1]],
}

# Four antichain grades of eight generators each, joined by eight relations at (2, 4), (3, 3)
# and (4, 2): both public end-curve pipelines split six relations at once on this presentation.
# Each generator is also killed alone one step up in each coordinate, except these: their
# singleton relations would follow from the others, and leaving them out keeps it minimal.
_K6_REDUNDANT_SINGLETONS = [4, 5, 12, 14, 16, 21, 22, 23, 31]
_K6_RELATIONS = [
    [
        [2, 3, 11, 13, 15], [4, 5], [0, 14], [0, 3, 5, 7, 10, 11, 13, 14],
        [2, 5], [8, 12], [0, 5, 12, 15], [1, 5, 7, 15],
    ],
    [
        [8, 23], [10, 14, 16, 21, 23], [21], [14, 17, 22],
        [9, 12, 17, 19, 23], [10, 12, 14, 21, 22, 23], [11, 18, 20], [8, 16],
    ],
    [
        [17, 23, 27, 29], [16], [17, 19, 24, 30], [22, 27, 30],
        [19, 22, 27, 29, 30], [18, 20, 25, 31], [18, 23, 28, 29, 31], [17, 20, 24, 28, 29, 31],
    ],
]
# Their curves, sorted: end curves are only sorted vertex by vertex, not in their outer order.
_K6_CURVES = {
    "birth": [
        [[1, 11], [1, 4]],
        [[1, 11], [1, 4]],
        [[1, 11], [1, 4], [2, 4], [2, 3]],
        [[1, 11], [1, 4], [2, 4], [2, 3], [3, 3], [3, 2]],
        [[1, 11], [1, 4], [2, 4], [2, 3], [3, 3], [3, 2], [4, 2], [4, 1], [11, 1]],
        [[1, 11], [1, 4], [2, 4], [2, 3], [11, 3]],
        [[1, 11], [1, 4], [2, 4], [2, 3], [11, 3]],
        [[1, 11], [1, 4], [11, 4]],
        [[2, 3], [3, 3], [3, 2], [4, 2], [4, 1], [11, 1]],
        [[2, 11], [2, 3], [3, 3], [3, 2]],
        [[2, 11], [2, 3], [3, 3], [3, 2], [4, 2], [4, 1], [11, 1]],
        [[3, 2], [4, 2], [4, 1], [11, 1]],
        [[3, 2], [11, 2]],
        [[3, 11], [3, 2], [4, 2], [4, 1], [11, 1]],
        [[4, 1], [11, 1]],
        [[4, 11], [4, 1], [11, 1]],
        [[4, 11], [4, 1], [11, 1]],
    ],
    "death": [
        [[2, 4], [4, 4], [4, 3], [5, 3], [5, 2], [11, 2]],
        [[2, 11], [2, 4]],
        [[2, 11], [2, 4]],
        [[2, 11], [2, 5], [3, 5], [3, 3]],
        [[2, 11], [2, 5], [3, 5], [3, 4], [4, 4], [4, 2]],
        [[2, 11], [2, 5], [3, 5], [3, 4], [4, 4], [4, 3], [5, 3], [5, 2], [11, 2]],
        [[2, 11], [2, 5], [3, 5], [3, 4], [11, 4]],
        [[2, 11], [2, 5], [3, 5], [3, 4], [11, 4]],
        [[2, 11], [2, 5], [11, 5]],
        [[3, 3], [5, 3], [5, 2], [11, 2]],
        [[3, 3], [11, 3]],
        [[3, 11], [3, 4], [4, 4], [4, 2]],
        [[3, 11], [3, 4], [4, 4], [4, 3], [5, 3], [5, 2], [11, 2]],
        [[4, 2], [11, 2]],
        [[4, 11], [4, 3], [5, 3], [5, 2], [11, 2]],
        [[5, 11], [5, 2], [11, 2]],
        [[5, 11], [5, 2], [11, 2]],
    ],
}

# Final relation batches at (4, 4) that ops.aida only splits by searching GF(2)^k, on k + 1
# generators at each grade of _ROWS joined in triples at (3, 3).
_WIDE_BATCH = {
    6: [
        [8, 12, 13], [8, 9, 18, 19, 20], [9, 10], [3, 10, 13, 20],
        [0, 4, 6, 9, 14], [6, 11, 13, 15],
    ],
    8: [
        [8, 12, 13], [2, 3, 12, 13, 14, 24, 25], [12, 19, 22],
        [2, 3, 7, 9, 12, 17], [3, 8, 10, 12, 25, 26], [1, 2, 4, 11, 20],
        [6, 7, 14, 15, 19, 20, 25], [3, 10, 16, 18, 25, 26],
    ],
}
# Per summand, sorted: its generators, its relations, then the ranks of its maps to (4, 4) from
# each of _WIDE_SOURCES. With the triples at (3, 3), these fix the ranks of all its maps.
_WIDE_SOURCES = [(2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (2, 2)]
_WIDE_SUMMANDS = {
    6: [[3, 2, 1, 0, 1, 1, 1, 1], [6, 4, 2, 1, 2, 2, 2, 2], [12, 7, 4, 4, 4, 5, 5, 5]],
    8: [
        [3, 2, 1, 0, 1, 1, 1, 1], [6, 3, 2, 2, 2, 3, 3, 3], [6, 4, 1, 2, 2, 2, 2, 2],
        [6, 4, 2, 2, 1, 2, 2, 2], [6, 4, 2, 2, 2, 2, 2, 2],
    ],
}


def _presentation(rows, cols, grades):
    s = mp.Slicer(return_type_only=True)(
        [[] for _ in rows] + cols,
        np.array([0] * len(rows) + [1] * len(cols), dtype=np.int32),
        np.array(rows + grades, dtype=np.float64),
    )
    s.minpres_degree = 0
    return s


def _sparse_presentation(k):
    return _presentation(_ROWS, _BASE + _EXTRA[k], [[3, 3]] * len(_BASE) + [[4, 4]] * len(_EXTRA[k]))


def _summary(summands):
    return [
        (
            part.get_dimensions().tolist(),
            [[int(i) for i in col] for col in part.get_boundaries()],
            np.asarray(part.get_filtrations()).tolist(),
        )
        for part in summands
    ]


def _map_rank(presentation, source, target):
    # Over GF(2): the span of the generators at source and the relations at target, modulo the latter.
    def rank(vectors):
        pivots = {}
        for vector in vectors:
            while vector and vector.bit_length() in pivots:
                vector ^= pivots[vector.bit_length()]
            if vector:
                pivots[vector.bit_length()] = vector
        return len(pivots)

    columns = list(enumerate(zip(*presentation)))
    generators = [1 << i for i, (dim, _, g) in columns if dim == 0 and g[0] <= source[0] and g[1] <= source[1]]
    relations = [
        sum(1 << i for i in boundary)
        for _, (dim, boundary, g) in columns
        if dim == 1 and g[0] <= target[0] and g[1] <= target[1]
    ]
    return rank(relations + generators) - rank(relations)


def test_no_decomposition_tables_installed():
    package = Path(mp.__file__).parent
    assert not (package / "lists_of_decompositions").exists()
    assert not list(package.rglob("transitions_reduced_*.bin"))


def test_exhaustive_decomposition():
    rows = [[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]
    shared = ([0, 0, 0, 1], [[], [], [], [0, 1, 2]], rows + [[3.0, 3.0]])
    for _ in range(2):
        two = _summary(mpo.aida(_sparse_presentation(2), sort=False))
        assert two == [
            shared,
            ([0, 0, 0, 1, 1], [[], [], [], [0, 1, 2], [0, 1]], rows + [[3.0, 3.0], [4.0, 4.0]]),
            ([0, 0, 0, 1, 1], [[], [], [], [0, 1, 2], [1]], rows + [[3.0, 3.0], [4.0, 4.0]]),
        ]
        four = _summary(mpo.aida(_sparse_presentation(4), sort=False))
        assert sorted(len(dims) for dims, _, _ in four) == [5, 11]


@pytest.mark.parametrize(("k", "step"), [(6, 1), (8, 1), (8, -1)], ids=["k6", "k8", "k8-reversed"])
def test_public_aida_searches_wide_dimensions(k, step):
    g = k + 1
    rows = [[2, 0]] * g + [[1, 1]] * g + [[0, 2]] * g
    cols = [[i, g + i, 2 * g + i] for i in range(g)] + _WIDE_BATCH[k][::step]
    s = _presentation(rows, cols, [[3, 3]] * g + [[4, 4]] * k)
    (presentation,) = _summary([s])
    # Without the search of GF(2)^k, AIDA returns a single summand.
    summands = _summary(mpo.aida(s))
    # Ranks do not depend on the bases AIDA returns, unlike the relations and the summand order.
    points = list(product(range(5), repeat=2))
    for u, v in product(points, repeat=2):
        if u[0] <= v[0] and u[1] <= v[1]:
            assert sum(_map_rank(part, u, v) for part in summands) == _map_rank(presentation, u, v)
    assert sorted(
        [part[0].count(0), part[0].count(1)] + [_map_rank(part, u, (4, 4)) for u in _WIDE_SOURCES]
        for part in summands
    ) == _WIDE_SUMMANDS[k]


def test_end_curves_exhaustive_decomposition():
    axes = [np.arange(5, dtype=np.float64)] * 2
    curves = _end_curves_interface.birth_curve_indices(
        _sparse_presentation(2).grid_squeeze(axes), [5, 5], aida_sort=False
    )
    lower = [[0, 5], [0, 2], [1, 5], [1, 1], [2, 2], [2, 0], [5, 1], [5, 0]]
    upper = [[0, 5], [0, 2], [1, 5], [1, 1], [2, 2], [2, 1], [2, 0], [5, 0]]
    assert [np.asarray(c).tolist() for c in curves] == [lower, upper, lower]


@pytest.mark.parametrize("name", ["birth", "death"])
def test_public_end_curves_search_dimension_six(name):
    # The fixture is already a minimal presentation: only birth curves call mpfree.
    if name == "birth" and not _mpfree_interface.available():
        pytest.skip("mpfree backend unavailable.")
    if name == "death" and not _end_curves_interface.death_available():
        pytest.skip("Persistence-Algebra backend unavailable.")
    rows = [[i + 1, 4 - i] for i in range(4) for _ in range(8)]
    alone = [j for j in range(len(rows)) if j not in _K6_REDUNDANT_SINGLETONS]
    cols = [[j] for j in alone] + [col for group in _K6_RELATIONS for col in group]
    grades = [[rows[j][0] + 1, rows[j][1] + 1] for j in alone]
    grades += [[i + 2, 4 - i] for i, group in enumerate(_K6_RELATIONS) for _ in group]
    curves = (birth_curves if name == "birth" else death_curves)(
        _presentation(rows, cols, grades),
        grid=[np.arange(11, dtype=np.float64)] * 2,
        coordinates=False,
        minpres_kwargs={"backend": "mpfree"},
    )
    assert sorted(np.asarray(c).tolist() for c in curves) == _K6_CURVES[name]


def test_unsupported_dimension_stays_partial():
    # Nine relations that AIDA can only split by searching GF(2)^9, beyond the
    # generated tables: the decomposition stays partial instead of failing.
    g = 5
    extra = [
        [3, 4, 5, 8, 11],
        [0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 14],
        [2, 3, 5, 9, 12],
        [4, 6, 9, 11, 12],
        [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14],
        [0, 1, 2, 5, 6, 7, 8, 9, 13],
        [0, 1, 2, 3, 4, 6, 8, 9, 11, 14],
        [1, 2, 3, 4, 6, 8, 11, 13],
        [0, 8, 9],
    ]
    rows = [[2, 0]] * g + [[1, 1]] * g + [[0, 2]] * g
    cols = [[b, g + b, 2 * g + b] for b in range(g)] + extra
    s = mp.Slicer(return_type_only=True)(
        [[] for _ in rows] + cols,
        np.array([0] * len(rows) + [1] * len(cols), dtype=np.int32),
        np.array(rows + [[3, 3]] * g + [[4, 4]] * len(extra), dtype=np.float64),
    )
    s.minpres_degree = 0
    (summand,) = mpo.aida(s)
    assert len(summand.get_dimensions()) == len(rows) + len(cols)
