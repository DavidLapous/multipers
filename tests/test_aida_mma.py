import sys

import numpy as np
import pytest

import multipers as mp
import multipers._aida_interface as _aida_interface

pytestmark = [
    pytest.mark.skipif(
        sys.platform.startswith("win"), reason="AIDA tests are skipped on Windows."
    ),
    pytest.mark.skipif(
        not _aida_interface.available(), reason="AIDA backend unavailable."
    ),
]

MMA_KWARGS = dict(nlines=12, n_jobs=1, ignore_warnings=True)
GRADES = [[0, 0], [1, 1]]
GRID = ([0.01, 0.2], [-1000.0, 0.0])


@pytest.fixture
def agg_pyplot():
    plt = pytest.importorskip("matplotlib.pyplot")
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    yield plt
    plt.close("all")
    plt.switch_backend(backend)


def _minpres(dtype, degree=1, grid=GRID):
    s = mp.Slicer(return_type_only=True, dtype=dtype)(
        [[] for _ in GRADES],
        np.full(len(GRADES), degree, dtype=np.int32),
        np.asarray(GRADES, dtype=dtype),
    )
    s._mark_minpres(degree)
    if grid is not None:
        s.filtration_grid = tuple(np.asarray(g, dtype=np.float64) for g in grid)
    return s


def _summands(module):
    return [
        (s.degree, s.get_birth_list().tolist(), s.get_death_list().tolist())
        for s in module
    ]


def _check_merge_oracle(split):
    singles = [mp.module_approximation(s, **MMA_KWARGS) for s in split]
    merged = mp.module_approximation(split, **MMA_KWARGS)
    non_empty = [m for m in singles if len(m)]
    assert type(merged) is type(non_empty[0])
    assert _summands(merged) == sum((_summands(m) for m in singles), [])
    np.testing.assert_array_equal(
        merged.box,
        [
            np.min([m.box[0] for m in non_empty], axis=0),
            np.max([m.box[1] for m in non_empty], axis=0),
        ],
    )
    return merged


@pytest.mark.parametrize(
    "dtype, grid",
    [(np.int32, GRID), (np.float32, GRID), (np.float64, None)],
    ids=["int32-squeezed", "float32-squeezed", "float64-physical"],
)
def test_aida_tuple_mma_merges_physical_summands(agg_pyplot, dtype, grid):
    split = tuple(mp.ops.aida(_minpres(dtype, grid=grid)))
    assert len(split) == 2
    merged = _check_merge_oracle(split)

    physical = GRADES if grid is None else [[0.01, -1000.0], [0.2, 0.0]]
    assert sorted(b for _, births, _ in _summands(merged) for b in births) == physical

    merged.plot()
    figure = agg_pyplot.gcf()
    figure.canvas.draw()
    assert figure.axes


def test_aida_tuple_mma_skips_empty_results_and_keeps_degrees():
    empty = mp.Slicer(return_type_only=True, dtype=np.int32)(
        [], np.empty(0, dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    )
    degree1 = tuple(mp.ops.aida(_minpres(np.int32, degree=1)))
    degree0 = tuple(mp.ops.aida(_minpres(np.int32, degree=0)))
    merged = _check_merge_oracle((empty, *degree1, empty, *degree0, empty))
    assert [d for d, _, _ in _summands(merged)] == [1, 1, 0, 0]

    all_empty = mp.module_approximation((empty, empty), **MMA_KWARGS)
    assert type(all_empty) is type(mp.module_approximation(empty, **MMA_KWARGS))
    assert len(all_empty) == 0
