import numpy as np
import pytest

import multipers as mp
from multipers.array_api import to_numpy
from multipers.ops import minimal_presentation


def _atoms(sm):
    out = {}
    points, weights = map(to_numpy, sm)
    for point, weight in zip(points.tolist(), weights.tolist()):
        out[tuple(point)] = out.get(tuple(point), 0) + int(weight)
    return {point: weight for point, weight in out.items() if weight}


def _slicer():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 0.0])
    st.insert([1], [0.0, 0.0])
    st.insert([0, 1], [2.0, 2.0])
    return mp.Slicer(st)


def _resolutions():
    res = minimal_presentation(_slicer(), degree=0, full_resolution=True)
    assert res.is_minres
    return {"resolution": res, "squeezed": res.grid_squeeze()}


@pytest.mark.parametrize("kind", ["resolution", "squeezed"])
@pytest.mark.parametrize(
    "n, expected",
    [(2, {(0, 0): 2}), (3, {(0, 0): 2, (2, 2): -1})],
)
def test_generator_atoms_stay_on_the_requested_grid(kind, n, expected):
    grid = (np.arange(n, dtype=float),) * 2
    s = _resolutions()[kind]
    (coordinate,) = mp.signed_measure(s, degree=0, invariant="hilbert", grid=grid, coordinate_measure=True)
    (physical,) = mp.signed_measure(s, degree=0, invariant="hilbert", grid=grid)
    assert _atoms(coordinate) == expected
    assert _atoms(physical) == {tuple(map(float, p)): w for p, w in expected.items()}


@pytest.mark.parametrize("kind", ["resolution", "squeezed"])
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("coordinate_measure", [False, True])
@pytest.mark.parametrize("mass_default", [None, "inf", [0.5, 0.5], [1.5, 1.5]])
def test_resolution_matches_ordinary_hilbert(kind, n, coordinate_measure, mass_default):
    grid = (np.arange(n, dtype=float),) * 2
    kw = dict(degree=0, grid=grid, coordinate_measure=coordinate_measure, mass_default=mass_default)
    (ordinary,) = mp.signed_measure(_slicer(), invariant="hilbert", **kw)
    (resolution,) = mp.signed_measure(_resolutions()[kind], invariant="hilbert", **kw)
    assert _atoms(resolution) == _atoms(ordinary)


@pytest.mark.parametrize("coordinate_measure", [False, True])
@pytest.mark.parametrize("mass_default", [None, [4.5, 2.0]])
def test_indexed_sentinels_in_a_resolution(coordinate_measure, mass_default):
    # Indexed -1 is -inf and reads at index 0; indexed -2 is +inf and leaves the grid.
    s = mp.slicer._from_squeezed_packed(
        np.array([0, 0, 0], np.uint64),
        np.array([], np.uint32),
        np.array([0, 0], np.int32),
        np.array([[-1, 0], [0, -2]], np.int32),
        np.array([2, 2], np.uint64),
    )
    s.filtration_grid = (np.array([4.0, 5.0]), np.array([0.0, 1.0]))
    resolution = s.copy()
    resolution._mark_minpres(0, is_minres=True)
    kw = dict(degree=0, coordinate_measure=coordinate_measure, mass_default=mass_default)
    got = _atoms(mp.signed_measure(resolution, **kw)[0])
    assert got == _atoms(mp.signed_measure(s, **kw)[0])
    if mass_default is None:
        assert got == ({(0, 0): 1} if coordinate_measure else {(4.0, 0.0): 1})
