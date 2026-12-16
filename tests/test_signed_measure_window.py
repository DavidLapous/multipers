import numpy as np
import pytest

import multipers as mp
from multipers.array_api import to_numpy
from multipers.point_measure import zero_out_sm

DEGREES = [None, 0]  # Euler, degree-0 Hilbert


def _atoms(sm):
    points, weights = map(to_numpy, sm)
    return {tuple(p): int(w) for p, w in zip(points.tolist(), weights.tolist())}


def _box(birth, corner):
    (a, b), (c, d) = birth, corner
    return {(a, b): 1, (c, b): -1, (a, d): -1, (c, d): 1}


def _vertices(kind, *grades, grid=None):
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=np.float64)
    for i, grade in enumerate(grades):
        st.insert([i], grade)
    if kind == "tree":
        return st if grid is None else st.grid_squeeze(grid)
    s = mp.Slicer(st)
    return s if kind == "slicer" else s.grid_squeeze(grid)


@pytest.mark.parametrize("kind", ["tree", "slicer", "squeezed"])
@pytest.mark.parametrize("degree", DEGREES)
@pytest.mark.parametrize(
    "mass_default, expected",
    [
        ([3, 10], {}),
        ([4, 10], {}),
        ([5, 7], {}),
        ([4.5, 9.25], _box((4.0, 7.0), (4.5, 9.25))),
    ],
)
def test_window_is_half_open(kind, degree, mass_default, expected):
    (sm,) = mp.signed_measure(
        _vertices(kind, [4.0, 7.0]), degree=degree, mass_default=mass_default
    )
    assert _atoms(sm) == expected
    assert to_numpy(sm[1]).dtype.kind == "i"


@pytest.mark.parametrize("kind", ["tree", "squeezed"])
@pytest.mark.parametrize("degree", DEGREES)
@pytest.mark.parametrize("x", [10.0, -20.0])
@pytest.mark.parametrize(
    "shift, corner",
    [("auto", (2, 2)), ((10, 35), (1, 1)), ((5, 40), (1, 1)), ((0, 40), None)],
)
def test_coordinate_cutoff_is_first_index_at_or_past(kind, degree, x, shift, corner):
    grid = ([x, x + 10], [30.0, 40.0])
    mass_default = shift if shift == "auto" else [x + shift[0], shift[1]]
    (sm,) = mp.signed_measure(
        _vertices(kind, [x, 30.0], grid=grid),
        degree=degree,
        coordinate_measure=True,
        mass_default=mass_default,
    )
    assert _atoms(sm) == ({} if corner is None else _box((0, 0), corner))


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
@pytest.mark.parametrize("kind", ["tree", "squeezed"])
@pytest.mark.parametrize("coordinate_measure", [False, True])
@pytest.mark.parametrize("mass_default", [[2.5, 8.5], "auto", "inf"])
def test_codes_past_the_grid_have_no_effect(
    dtype, kind, coordinate_measure, mass_default
):
    grid = tuple(np.array(axis, dtype=dtype) for axis in ([1, 2], [6, 7]))
    (sm,) = mp.signed_measure(
        _vertices(kind, [4.0, 7.0], grid=grid),
        mass_default=mass_default,
        coordinate_measure=coordinate_measure,
    )
    assert _atoms(sm) == {}


@pytest.mark.parametrize("degree", DEGREES)
@pytest.mark.parametrize(
    "mass_default, corner",
    [([2.5, 8.5], (2.5, 8.5)), ("auto", (1.1 * 2 - 0.1 * 1, 1.1 * 7 - 0.1 * 6))],
)
def test_integer_grid_keeps_fractional_cutoff(degree, mass_default, corner):
    grid = tuple(np.array(axis, dtype=np.int32) for axis in ([1, 2], [6, 7]))
    s = _vertices("squeezed", [2.0, 7.0], grid=grid)
    (physical,) = mp.signed_measure(s, degree=degree, mass_default=mass_default)
    (coordinate,) = mp.signed_measure(
        s, degree=degree, mass_default=mass_default, coordinate_measure=True
    )
    assert _atoms(physical) == _box((2, 7), corner)
    assert _atoms(coordinate) == _box((1, 1), (2, 2))


@pytest.mark.parametrize("face, expected", [(3, 0), (4, 0), (5, 1)])
def test_indexed_below_grid_vertex_respects_window(face, expected):
    # Indexed code -1 is -inf: Euler clamps it to index 0 before the cutoff, like Hilbert.
    s = mp.slicer._from_squeezed_packed(
        np.array([0, 0], np.uint64),
        np.array([], np.uint32),
        np.array([0], np.int32),
        np.array([[-1, 0]], np.int32),
        np.array([2, 2], np.uint64),
    )
    s.filtration_grid = (np.array([4.0, 5.0]), np.array([0.0, 1.0]))
    euler, hilbert, coordinate = (
        _atoms(mp.signed_measure(s, degree=d, mass_default=[face, 2], coordinate_measure=c)[0])
        for d, c in [(None, False), (0, False), (None, True)]
    )

    def cumulative(atoms, point):
        return sum(w for p, w in atoms.items() if all(np.less_equal(p, point)))

    assert euler == hilbert
    assert coordinate == (_box((0, 0), (1, 2)) if expected else {})
    assert cumulative(euler, (min(face, 4), 1)) == expected
    assert cumulative(coordinate, (0, 1)) == expected


def test_zero_out_sm_drops_births_outside_window():
    sm = zero_out_sm(np.array([[4, 7], [1, 2]]), np.array([1, 1]), [3, 10.5])
    assert _atoms(sm) == _box((1, 2), (3, 10.5))


def test_zero_out_sm_keeps_torch_cutoff_gradient():
    torch = pytest.importorskip("torch")
    pts = torch.tensor([[1.0, 2.0]], requires_grad=True)
    cutoff = torch.tensor([3.0, 4.0], requires_grad=True)
    new_pts, _ = zero_out_sm(pts, torch.tensor([1]), cutoff)
    new_pts.sum().backward()
    assert cutoff.grad.tolist() == pts.grad.tolist()[0] == [2.0, 2.0]


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("kind", ["tree", "slicer"])
@pytest.mark.parametrize("degree", DEGREES)
def test_torch_grid_window_keeps_device_and_gradient(device, kind, degree):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    grid = [
        torch.tensor(axis, device=device, requires_grad=True)
        for axis in ([1.0, 4.0], [2.0, 7.0])
    ]
    ((points, weights),) = mp.signed_measure(
        _vertices(kind, [1.0, 2.0], [4.0, 7.0]),
        degree=degree,
        grid=grid,
        mass_default=[3.0, 10.0],
    )
    assert points.device == grid[0].device
    assert _atoms((points, weights)) == _box((1.0, 2.0), (3.0, 10.0))
    points.sum().backward()
    assert [axis.grad.tolist() for axis in grid] == [[2.0, 0.0], [2.0, 0.0]]
