import numpy as np
import pytest

import multipers as mp
from multipers.invariants import fibered_barcode, fibered_barcodes


def _simplextree():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 0.0])
    st.insert([1], [0.0, 0.0])
    st.insert([0, 1], [2.0, 2.0])
    return st


def _slicer(squeezed=False):
    s = mp.Slicer(_simplextree())
    return s.grid_squeeze() if squeezed else s


def _int32(vineyard=False):
    return mp.Slicer(return_type_only=True, dtype=np.int32, vineyard=vineyard)(
        [[], [], [0, 1]],
        np.array([0, 0, 1], dtype=np.int32),
        np.array([[0, 0], [0, 0], [2, 2]], dtype=np.int32),
    )


def _kcritical():
    # The edge is born at (2, 2) or (1, 3): on the stationary line its scalar duration drops to 1.
    return mp.Slicer(return_type_only=True, kcritical=True)(
        [[], [], [0, 1]],
        np.array([0, 0, 1], dtype=np.int32),
        [[[0.0, 0.0]], [[0.0, 0.0]], [[2.0, 2.0], [1.0, 3.0]]],
    )


# One Slicer per dispatch of persistence_on_lines: host scalar slices (float, vineyard), squeezed
# coordinates (1- and k-critical), and per-line host pushes (int32, its vineyard update, k-critical).
SLICERS = {
    "float": _slicer,
    "float_vine": lambda: mp.Slicer(_simplextree(), vineyard=True),
    "squeezed": lambda: _slicer(True),
    "int32": _int32,
    "int32_vine": lambda: _int32(True),
    "kcritical": _kcritical,
    "kcritical_squeezed": lambda: _kcritical().grid_squeeze(),
}
ONE_CRITICAL = [kind for kind in SLICERS if not kind.startswith("kcritical")]

# Degree-0 bars [t, 3t] (scalar duration 2t) and [t, inf] on each line: d=(.5,.5)
# has duration 4, d=(2,1) and the stationary d=(1,0) have duration 2.
BASEPOINTS = np.array([[-1.0, -1.0], [-1.0, -1.0], [-1.0, 5.0]])
DIRECTIONS = np.array([[0.5, 0.5], [2.0, 1.0], [1.0, 0.0]])
FINITE = ([[0.0, 0.0], [2.0, 2.0]], [[1.0, 0.0], [5.0, 2.0]], [[0.0, 5.0], [2.0, 5.0]])
ESSENTIAL = ([[0.0, 0.0], [np.inf, np.inf]], [[1.0, 0.0], [np.inf, np.inf]], [[0.0, 5.0], [np.inf, 5.0]])
DURATIONS = (4.0, 2.0, 2.0)
# Per-line directions, one nonunit direction broadcast to every basepoint, and the implicit diagonal.
LINES = {
    "batch": (BASEPOINTS, DIRECTIONS),
    "broadcast": (BASEPOINTS, DIRECTIONS[1]),
    "diagonal": (BASEPOINTS, None),
}


def _direction(directions, i):
    return directions if directions is None or directions.ndim == 1 else directions[i]


@pytest.mark.parametrize("kind", SLICERS)
@pytest.mark.parametrize("lines", LINES)
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("keep_inf", [False, True])
@pytest.mark.parametrize("min_persistence", [None, -np.inf, 0.0, 2.0, 4.0, np.inf])
def test_slicer_threshold_masks_line_bars_before_lifting(kind, lines, full, keep_inf, min_persistence):
    s = SLICERS[kind]()
    basepoints, directions = LINES[lines]
    kw = dict(full=full, keep_inf=keep_inf)
    unfiltered = s.persistence_on_lines(basepoints, directions, **kw)
    scalar = s.persistence_on_lines(basepoints, directions, keep_inf=keep_inf)
    batch = s.persistence_on_lines(basepoints, directions, min_persistence=min_persistence, **kw)
    assert len(batch) == len(unfiltered) == len(basepoints)
    for i, (expected_line, scalar_line) in enumerate(zip(unfiltered, scalar, strict=True)):
        direction = _direction(directions, i)
        single = s.persistence_on_line(basepoints[i], direction, min_persistence=min_persistence, **kw)
        for got_line in (batch[i], single):
            assert len(got_line) == len(expected_line) == 2
            for got, expected, bars in zip(got_line, expected_line, scalar_line, strict=True):
                if min_persistence is not None:
                    expected = expected[bars[:, 1] - bars[:, 0] > min_persistence]
                assert type(got) is type(expected) and got.dtype == expected.dtype
                assert got.shape == expected.shape and got.shape[1:] == ((2, 2) if full else (2,))
                np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("kind", SLICERS)
@pytest.mark.parametrize("min_persistence", [0.0, -np.inf])
def test_full_bar_survives_the_default_threshold(kind, min_persistence):
    s = SLICERS[kind]()
    kw = dict(full=True, keep_inf=False, min_persistence=min_persistence)
    expected = np.array([[[0.0, 0.0], [2.0, 2.0]]])
    (batch,) = fibered_barcodes(s, [[-1.0, -1.0]], [[1.0, 1.0]], degree=0, **kw)
    (batch_all,) = fibered_barcodes(s, [[-1.0, -1.0]], [[1.0, 1.0]], **kw)
    np.testing.assert_array_equal(batch, expected)
    np.testing.assert_array_equal(batch_all[0], expected)
    np.testing.assert_array_equal(fibered_barcode(s, [-1.0, -1.0], [1.0, 1.0], degree=0, **kw), expected)
    np.testing.assert_array_equal(fibered_barcode(s, [-1.0, -1.0], [1.0, 1.0], **kw)[0], expected)
    assert batch_all[1].shape == (0, 2, 2)


@pytest.mark.parametrize("kind", ONE_CRITICAL)
@pytest.mark.parametrize("keep_inf", [False, True])
@pytest.mark.parametrize("min_persistence", [-np.inf, 0.0, 1.5, 2.0, 3.0, 4.0, 10.0])
def test_threshold_reads_scalar_durations(kind, keep_inf, min_persistence):
    s = SLICERS[kind]()
    kw = dict(keep_inf=keep_inf, min_persistence=min_persistence)
    batch = fibered_barcodes(s, BASEPOINTS, DIRECTIONS, degree=0, full=True, **kw)
    direct = s.persistence_on_lines(BASEPOINTS, DIRECTIONS, full=True, keep_inf=keep_inf)
    scalar = s.persistence_on_lines(BASEPOINTS, DIRECTIONS, keep_inf=keep_inf)
    for i, got in enumerate(batch):
        expected = [ESSENTIAL[i]] if keep_inf else []
        if DURATIONS[i] > min_persistence:
            expected.append(FINITE[i])
        bars = scalar[i][0]
        keep = bars[:, 1] - bars[:, 0] > min_persistence
        assert got.shape == (len(expected), 2, 2)
        np.testing.assert_array_equal(got, direct[i][0][keep])
        np.testing.assert_array_equal(np.sort(got, axis=0), np.sort(np.reshape(expected, (-1, 2, 2)), axis=0))
        one = fibered_barcode(s, BASEPOINTS[i], DIRECTIONS[i], degree=0, full=True, **kw)
        np.testing.assert_array_equal(one, got)


@pytest.mark.parametrize("kind", SLICERS)
def test_threshold_reads_any_real_scalar(kind):
    torch = pytest.importorskip("torch")
    s = SLICERS[kind]()
    expected = s.persistence_on_lines(BASEPOINTS, DIRECTIONS, full=True, min_persistence=3.0)
    for threshold in (3, np.float32(3.0), torch.tensor(3.0)):
        got = s.persistence_on_lines(BASEPOINTS, DIRECTIONS, full=True, min_persistence=threshold)
        for got_line, expected_line in zip(got, expected, strict=True):
            for bars, want in zip(got_line, expected_line, strict=True):
                assert type(bars) is type(want) and bars.dtype == want.dtype
                np.testing.assert_array_equal(bars, want)
    got = fibered_barcode(s, [-1.0, -1.0], [2.0, 2.0], degree=0, keep_inf=False, min_persistence=torch.tensor(0.8))
    np.testing.assert_array_equal(got, [[0.5, 1.5]])


@pytest.mark.parametrize("kind", SLICERS)
def test_empty_full_barcodes_keep_point_shape(kind):
    s = SLICERS[kind]()
    kw = dict(full=True, min_persistence=np.inf)
    for barcode in fibered_barcodes(s, BASEPOINTS, DIRECTIONS, **kw):
        assert [bars.shape for bars in barcode] == [(0, 2, 2), (0, 2, 2)]
    assert [bars.shape for bars in fibered_barcodes(s, BASEPOINTS, DIRECTIONS, degree=0, **kw)] == [(0, 2, 2)] * 3
    assert fibered_barcode(s, BASEPOINTS[1], DIRECTIONS[1], degree=1, full=True).shape == (0, 2, 2)


def test_torch_squeezed_threshold_keeps_values_and_gradients():
    torch = pytest.importorskip("torch")
    grid = [torch.tensor(axis, requires_grad=True) for axis in _slicer(True).filtration_grid]
    s = _slicer().grid_squeeze(grid)

    def run(mode):
        bp = torch.tensor(BASEPOINTS, requires_grad=True)
        dr = torch.tensor(DIRECTIONS, requires_grad=True)
        kw = dict(full=True, keep_inf=False)
        if mode == "wrapper":
            out = fibered_barcodes(s, bp, dr, degree=0, min_persistence=3.0, **kw)
        elif mode == "slicer":
            out = tuple(b[0] for b in s.persistence_on_lines(bp, dr, min_persistence=3.0, **kw))
        else:  # Unfiltered, the threshold omitted or None, then sliced by hand.
            threshold = {} if mode == "omitted" else dict(min_persistence=None)
            out = s.persistence_on_lines(bp, dr, **kw, **threshold)
            out = tuple(b[0][: int(d > 3.0)] for b, d in zip(out, DURATIONS, strict=True))
        assert [tuple(o.shape) for o in out] == [(1, 2, 2), (0, 2, 2), (0, 2, 2)]
        assert all(o.dtype == torch.float64 for o in out)
        flat = torch.cat([o.reshape(-1) for o in out])
        return (flat, *torch.autograd.grad(flat.sum(), (bp, dr, *grid)))

    expected = run("omitted")
    for mode in ("none", "slicer", "wrapper"):
        for got, want in zip(run(mode), expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_unsqueezed_float_full_still_rejects_a_tracked_torch_line():
    torch = pytest.importorskip("torch")
    s = _slicer()
    bp = torch.tensor(BASEPOINTS, requires_grad=True)
    dr = torch.tensor(DIRECTIONS, requires_grad=True)
    for min_persistence in (None, 3.0):
        kw = dict(full=True, min_persistence=min_persistence)
        with pytest.warns(Warning), pytest.raises(RuntimeError, match="requires grad"):
            s.persistence_on_lines(bp, dr, **kw)
        with pytest.warns(Warning), pytest.raises(RuntimeError, match="requires grad"):
            s.persistence_on_line(bp[0], dr[0], **kw)
    with pytest.warns(Warning), pytest.raises(RuntimeError, match="requires grad"):
        fibered_barcodes(s, bp, dr, degree=0, full=True)
    with pytest.warns(Warning), pytest.raises(RuntimeError, match="requires grad"):
        fibered_barcode(s, bp[0], dr[0], full=True)
    # Line parameters need no lift: they stay host bars, filtered on the host.
    with pytest.warns(Warning):
        got = fibered_barcodes(s, bp, dr, degree=0, keep_inf=False, min_persistence=3.0)
    assert all(isinstance(bars, np.ndarray) for bars in got)
    assert [bars.shape for bars in got] == [(1, 2), (0, 2), (0, 2)]


def test_host_full_reads_a_gradient_line_like_the_direct_api():
    torch = pytest.importorskip("torch")
    s = _int32()
    bp = torch.tensor([-1.0, -1.0], requires_grad=True)
    direction = torch.tensor([2.0, 2.0], requires_grad=True)
    with pytest.warns(Warning):
        direct = s.persistence_on_line(bp, direction, full=True, keep_inf=False)[0]
    with pytest.warns(Warning):
        got = fibered_barcode(s, bp, direction, degree=0, full=True, keep_inf=False)
    assert type(got) is type(direct) and got.dtype == direct.dtype
    np.testing.assert_array_equal(got, direct)
    np.testing.assert_array_equal(got, [[[0.0, 0.0], [2.0, 2.0]]])


@pytest.mark.parametrize("full", [False, True])
def test_jax_eager_squeezed_threshold_matches_masked_direct(full):
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    s = _slicer().grid_squeeze([jnp.asarray(axis) for axis in _slicer(True).filtration_grid])
    bp, dr = jnp.asarray(BASEPOINTS), jnp.asarray(DIRECTIONS)
    got = fibered_barcodes(s, bp, dr, degree=0, full=full, min_persistence=3.0)
    unfiltered = s.persistence_on_lines(bp, dr, full=full)
    scalar = s.persistence_on_lines(bp, dr)
    for bars, expected, line in zip(got, unfiltered, scalar, strict=True):
        expected = expected[0][line[0][:, 1] - line[0][:, 0] > 3.0]
        assert isinstance(bars, jax.Array) and bars.dtype == expected.dtype
        np.testing.assert_array_equal(bars, expected)
    assert [bars.shape[0] for bars in got] == [2, 1, 1]  # The essential bar and, on line 0, the long one.
