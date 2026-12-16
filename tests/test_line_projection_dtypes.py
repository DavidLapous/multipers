"""Line projections read real times decoded from grid axes promoted to their common dtype.

Native and NumPy geometric line times are computed in double and read in the result dtype of the line and the
physical grades, float64 for integers; Torch and JAX compute them in their own result dtype.
"""

import numpy as np
import pytest

import multipers as mp
from multipers.grids import evaluate_in_grid, sm_in_grid

INT32_MAX = np.iinfo(np.int32).max
INT64_MAX = np.iinfo(np.int64).max
INT32_MIN = np.iinfo(np.int32).min


def _slicer(dtype, grades, boundaries=None, kcritical=False):
    boundaries = [[]] * len(grades) if boundaries is None else boundaries
    grades = np.ascontiguousarray(grades, dtype=dtype)
    slicer_type = mp.Slicer(return_type_only=True, dtype=dtype, kcritical=kcritical)
    dims = np.asarray([max(len(row) - 1, 0) for row in boundaries], dtype=np.int32)
    return slicer_type(boundaries, dims, grades[:, None, :] if kcritical else grades)


def _sorted(bars):
    bars = np.asarray(bars)
    return bars[np.lexsort(bars.T[::-1])]


# Along the origin line of direction (2, 4), the vertices arrive at -2 and -0.5 and the edge at 0.75.
_GRADES = [[-4, -12], [-1, -4], [0, 3]]
_BOUNDARIES = [[], [], [0, 1]]


@pytest.mark.parametrize("line_dtype", [np.float64, np.int32])
@pytest.mark.parametrize("squeeze", [False, True])
def test_integer_line_push_reads_real_times(squeeze, line_dtype):
    slicer = _slicer(np.int32, [[1, 0]])
    if squeeze:
        slicer = slicer.grid_squeeze()
        assert all(axis.dtype == np.int32 for axis in slicer.filtration_grid)
    line = np.zeros(2, line_dtype), np.array([2, 1], line_dtype)
    (on_line,) = slicer.persistence_on_line(*line)
    (bars,) = slicer.push_to_line(*line).compute_persistence()
    (again,) = slicer.get_barcode()
    for current in (on_line, bars, again):
        assert current.dtype == np.float64
        np.testing.assert_array_equal(current, [[0.5, np.inf]])


def test_explicit_slices_keep_their_scalar():
    slicer = _slicer(np.int32, [[1, 0]])
    (bars,) = slicer.compute_persistence(np.array([3], dtype=np.int32))
    assert bars.dtype == np.int32
    np.testing.assert_array_equal(bars, [[3, INT32_MAX]])
    slicer.initialize_persistence_computation(one_filtration=np.array([0.25]))
    (bars,) = slicer.get_barcode()
    assert bars.dtype == np.float64
    np.testing.assert_array_equal(bars, [[0.25, np.inf]])
    slicer.push_to_line([0.0, 0.0], [2.0, 1.0]).compute_persistence()
    np.testing.assert_array_equal(slicer.get_barcode()[0], [[0.5, np.inf]])


@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize("squeeze", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.float64])
def test_line_barcodes_of_small_complex(dtype, squeeze, kcritical):
    slicer = _slicer(dtype, _GRADES, _BOUNDARIES, kcritical)
    if squeeze:
        slicer = slicer.grid_squeeze()
    basepoint = np.zeros(2)
    full = []
    for scale in (1, 2):
        direction = scale * np.array([2.0, 4.0])
        h0, h1 = slicer.persistence_on_line(basepoint, direction)
        assert h0.dtype == np.float64 and h1.shape == (0, 2)
        np.testing.assert_array_equal(_sorted(h0), np.array([[-2, np.inf], [-0.5, 0.75]]) / scale)
        finite = slicer.persistence_on_line(basepoint, direction, keep_inf=False)[0]
        np.testing.assert_array_equal(finite, [[-0.5 / scale, 0.75 / scale]])
        full.append(_sorted(slicer.persistence_on_line(basepoint, direction, full=True)[0].reshape(-1, 4)))
    # Endpoints in the parameter space do not depend on the direction's scale.
    np.testing.assert_array_equal(full[0], [[-4, -8, np.inf, np.inf], [-1, -2, 1.5, 3]])
    np.testing.assert_array_equal(full[1], full[0])


@pytest.mark.parametrize("swap", [False, True])
def test_mixed_grid_matches_physical_slicer(swap):
    grades = np.array([[0.0, 0.75]])
    axes = [np.array([0, 2], dtype=np.int32), np.array([0.75, 1.25])]
    if swap:
        grades, axes = grades[:, ::-1], axes[::-1]
    physical = _slicer(np.float64, grades)
    (expected,) = physical.persistence_on_line(np.zeros(2), np.ones(2))
    np.testing.assert_array_equal(expected, [[0.75, np.inf]])

    squeezed = physical.grid_squeeze()  # exact, homogeneous float64 axes
    squeezed.filtration_grid = axes
    decoded = squeezed.get_filtrations(unsqueeze=True)
    assert decoded.dtype == np.float64
    np.testing.assert_array_equal(decoded, grades)
    (on_line,) = squeezed.persistence_on_line(np.zeros(2), np.ones(2))
    (pushed,) = squeezed.push_to_line(np.zeros(2), np.ones(2)).compute_persistence()
    for bars in (on_line, pushed, squeezed.get_barcode()[0]):
        assert bars.dtype == np.float64
        np.testing.assert_array_equal(bars, expected)


@pytest.mark.parametrize("swap", [False, True])
def test_mixed_integer_grid_keeps_sentinels(swap):
    # The int32 extremes are infinities: once promoted with an int64 axis, they are int64 extremes, not finite codes.
    int32, int64 = np.iinfo(np.int32), np.iinfo(np.int64)
    axes = [np.array([int32.min, 1, int32.max], dtype=np.int32), np.array([0, 1, 3], dtype=np.int64)]
    rows = [[int64.min, 0], [1, 1], [int64.max, 3]]
    if swap:
        axes, rows = axes[::-1], [row[::-1] for row in rows]
    squeezed = _slicer(np.float64, [[0, 0], [1, 1], [2, 2]], [[], [], [0, 1]]).grid_squeeze()
    squeezed.filtration_grid = axes
    decoded = squeezed.get_filtrations(unsqueeze=True)
    assert decoded.dtype == np.int64
    np.testing.assert_array_equal(decoded, rows)
    # The edge stays at +inf, so it never kills the vertex arriving at 1.
    line = np.zeros(2), np.ones(2)
    on_line = squeezed.persistence_on_line(*line)[0]
    pushed = squeezed.push_to_line(*line).compute_persistence()[0]
    for bars in (on_line, pushed, squeezed.get_barcode()[0]):
        assert bars.dtype == np.float64
        np.testing.assert_array_equal(_sorted(bars), [[0, np.inf], [1, np.inf]])


@pytest.mark.parametrize("line_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("squeeze", [False, True])
def test_float32_grades_read_line_times_in_the_line_dtype(squeeze, line_dtype):
    if squeeze:
        slicer = _slicer(np.float64, [[1, 0]]).grid_squeeze()
        slicer.filtration_grid = [np.array([1], dtype=np.float32), np.array([0], dtype=np.float32)]
    elif np.dtype(np.float32) in {np.dtype(d) for d in mp.slicer.available_dtype}:
        slicer = _slicer(np.float32, [[1, 0]])
    else:
        pytest.skip("float32 grades are not enabled")
    # The vertex (1, 0) arrives at (1 - b) / 3, computed in double and read in the line dtype: from b = 0.1, a float32
    # line reads 0.3, not the 0.29999998 of float32 arithmetic.
    basepoints = np.array([[0.1, 0], [-1, 0]], dtype=line_dtype)
    direction = np.array([3, 1], dtype=line_dtype)
    times = ((1 - basepoints[:, 0].astype(np.float64)) / 3).astype(line_dtype)
    expected = [[[times[0], np.inf]], [[times[1], np.inf]]]
    batch = slicer.persistence_on_lines(basepoints, direction)
    (on_line,) = slicer.persistence_on_line(basepoints[0], direction)
    (full,) = slicer.persistence_on_line(basepoints[0], direction, full=True)
    (pushed,) = slicer.push_to_line(basepoints[0], direction).compute_persistence()
    for bars, values in ((batch[0][0], expected[0]), (batch[1][0], expected[1]), (on_line, expected[0]),
                         (pushed, expected[0]), (slicer.get_barcode()[0], expected[0])):
        assert bars.dtype == line_dtype
        np.testing.assert_array_equal(bars, values)
    assert full.dtype == line_dtype
    np.testing.assert_array_equal(full, [[basepoints[0] + times[0] * direction, [np.inf, np.inf]]])
    # The implicit diagonal promotes nothing: along it, the vertex arrives at 1 - b.
    (implicit,) = slicer.persistence_on_line(basepoints[0], full=True)
    arrival = line_dtype(1 - basepoints[0, 0].astype(np.float64))
    assert implicit.dtype == line_dtype
    np.testing.assert_array_equal(implicit, [[basepoints[0] + arrival, [np.inf, np.inf]]])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_torch_float32_grid_line_keeps_scalar_and_gradient(device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    squeezed = _slicer(np.float64, [[1, 0]]).grid_squeeze()
    first = torch.tensor([1.0], dtype=torch.float32, device=device, requires_grad=True)
    squeezed.filtration_grid = (first, torch.tensor([0.0], dtype=torch.float32, device=device))
    line = torch.zeros(2, dtype=torch.float32, device=device), torch.tensor([3.0, 1.0], device=device)
    (bars,) = squeezed.persistence_on_line(*line)
    assert bars.dtype == torch.float32 and bars.device == first.device
    torch.testing.assert_close(bars.detach().cpu(), torch.tensor([[1 / 3, torch.inf]]))
    bars[0, 0].backward()
    torch.testing.assert_close(first.grad.cpu(), torch.tensor([1 / 3]))


def test_jax_float32_grid_line_keeps_scalar_and_gradient():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    squeezed = _slicer(np.float64, [[1, 0]]).grid_squeeze()
    line = jnp.zeros(2, dtype=jnp.float32), jnp.asarray([3.0, 1.0], dtype=jnp.float32)

    def birth(axis):
        squeezed.filtration_grid = (axis, jnp.zeros(1, dtype=jnp.float32))
        return squeezed.persistence_on_line(*line)[0][0, 0]

    axis = jnp.ones(1, dtype=jnp.float32)
    assert birth(axis).dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(birth(axis)), np.float32(1 / 3))
    np.testing.assert_allclose(np.asarray(jax.grad(birth)(axis)), [np.float32(1 / 3)])


def test_mixed_torch_grid_line_gradient():
    torch = pytest.importorskip("torch")
    squeezed = _slicer(np.float64, [[0.0, 0.75]]).grid_squeeze()
    real = torch.tensor([0.75, 1.25], dtype=torch.float64, requires_grad=True)
    squeezed.filtration_grid = (torch.tensor([0, 2], dtype=torch.int32), real)
    line = torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
    (bars,) = squeezed.persistence_on_line(*line)
    assert bars.dtype == torch.float64
    torch.testing.assert_close(bars.detach(), torch.tensor([[0.75, torch.inf]], dtype=torch.float64))
    bars[0, 0].backward()
    torch.testing.assert_close(real.grad, torch.tensor([1.0, 0.0], dtype=torch.float64))


def test_mixed_torch_grid_stateful_line_dtype():
    torch = pytest.importorskip("torch")
    # Torch promotes int32 and float32 axes to float32 (NumPy would give float64): both projections read float32, also
    # from a NumPy line, since the grid owns the dtype.
    squeezed = _slicer(np.float64, [[0.0, 0.75]]).grid_squeeze()
    squeezed.filtration_grid = (
        torch.tensor([0, 2], dtype=torch.int32), torch.tensor([0.75, 1.25], dtype=torch.float32)
    )
    line = torch.zeros(2, dtype=torch.float32), torch.ones(2, dtype=torch.float32)
    (stateless,) = squeezed.persistence_on_line(*line)
    (stateful,) = squeezed.push_to_line(*line).compute_persistence()
    (from_numpy,) = squeezed.push_to_line(*(x.numpy() for x in line)).compute_persistence()
    assert stateless.dtype == torch.float32
    for bars in (stateful, from_numpy, squeezed.get_barcode()[0]):
        assert bars.dtype == np.float32
        np.testing.assert_array_equal(bars, stateless.numpy())


def test_torch_double_line_reads_integer_grid_exactly():
    torch = pytest.importorskip("torch")
    # 2**24 + 1 is an int32 grade but no float32: a float64 line reads it in float64, not in the default real.
    big = 2**24 + 1
    squeezed = _slicer(np.float64, [[1, 0]]).grid_squeeze()
    squeezed.filtration_grid = (torch.tensor([big], dtype=torch.int32), torch.tensor([0], dtype=torch.int32))
    line = torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64)
    (bars,) = squeezed.persistence_on_line(*line)
    (full,) = squeezed.persistence_on_line(*line, full=True)
    assert bars.dtype == full.dtype == torch.float64
    np.testing.assert_array_equal(bars.numpy(), [[big, np.inf]])
    np.testing.assert_array_equal(full.numpy(), [[[big, big], [np.inf, np.inf]]])


def test_evaluate_in_grid_promotes_axes():
    pts = np.array([[0, 1], [INT64_MAX, 0]])
    mixed = (np.array([0, 2], dtype=np.int32), np.array([0.75, 1.25]))
    out = evaluate_in_grid(pts, mixed)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[0, 1.25], [np.inf, 0.75]])
    out = evaluate_in_grid(pts, mixed[::-1])
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, [[0.75, 2], [np.inf, 0]])
    assert evaluate_in_grid(np.empty((0, 2), dtype=np.int64), mixed).dtype == np.float64
    # Integer infinity sentinels of an axis stay signed infinities once promoted.
    signed = np.array([np.iinfo(np.int32).min, 0, INT32_MAX], dtype=np.int32)
    out = evaluate_in_grid(np.array([[0, 0], [2, 1]]), (signed, mixed[1]))
    np.testing.assert_array_equal(out, [[-np.inf, 0.75], [np.inf, 1.25]])
    # Integer grids keep the integer sentinel convention.
    out = evaluate_in_grid(pts, (mixed[0], mixed[0]))
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, [[0, 2], [INT32_MAX, 0]])
    # Signed infinities follow the promoted dtype.
    np.testing.assert_array_equal(mp.slicer._grid_values(np.array([[-1, 2]]), mixed), [[-np.inf, np.inf]])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_evaluate_in_grid_mixed_torch_axes(device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dtype = torch.float32 if device == "mps" else torch.float64
    real = torch.tensor([0.75, 1.25], dtype=dtype, device=device, requires_grad=True)
    grid = (torch.tensor([0, 2], dtype=torch.int32, device=device), real)
    pts = torch.tensor([[1, 0], [torch.iinfo(torch.int64).max, 1]], device=device)
    out = evaluate_in_grid(pts, grid)
    assert out.dtype == dtype and out.device == real.device
    torch.testing.assert_close(out.detach().cpu(), torch.tensor([[2, 0.75], [torch.inf, 1.25]], dtype=dtype))
    out[:, 1].sum().backward()
    torch.testing.assert_close(real.grad.cpu(), torch.ones(2, dtype=dtype))


def test_evaluate_in_grid_mixed_jax_axes():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    import multipers.array_api.jax as jax_api

    pts = jnp.asarray([[1, 0], [1, 1]])
    integer = jnp.asarray([0, 2], dtype=jnp.int32)
    real = jnp.asarray([0.75, 1.25])
    out = evaluate_in_grid(pts, (integer, real))
    assert out.dtype == jnp.result_type(integer, real)
    assert jax_api.device(out).platform == "cpu"
    np.testing.assert_array_equal(np.asarray(out), [[2, 0.75], [2, 1.25]])
    grad = jax.grad(lambda axis: evaluate_in_grid(pts, (integer, axis))[:, 1].sum())(real)
    np.testing.assert_array_equal(np.asarray(grad), [1, 1])


# Sentinels on an int32 axis: index 0 is -inf, index 2 is +inf.
_SIGNED = np.array([INT32_MIN, 1, INT32_MAX], dtype=np.int32)
_RANK_PTS = np.array([[0, 1, 3, 2], [2, 0, 1, 1]])  # births, then deaths; a death at an axis length is +inf


@pytest.mark.parametrize("swap", [False, True])
def test_mass_default_and_rank_decode_sentinels_before_promotion(swap):
    axes, mass = [_SIGNED, np.array([0.5, 1.5])], np.array([7.5, 9.0])
    pts = np.array([[3, 2], [2, 0], [0, 1]])
    rank_pts = np.vstack([_RANK_PTS, [3, 2, 3, 3]])
    expected = np.array([[7.5, 9], [np.inf, 0.5], [-np.inf, 1.5]])
    rank = np.array([[-np.inf, 1.5, np.inf, np.inf], [np.inf, 0.5, 1, 1.5], [7.5, 9, np.inf, 9]])
    if swap:
        axes, mass, pts, expected = axes[::-1], mass[::-1], pts[:, ::-1], expected[:, ::-1]
        rank_pts, rank = rank_pts[:, [1, 0, 3, 2]], rank[:, [1, 0, 3, 2]]
    out = evaluate_in_grid(pts, axes, mass_default=mass)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, expected)
    coords, _ = sm_in_grid(rank_pts[:2], np.ones(2), axes)
    assert coords.dtype == np.float64
    np.testing.assert_array_equal(coords, rank[:2])
    # A death axis is extended by its own infinity, then by the mass value.
    coords, _ = sm_in_grid(rank_pts[2:], np.ones(1), axes, mass_default=mass)
    np.testing.assert_array_equal(coords, rank[2:])


def test_integer_grids_keep_integer_sentinels():
    int64 = np.iinfo(np.int64)
    pts = np.array([[3, 3], [0, 2]])
    # The output keeps the axes' scalar: floating mass infinities become its extremes.
    out = evaluate_in_grid(pts, (_SIGNED, _SIGNED), mass_default=np.array([np.inf, -np.inf]))
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, [[INT32_MAX, INT32_MIN], [INT32_MIN, INT32_MAX]])
    out = evaluate_in_grid(
        np.array([[3, 2], [0, 1]]), (_SIGNED, np.array([0, 4])), mass_default=np.array([INT32_MAX, INT32_MIN], np.int32)
    )
    assert out.dtype == np.int64
    np.testing.assert_array_equal(out, [[int64.max, int64.min], [int64.min, 4]])
    coords, _ = sm_in_grid(_RANK_PTS[:1], np.ones(1), (_SIGNED, _SIGNED))
    assert coords.dtype == np.int32
    np.testing.assert_array_equal(coords, [[INT32_MIN, 1, INT32_MAX, INT32_MAX]])
    # Coordinates keep their own dtype, so its maximum still reads +inf.
    coords, _ = sm_in_grid(np.array([[INT32_MAX, 0]], np.int32), np.ones(1), (np.array([0.5, 1.5]),) * 2)
    np.testing.assert_array_equal(coords, [[np.inf, 0.5]])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_sm_in_grid_torch_rank_and_mass(device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    dtype = torch.float32 if device == "mps" else torch.float64
    real = torch.tensor([0.5, 1.5], dtype=dtype, device=device, requires_grad=True)
    grid = (torch.tensor([0, 1, INT32_MAX], dtype=torch.int32, device=device), real)
    coords, _ = sm_in_grid(_RANK_PTS, np.ones(2), grid)
    assert coords.dtype == dtype and coords.device == real.device
    expected = torch.tensor([[0, 1.5, torch.inf, torch.inf], [torch.inf, 0.5, 1, 1.5]], dtype=dtype)
    torch.testing.assert_close(coords.detach().cpu(), expected)
    coords[1, [1, 3]].sum().backward()  # a birth and a death on the extended axis
    torch.testing.assert_close(real.grad.cpu(), torch.ones(2, dtype=dtype))
    coords, _ = sm_in_grid(np.array([[3, 2]]), np.ones(1), grid, mass_default=np.array([7.5, 9.0]))
    assert coords.dtype == dtype and coords.device == real.device
    torch.testing.assert_close(coords.detach().cpu(), torch.tensor([[7.5, 9.0]], dtype=dtype))


def test_sm_in_grid_jax_rank_and_mass():
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    import multipers.array_api.jax as jax_api

    integer = jnp.asarray([0, 1, INT32_MAX], dtype=jnp.int32)

    def coords(axis, pts=_RANK_PTS, **kwargs):
        return sm_in_grid(pts, np.ones(len(pts)), (integer, axis), **kwargs)[0]

    real = jnp.asarray([0.5, 1.5], dtype=jnp.float32)
    out = coords(real)
    assert out.dtype == jnp.float32 and jax_api.device(out).platform == "cpu"
    np.testing.assert_array_equal(np.asarray(out), [[0, 1.5, np.inf, np.inf], [np.inf, 0.5, 1, 1.5]])
    grad = jax.grad(lambda axis: coords(axis)[1, jnp.array([1, 3])].sum())(real)
    np.testing.assert_array_equal(np.asarray(grad), [1, 1])
    out = coords(real, np.array([[3, 2]]), mass_default=np.array([7.5, 9.0]))
    np.testing.assert_array_equal(np.asarray(out), [[7.5, 9.0]])


def _packed(codes, axes):
    faces = np.asarray([face for row in _BOUNDARIES for face in row], dtype=np.uint32)
    offsets = np.asarray([0, *np.cumsum([len(row) for row in _BOUNDARIES])], dtype=np.uint64)
    dims = np.asarray([max(len(row) - 1, 0) for row in _BOUNDARIES], dtype=np.int32)
    return mp.slicer._from_squeezed_packed(
        offsets, faces, dims, np.ascontiguousarray(codes, dtype=np.int32), np.asarray(axes, dtype=np.uint64)
    )


def _line_parity(slicer, expected):
    # From (-1, -1) along the diagonal, a grade (a, -inf) arrives at a + 1.
    line = [-1.0, -1.0], [1.0, 1.0]
    stateless = slicer.persistence_on_line(*line)[0]
    stateful = slicer.copy().push_to_line(*line).compute_persistence()[0]
    for bars in (stateless, stateful):
        assert bars.dtype == np.float64
        np.testing.assert_array_equal(_sorted(bars).reshape(-1, 2), np.reshape(expected, (-1, 2)))


@pytest.mark.parametrize("code, sentinel, h0", [(-1, INT32_MIN, [[1, np.inf], [2, 3]]), (-2, INT32_MAX, [])])
@pytest.mark.parametrize("swap", [False, True])
def test_packed_empty_axis_reads_reserved_codes(swap, code, sentinel, h0):
    # An empty packed axis only holds the reserved codes -1 (-inf) and -2 (+inf).
    codes, axes = np.array([[0, code], [1, code], [2, code]]), [3, 0]
    decoded = np.array([[0, sentinel], [1, sentinel], [2, sentinel]])
    if swap:
        codes, axes, decoded = codes[:, ::-1], axes[::-1], decoded[:, ::-1]
    s = _packed(codes, axes)
    assert s.is_squeezed
    np.testing.assert_array_equal(s.get_filtrations(unsqueeze=True), decoded)
    np.testing.assert_array_equal(s.unsqueeze().get_filtrations(), decoded)
    _line_parity(s, h0)


@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize("swap", [False, True])
def test_physical_empty_axis_decodes_infinities(swap, kcritical):
    # Negative codes are -inf; past an empty axis, codes are +inf even when others read their last value.
    codes, axes = np.array([[0, -1], [1, -1], [3, 0]]), [np.array([0.0, 1.0, 2.0]), np.empty(0)]
    decoded = np.array([[0, -np.inf], [1, -np.inf], [np.inf, np.inf]])
    last = np.array([[0, -np.inf], [1, -np.inf], [2, np.inf]])
    if swap:
        codes, axes, decoded, last = codes[:, ::-1], axes[::-1], decoded[:, ::-1], last[:, ::-1]
    s = _slicer(np.int32, codes, _BOUNDARIES, kcritical)
    s.filtration_grid = axes
    assert s.is_squeezed
    np.testing.assert_array_equal(np.reshape(s.get_filtrations(unsqueeze=True), (-1, 2)), decoded)
    np.testing.assert_array_equal(np.reshape(s.unsqueeze(inf_overflow=False).get_filtrations(), (-1, 2)), last)
    _line_parity(s, [[1, np.inf], [2, np.inf]])
