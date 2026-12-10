import numpy as np
import pytest

import multipers as mp
from multipers._signed_measure_meta import _same_grid_axis
from multipers.invariants import hilbert_function, rank_invariant


def _two_vertices_with_edge(edge_grade, dtype=np.float64):
    ctor = mp.Slicer(return_type_only=True, dtype=dtype)
    return ctor(
        [[], [], [0, 1]],
        [0, 0, 1],
        np.array([[0, 0], [0, 0], [edge_grade, edge_grade]], dtype=dtype),
    )


def _assert_edge_ranks(slicer, axis, **grid_kwargs):
    ranks = rank_invariant(slicer, degree=0, n_jobs=1, **grid_kwargs)
    expected = np.zeros((len(axis),) * 4, dtype=int)
    for a, b, c, d in np.ndindex(expected.shape):
        if a <= c and b <= d:
            expected[a, b, c, d] = 1 + (axis[c] < 2 or axis[d] < 2)
    np.testing.assert_array_equal(ranks, expected)
    return ranks


@pytest.mark.parametrize("replacement", [[0, 1, 2, 3], [0, 1]])
def test_squeezed_rank_uses_replacement_grid(replacement):
    old_axis = np.array([0.0, 2.0])
    squeezed = _two_vertices_with_edge(2).grid_squeeze((old_axis, old_axis))
    axis = np.array(replacement, dtype=float)
    _assert_edge_ranks(squeezed, axis, grid=(axis, axis))


def test_squeezed_rank_on_unchanged_axes_uses_copy(monkeypatch):
    axis = np.array([0.0, 2.0])
    squeezed = _two_vertices_with_edge(2).grid_squeeze((axis, axis))

    def unexpected_squeeze(*args, **kwargs):
        pytest.fail("Unchanged axes should keep the stored Slicer coordinates.")

    monkeypatch.setattr(type(squeezed), "grid_squeeze", unexpected_squeeze)
    _assert_edge_ranks(squeezed, axis)
    _assert_edge_ranks(squeezed, axis, grid=(axis.copy(), axis.copy()))
    _assert_edge_ranks(squeezed, axis, grid=(axis.astype(int), axis.astype(int)))


def test_squeezed_rank_uses_changed_inferred_axes():
    old_axis = np.array([-1.0, 0.0, 1.0, 2.0])
    squeezed = _two_vertices_with_edge(2).grid_squeeze((old_axis, old_axis))
    _assert_edge_ranks(squeezed, [0, 1, 2], threshold_min=(0, 0))


def test_squeezed_rank_regrids_the_represented_edge_grade():
    old_axis = np.array([0.0, 2.0])
    squeezed = _two_vertices_with_edge(1.5).grid_squeeze((old_axis, old_axis))
    axis = np.array([0.0, 1.5, 2.0])
    replacement = (axis, axis)
    ranks = _assert_edge_ranks(squeezed, axis, grid=replacement)
    np.testing.assert_array_equal(
        ranks, rank_invariant(squeezed.unsqueeze(), degree=0, grid=replacement, n_jobs=1)
    )
    assert ranks[0, 0, 1, 1] == 2
    assert ranks[0, 0, 2, 2] == 1


def test_restriction_orders_mixed_grid_coordinates():
    if np.int64 not in mp.slicer.available_dtype:
        pytest.skip("int64 Slicers unavailable")
    edge = 2**53 + 1
    old_axis = np.array([0, edge], dtype=np.int64)
    squeezed = _two_vertices_with_edge(edge, dtype=np.int64).grid_squeeze(
        (old_axis, old_axis)
    )
    axis = np.array([0, 1, edge - 1], dtype=np.float64)
    ranks = rank_invariant(squeezed, degree=0, grid=(axis, axis), n_jobs=1)
    assert ranks[0, 0, -1, -1] == 2


def test_squeezed_rank_retains_positive_infinity():
    old_axis = np.array([0.0, 2.0])
    squeezed = _two_vertices_with_edge(np.inf).grid_squeeze((old_axis, old_axis))
    axis = np.array([0.0, 1.0, 2.0, 3.0])
    ranks = rank_invariant(squeezed, degree=0, grid=(axis, axis), n_jobs=1)
    assert ranks[0, 0, -1, -1] == 2


@pytest.mark.parametrize("values", [[0.0, 2.0], [0.0, 1.0, 2.0]])
def test_squeezed_measure_uses_replacement_tensor_for_gradients(values):
    torch = pytest.importorskip("torch")
    old_axis = torch.tensor([0.0, 2.0], dtype=torch.float64, requires_grad=True)
    squeezed = _two_vertices_with_edge(2).grid_squeeze((old_axis, old_axis))
    axis = torch.tensor(values, dtype=torch.float64, requires_grad=True)

    ((points, weights),) = mp.signed_measure(squeezed, grid=(axis, axis), n_jobs=1)
    edge_grade = points[np.flatnonzero(weights == -1)[0]]
    torch.testing.assert_close(edge_grade, torch.full_like(edge_grade, 2))
    edge_grade.sum().backward()
    expected = torch.zeros_like(axis)
    expected[-1] = 2
    torch.testing.assert_close(axis.grad, expected)
    assert old_axis.grad is None


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
def test_squeezed_graph_regrids_without_switching_backends(dtype):
    edge = 2 if dtype is np.int64 else 2.25
    ctor = mp.Slicer(return_type_only=True, backend="graph", dtype=np.float64)
    graph = ctor(
        [[], [], [0, 1]],
        [0, 0, 1],
        np.array([[0, 0], [0, 0], [edge, edge]], dtype=np.float64),
    )
    old_axis = np.array([0, edge], dtype=dtype)
    squeezed = graph.grid_squeeze((old_axis, old_axis))
    decoded = squeezed.unsqueeze()
    assert decoded.pers_backend == "Graph"
    # Decoding keeps an enabled axis dtype; disabled float32 and int64 axes are stored as float64 and checked int32.
    fallback = np.float64 if dtype is np.float32 else np.int32
    assert decoded.dtype == (dtype if dtype in mp.slicer.available_dtype else fallback)
    np.testing.assert_array_equal(decoded.get_filtrations()[-1], [edge, edge])
    target_axis = np.array([0, edge - 1, edge], dtype=dtype)

    ranks = rank_invariant(squeezed, degree=0, grid=(target_axis, target_axis), n_jobs=1)
    assert ranks[0, 0, 1, 1] == 2
    assert ranks[0, 0, 2, 2] == 1


def test_squeezed_graph_decodes_exact_int64_axes():
    ctor = mp.Slicer(return_type_only=True, backend="graph", dtype=np.int32)
    graph = ctor([[], [], [0, 1]], [0, 0, 1], np.array([[0, 0], [0, 0], [1, 1]], dtype=np.int32))
    squeezed = graph.grid_squeeze()
    large = 2**53 + 1
    axis = np.array([0, large], dtype=np.int64)
    if np.int64 in mp.slicer.available_dtype:
        decoded = squeezed.unsqueeze((axis, axis))
        assert (decoded.pers_backend, decoded.dtype) == ("Graph", np.int64)
        assert decoded.get_filtrations()[-1].tolist() == [large, large]
    else:
        # Checked int32 storage cannot hold the decoded grade.
        with pytest.raises(ValueError):
            squeezed.unsqueeze((axis, axis))


# Vertices 0, 1, 2 and edges 01, 12, 02: the last edge to arrive closes the cycle.
_TRIANGLE = ([[], [], [], [0, 1], [1, 2], [0, 2]], [0, 0, 0, 1, 1, 1])
_TRIANGLE_GRADES = [[0, 0], [1, 0], [0, 2], [1, 1], [2, 2], [1, 3]]
# Hilbert functions in degrees 0 and 1 on the exact axes ([0, 1, 2], [0, 1, 2, 3]), indexed [x, y].
_TRIANGLE_HILBERT = (
    [[1, 1, 2, 2], [2, 1, 2, 1], [2, 1, 1, 1]],
    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]],
)


@pytest.mark.parametrize("mobius", ["sparse", "dense"])
@pytest.mark.parametrize("vineyard", [False, True])
@pytest.mark.parametrize("dtype", sorted(mp.slicer.available_dtype, key=lambda dtype: np.dtype(dtype).name))
def test_graph_rank_and_hilbert_match_matrix(dtype, vineyard, mobius):
    retained = (np.array([0, 1, 2], dtype=dtype), np.array([0, 1, 2, 3], dtype=dtype))
    replacement = (np.array([0, 2], dtype=dtype), np.array([1, 2, 3, 4], dtype=dtype))
    tensors = {}
    for backend in ("graph", "matrix"):
        ctor = mp.Slicer(return_type_only=True, backend=backend, vineyard=vineyard, dtype=dtype)
        raw = ctor(*_TRIANGLE, np.array(_TRIANGLE_GRADES, dtype=dtype))
        squeezed = raw.grid_squeeze(retained)
        assert (squeezed.pers_backend.lower(), squeezed.is_vine) == (backend, vineyard)
        tensors[backend] = []
        # Exact and retained grids, then a replacement grid restricted from the squeezed source or squeezed from raw.
        cases = ((raw, {}), (squeezed, {}), (squeezed, {"grid": replacement}), (raw, {"grid": replacement}))
        for source, grid_kwargs in cases:
            for invariant in (rank_invariant, hilbert_function):
                tensors[backend].append(invariant(source, degrees=(0, 1), mobius=mobius, n_jobs=1, **grid_kwargs))
    for graph, matrix in zip(tensors["graph"], tensors["matrix"]):
        assert len(graph) == len(matrix) == 2
        for graph_degree, matrix_degree in zip(graph, matrix):
            np.testing.assert_array_equal(graph_degree, matrix_degree)
    for hilbert in (tensors["graph"][1], tensors["graph"][3]):
        for degree, expected in enumerate(_TRIANGLE_HILBERT):
            np.testing.assert_array_equal(hilbert[degree], expected)


def test_grid_axis_comparison_distinguishes_empty_shapes():
    assert not _same_grid_axis(np.empty(0), np.empty((0, 2)))
    assert _same_grid_axis(np.array([0], dtype=np.int32), np.array([0], dtype=np.int64))
    assert _same_grid_axis(np.array([0]), np.array([0.0]))


@pytest.mark.parametrize("mobius", ["auto", "sparse", "dense"])
@pytest.mark.parametrize("upper", [1.75, 3.0])
def test_rank_and_hilbert_restrict_between_grid_values(mobius, upper):
    slicer = _two_vertices_with_edge(2)
    source = slicer.grid_squeeze((np.array([0.0, 1.0, 2.0]),) * 2)
    grid = (np.array([1.0, 1.5, upper]), np.array([0.5, 1.6, 4.0]))
    ranks = rank_invariant(source, degree=0, grid=grid, mobius=mobius, n_jobs=1)
    hilbert = np.full((3, 3), 2)
    if upper > 2:
        hilbert[-1, -1] = 1
    expected = np.zeros_like(ranks)
    for a, b, c, d in np.ndindex(expected.shape):
        if a <= c and b <= d:
            expected[a, b, c, d] = hilbert[c, d]
    np.testing.assert_array_equal(ranks, expected)
    np.testing.assert_array_equal(
        hilbert_function(source, degree=0, grid=grid, mobius=mobius, n_jobs=1),
        hilbert,
    )
    # Coarsening itself still snaps to the nearest point within the grid.
    expected_first_coordinate = len(grid[0]) if upper < 2 else 1
    np.testing.assert_array_equal(
        slicer.grid_squeeze(grid).get_filtrations()[-1], [expected_first_coordinate, 1]
    )


@pytest.mark.parametrize("mobius", ["auto", "sparse", "dense"])
def test_rank_restriction_keeps_infinite_grades(mobius):
    ctor = mp.Slicer(return_type_only=True, dtype=np.float64)
    slicer = ctor([[], []], [0, 0], [[-np.inf, -np.inf], [np.inf, 0.0]])
    retained = (np.array([-1.0, 0.0, 2.0]),) * 2
    axes = (np.array([0.0, 1.0, 2.0]),) * 2
    source = slicer.grid_squeeze(retained)
    ranks = rank_invariant(source, degree=0, grid=axes, mobius=mobius, n_jobs=1)
    assert ranks[0, 0, 0, 0] == ranks[0, 0, -1, -1] == 1


def test_rank_restriction_accepts_mixed_axis_dtypes():
    slicer = _two_vertices_with_edge(2).grid_squeeze()
    grid = (np.array([0, 1, 2]), np.array([0.0, 1.5, 2.0]))
    ranks = rank_invariant(slicer, degree=0, grid=grid, n_jobs=1)
    assert ranks[0, 0, 1, 1] == 2
    assert ranks[0, 0, 2, 2] == 1


def test_rank_restricts_multicritical_corners():
    ctor = mp.Slicer(return_type_only=True, dtype=np.float64, kcritical=True)
    slicer = ctor([[]], [0], [np.array([[1.5, 0.0], [0.0, 1.5]])])
    squeezed = slicer.grid_squeeze()
    axis = np.array([0.0, 1.0, 2.0])
    ranks = rank_invariant(squeezed, degree=0, grid=(axis, axis), n_jobs=1)
    assert ranks[1, 1, 1, 1] == 0
    assert ranks[2, 0, 2, 0] == ranks[0, 2, 0, 2] == 1


@pytest.mark.parametrize("mobius", ["auto", "sparse", "dense"])
@pytest.mark.parametrize("empty_axis", [0, 1])
@pytest.mark.parametrize("inferred", [False, True])
def test_rank_returns_empty_tensor_when_effective_axis_is_empty(mobius, empty_axis, inferred):
    old_axis = np.array([0.0, 1.0, 2.0])
    squeezed = _two_vertices_with_edge(2).grid_squeeze((old_axis, old_axis))
    if inferred:
        threshold = tuple(-1 if p == empty_axis else 1 for p in range(2))
        grid_kwargs = {"threshold_max": threshold}
    else:
        grid = tuple(np.empty(0) if p == empty_axis else old_axis[:2] for p in range(2))
        grid_kwargs = {"grid": grid}
    shape = tuple(0 if p == empty_axis else 2 for p in range(2))
    rank = rank_invariant(squeezed, degree=0, n_jobs=1, mobius=mobius, **grid_kwargs)
    hilbert = hilbert_function(squeezed, degree=0, n_jobs=1, mobius=mobius, **grid_kwargs)
    assert rank.shape == shape * 2
    assert rank.dtype == np.int32
    assert hilbert.shape == shape
    assert hilbert.dtype == np.int32
