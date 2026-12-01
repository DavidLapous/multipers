import threading

import numpy as np
import pytest

import multipers as mp


def _tree(dtype):
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=dtype)
    for simplex, grade in [([0], [0, 1]), ([1], [1, 0]), ([0, 1], [2, 3]), ([2], [1, 1]), ([1, 2], [3, 2])]:
        st.insert(simplex, grade)
    return st


def _graph_slicer(scale=1.0, n=4000, m=12000):
    rng = np.random.default_rng(0)
    edges = rng.integers(0, n, size=(m, 2))
    edges = np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1)
    vertices = rng.random((n, 2))
    grades = np.r_[vertices, np.maximum(vertices[edges[:, 0]], vertices[edges[:, 1]]) + rng.random((len(edges), 2))]
    return mp.Slicer(return_type_only=True, dtype=np.float64)(
        np.r_[np.zeros(n + 1, np.int64), 2 * np.arange(1, len(edges) + 1, dtype=np.int64)],
        edges.astype(np.int32).ravel(),
        np.r_[np.zeros(n, np.int32), np.ones(len(edges), np.int32)],
        grades * scale,
    )


def test_graph_h0_reads_a_snapshot_while_the_slicer_is_replaced():
    # Before the fix, the unlocked sweep kept reading grades that an in-place replacement had freed; macOS
    # MallocScribble=1 turns those stale reads into wrong presentations or "relation grade must dominate" errors.
    def presentation(slicer):
        return slicer.minpres(degree=0, backend="graph", full_resolution=False)

    references = [presentation(_graph_slicer(scale)) for scale in (1.0, 0.5)]
    slicer = _graph_slicer()
    stop = threading.Event()

    def replace_in_place():  # Alternates exactly between the two reference filtrations.
        while not stop.is_set():
            slicer.normalize_filtrations([[0, 0], [2, 2]])
            slicer.normalize_filtrations([[0, 0], [0.5, 0.5]])

    thread = threading.Thread(target=replace_in_place)
    thread.start()
    try:
        results = [presentation(slicer) for _ in range(8)]
    finally:
        stop.set()
        thread.join()
    assert all(out == references[0] or out == references[1] for out in results)


def test_squeezed_one_critical_line_queries_decode_float_codes():
    ctor = mp.Slicer(return_type_only=True, dtype=np.float64)
    boundaries, dimensions = [[], [], [], [0, 1], [1, 2]], [0, 0, 0, 1, 1]
    grid = (np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.5, 3.0]))
    # Per axis: code == len(axis) is +inf and a negative code is -inf.
    squeezed = ctor(boundaries, dimensions, [[0, 1], [1, 0], [-1, 2], [2, 2], [1, 3]])
    squeezed.filtration_grid = grid
    expected = ctor(boundaries, dimensions, [[0, 1.5], [1, 0], [-np.inf, 3], [2, 3], [1, np.inf]])
    for basepoint, direction in [([0.0, 0.0], [1.0, 1.0]), ([0.0, -1.0], [1.0, 2.0])]:
        got = squeezed.persistence_on_line(basepoint, direction)
        ref = expected.persistence_on_line(basepoint, direction)
        assert all(np.array_equal(a, b) for a, b in zip(got, ref))
    from_tree = mp.Slicer(_tree(np.float64).grid_squeeze(strategy="exact"))
    assert np.dtype(from_tree.dtype) == np.float64
    got = from_tree.persistence_on_line([0.0, 0.0], [1.0, 1.0])
    ref = mp.Slicer(_tree(np.float64)).persistence_on_line([0.0, 0.0], [1.0, 1.0])
    assert all(np.array_equal(a, b) for a, b in zip(got, ref))


def test_squeezed_line_queries_keep_grid_gradients():
    torch = pytest.importorskip("torch")
    ctor = mp.Slicer(return_type_only=True, dtype=np.float64)
    boundaries, dimensions, codes = [[], [], [0, 1]], [0, 0, 1], [[0, 1], [1, 0], [2, 2]]
    gradients = []
    for coded in (ctor(boundaries, dimensions, codes), ctor(boundaries, dimensions, codes).astype(dtype=np.int32)):
        grid = tuple(torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True) for _ in range(2))
        coded.filtration_grid = grid
        bars = coded.persistence_on_line([0.0, 0.0], [1.0, 1.0])
        sum(b[torch.isfinite(b)].sum() for b in bars).backward()
        gradients.append([axis.grad.clone() for axis in grid])
    assert all(torch.equal(a, b) for a, b in zip(*gradients))
    assert any(axis.any() for axis in gradients[0])


def test_unsqueezing_onto_unsigned_grid_axes():
    slicer = mp.Slicer(return_type_only=True, dtype=np.int32)([[], [], [0, 1]], [0, 0, 1], [[0, 1], [1, 0], [2, 2]])
    slicer.filtration_grid = (np.array([3, 5, 7], dtype=np.uint8), np.array([2, 4, 9], dtype=np.uint8))
    assert slicer.get_filtrations(unsqueeze=True).tolist() == [[3, 4], [5, 2], [7, 9]]
    sentinels = mp.Slicer(return_type_only=True, dtype=np.int32)([[], [], [0, 1]], [0, 0, 1], [[0, 1], [-1, 0], [2, 3]])
    sentinels.filtration_grid = slicer.filtration_grid
    assert sentinels.get_filtrations(unsqueeze=True).tolist() == [[3, 4], [0, 2], [7, 255]]


def test_minpres_default_selects_graph_for_multicritical_h0():
    slicer = mp.Slicer(return_type_only=True, kcritical=True, dtype=np.float64)(
        [[], [], [0, 1]], [0, 0, 1], [[[0.0, 1.0], [1.0, 0.0]], [[0.0, 0.0]], [[1.0, 1.0], [2.0, 0.0]]]
    )
    assert slicer.minpres(degree=0) == mp.ops.minimal_presentation(slicer, degree=0, backend="graph")
    with pytest.raises(ValueError, match="1-critical"):
        slicer.minpres(degree=0, backend="mpfree")


def test_graphcode_minimizes_general_presentations_with_mpfree():
    from multipers import _graphcode_interface

    if not _graphcode_interface.available():
        pytest.skip("graphcode backend unavailable")
    presentation = mp.Slicer(return_type_only=True, dtype=np.float64)(
        [[], [], [0]], [0, 0, 1], [[0.0, 0.0], [3.0, 3.0], [1.0, 0.0]]
    )
    presentation.minpres_degree = 0
    squeezed = presentation.grid_squeeze(([2, 3, 4], [2, 3, 4]))
    assert squeezed.is_pres and not squeezed.is_minpres  # A one-generator relation is not a graph edge.
    assert isinstance(mp.invariants.graphcode(squeezed), dict)


def test_packed_constructor_keywords_accept_accelerator_buffers():
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    if device is None:
        pytest.skip("No accelerator device.")
    buffers = (
        torch.tensor([0, 0, 0, 2], dtype=torch.int64, device=device),
        torch.tensor([0, 1], dtype=torch.int32, device=device),
        torch.tensor([0, 0, 1], dtype=torch.int32, device=device),
        torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], dtype=torch.float32, device=device),
    )
    ctor = mp.Slicer(return_type_only=True, dtype=np.float32)
    names = ("boundary_indptr", "boundary_flat", "generator_dimensions", "grades_flat")
    assert ctor(**dict(zip(names, buffers))) == ctor(*buffers)
    assert all(buffer.device.type == device for buffer in buffers)


class _CountingGrid(list):
    iterations = 0

    def __iter__(self):
        self.iterations += 1
        return super().__iter__()


def test_slicer_copies_share_the_validated_grid():
    slicer = mp.Slicer(return_type_only=True, dtype=np.int32)([[], [], [0, 1]], [0, 0, 1], [[0, 1], [1, 0], [2, 2]])
    grid = _CountingGrid([np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])])
    slicer.filtration_grid = grid
    validated = grid.iterations
    copies = [slicer.copy(), mp.Slicer(slicer)]
    assert all(copy.filtration_grid is grid for copy in copies)
    assert grid.iterations == validated
    with pytest.raises(TypeError, match="increasing"):
        copies[0].filtration_grid = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert copies[0].filtration_grid is grid


def test_signed_measure_of_empty_slicer_takes_width_from_explicit_grid():
    grid = (np.array([0.0, 1.0]), np.array([0.0, 2.0]))
    ((points, weights),) = mp.signed_measure(mp.Slicer(), grid=grid, degree=0)
    assert points.shape == (0, 2) and weights.shape == (0,)
    ((points, _),) = mp.signed_measure(mp.Slicer(), grid=grid, degree=0, invariant="rank")
    assert points.shape == (0, 4)
    nonempty = mp.Slicer(_tree(np.float64))
    with pytest.raises(ValueError, match="do not coincide"):
        mp.signed_measure(nonempty, grid=grid + (np.array([0.0]),), degree=0)
