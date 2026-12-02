import pickle as pkl
import threading

import numpy as np
import pytest

import multipers as mp
import multipers.slicer as mps
from multipers import _slicer_nanobind as _nb
from multipers.slicer import _from_packed


def _tree(dtype):
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=dtype)
    for simplex, grade in [([0], [0, 1]), ([1], [1, 0]), ([0, 1], [2, 3]), ([2], [1, 1]), ([1, 2], [3, 2])]:
        st.insert(simplex, grade)
    return st


@pytest.mark.parametrize("parameters", [2, 3])
@pytest.mark.parametrize("invariant", ["hilbert", "rank"])
@pytest.mark.parametrize("backend", ["Matrix", "Clement", "Graph"])
def test_vineyard_sweep_jobs_preserve_exact_signed_measure(parameters, invariant, backend):
    if backend not in mps.available_pers_backend:
        pytest.skip(f"{backend} provider unavailable")
    boundaries = [[], [], [], [0, 1], [1, 2], [0, 2], [3, 4, 5]]
    dimensions = [0, 0, 0, 1, 1, 1, 2]
    grades = [[0, 2], [1, 1], [2, 0], [1, 2], [2, 1], [2, 2], [3, 3]]
    if parameters == 3:
        grades = [row + [dimension] for row, dimension in zip(grades, dimensions)]
    degrees = [0, 1]
    if backend == "Graph":
        boundaries, dimensions, grades = boundaries[:6], dimensions[:6], grades[:6]
        degrees = [0]  # Graph's vineyard provider computes H0 on the graph basis.
    vine = mp.Slicer(return_type_only=True, vineyard=True, backend=backend)(boundaries, dimensions, grades)
    independent = mp.Slicer(vine, vineyard=False, backend="GudhiCohomology")
    grid = tuple(np.arange(6, dtype=np.float64) for _ in range(parameters))

    def measures(slicer, jobs):
        result = mp.signed_measure(
            slicer, grid=grid, degrees=degrees, invariant=invariant, n_jobs=jobs, clean=True
        )
        return [dict(zip(map(tuple, points), weights)) for points, weights in result]

    expected = measures(independent, 1)
    original = np.array(vine.get_filtrations(), copy=True)
    for jobs in (1, 2, 3, 0, -1):
        assert measures(vine, jobs) == expected
    np.testing.assert_array_equal(vine.get_filtrations(), original)


def _graph_slicer(scale=1.0, n=4000, m=12000):
    rng = np.random.default_rng(0)
    edges = rng.integers(0, n, size=(m, 2))
    edges = np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1)
    vertices = rng.random((n, 2))
    grades = np.r_[vertices, np.maximum(vertices[edges[:, 0]], vertices[edges[:, 1]]) + rng.random((len(edges), 2))]
    return mp.Slicer(return_type_only=True, dtype=np.float64)(
        [[] for _ in range(n)] + edges.tolist(),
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


def _accelerator(torch):
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


def _packed_buffers():
    # Two parallel edges form an F2 cycle filled by one square; the grades hold both physical infinities.
    return [
        np.array([0, 0, 0, 2, 4, 6], dtype=np.int64),
        np.array([0, 1, 0, 1, 2, 3], dtype=np.int32),
        np.array([0, 0, 1, 1, 2], dtype=np.int32),
        np.array([[-np.inf, 0.0], [1.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, np.inf]]),
    ]


def _boundary_lists(indptr, flat):
    return [flat[indptr[i] : indptr[i + 1]].tolist() for i in range(len(indptr) - 1)]


def _matrix_triple(boundaries, dimensions, grades):
    return mp.Slicer(return_type_only=True, backend="Matrix")(boundaries, dimensions, grades)


def _call(ctor, values, names, style):
    if style == "positional":
        return ctor(*values)
    if style == "keyword":
        return ctor(**dict(zip(names, values)))
    return ctor(*values[:2], **dict(zip(names[2:], values[2:])))


_TRIPLE_NAMES = ("generator_maps", "generator_dimensions", "filtration_values")


@pytest.mark.parametrize("style", ["positional", "keyword", "mixed"])
@pytest.mark.parametrize("kcritical", [False, True])
def test_configured_constructor_rejects_packed_buffers(kcritical, style):
    ctor = mp.Slicer(return_type_only=True, kcritical=kcritical)
    packed_names = ("boundary_indptr", "boundary_flat", "generator_dimensions", "grades_flat")
    with pytest.raises(TypeError):
        _call(ctor, _packed_buffers(), packed_names, style)
    indptr, flat, dimensions, grades = _packed_buffers()
    if kcritical:  # Ragged lifetimes.
        grades = [[[-np.inf, 0.0], [0.0, -1.0]], [[1.0, 0.0]], [[1.0, 1.0]], [[2.0, 2.0], [3.0, 1.0]], [[3.0, np.inf]]]
    triple = (_boundary_lists(indptr, flat), dimensions, grades)
    expected = ctor(*triple)
    assert expected.is_kcritical == kcritical and len(expected) == len(dimensions)
    assert _call(ctor, triple, _TRIPLE_NAMES, style) == expected


def test_configured_constructor_reads_scc_with_four_arguments(tmp_path):
    path = str(tmp_path / "complex.scc")
    indptr, flat, dimensions, grades = _packed_buffers()
    finite = np.nan_to_num(grades, posinf=4.0, neginf=-1.0)
    _matrix_triple(_boundary_lists(indptr, flat), dimensions, finite).to_scc(path, degree=1)
    ctor = mp.Slicer(return_type_only=True)
    expected = ctor(path, 0)
    assert len(expected) > 0
    assert ctor(path, 0, False, False) == expected
    assert ctor(path=path, shift_dimension=0, is_rivet_compatible=False, is_reversed=False) == expected


def test_private_four_buffers_match_the_public_matrix_triple():
    arrays = _packed_buffers()
    expected = [a.copy() for a in arrays]
    slicer = _from_packed(*arrays)
    reference = _matrix_triple(_boundary_lists(*expected[:2]), expected[2], expected[3])
    for a in arrays:  # The factory owns its copy.
        a.fill(7)
    assert _nb._slicer_descriptor(slicer) == _nb._slicer_descriptor(reference)
    assert _nb._slicer_descriptor(slicer) == mp.Slicer(return_type_only=True, backend="Matrix").keywords
    assert not slicer.is_kcritical and not slicer.is_minpres and slicer.filtration_grid is None
    bars = reference.persistence_on_line([0.0, 0.0], [1.0, 1.0])
    for restored in (slicer, pkl.loads(pkl.dumps(slicer))):
        assert restored == reference
        for actual, wanted in zip(restored.get_boundaries(packed=True), expected[:2], strict=True):
            np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(restored.get_dimensions(), expected[2])
        np.testing.assert_array_equal(restored.get_filtrations(), expected[3])
        for actual, wanted in zip(restored.persistence_on_line([0.0, 0.0], [1.0, 1.0]), bars, strict=True):
            np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("cells,width", [(0, 0), (0, 3), (3, 0), (3, 2)])
def test_private_four_buffers_empty_schema(cells, width):
    dimensions = np.zeros(cells, dtype=np.int32)
    grades = np.zeros((cells, width))
    slicer = _from_packed(np.zeros(cells + 1, dtype=np.int64), np.empty(0, dtype=np.int32), dimensions, grades)
    reference = _matrix_triple([[]] * cells, dimensions, grades)
    assert len(slicer) == cells and not slicer.is_kcritical
    assert slicer.num_parameters == reference.num_parameters == (width if cells else 0)
    assert np.asarray(slicer.get_filtrations()).shape == (cells, width if cells else 0)
    assert slicer == reference == pkl.loads(pkl.dumps(slicer))
    with pytest.raises(ValueError):  # Empty input still takes the canonical offsets [0].
        _from_packed(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32), dimensions[:0], grades[:0])


@pytest.mark.parametrize(
    "slot,replacement",
    [
        (0, np.array([0, 0, 0, 2, 4], dtype=np.int64)),
        (0, np.array([1, 1, 1, 3, 5, 6], dtype=np.int64)),
        (0, np.array([0, 0, -1, 2, 4, 6], dtype=np.int64)),
        (0, np.array([0, 0, 0, 4, 2, 6], dtype=np.int64)),
        (0, np.array([0, 0, 0, 2, 4, 5], dtype=np.int64)),
        (1, np.array([-1, 1, 0, 1, 2, 3], dtype=np.int32)),
        (1, np.array([2, 1, 0, 1, 2, 3], dtype=np.int32)),
        (1, np.array([0, 1, 0, 1, 0, 3], dtype=np.int32)),
        (2, np.array([0, 0, -1, 1, 2], dtype=np.int32)),
        (2, np.array([0, 0, 0, 1, 2], dtype=np.int32)),
        (3, np.array([[0.0, 1.0], [np.nan, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])),
        (3, np.zeros((4, 2))),
        (3, np.zeros((6, 2))),
    ],
)
def test_private_four_buffers_reject_malformed_input(slot, replacement):
    arrays = _packed_buffers()
    arrays[slot] = replacement
    with pytest.raises(ValueError):
        _from_packed(*arrays)


@pytest.mark.parametrize(
    "slot,replace",
    [
        (0, lambda a: a.astype(np.int32)),
        (1, lambda a: a.astype(np.int64)),
        (2, lambda a: a.astype(np.int64)),
        (3, lambda a: a.astype(np.float32)),
        (3, lambda a: np.zeros(a.shape, dtype=np.int64)),
        (0, lambda a: a.reshape(1, -1)),
        (3, np.ravel),
        (1, lambda a: np.repeat(a, 2)[::2]),
        (3, np.asfortranarray),
        (2, lambda a: a.tolist()),
    ],
)
def test_private_four_buffers_reject_conversion(slot, replace):
    arrays = _packed_buffers()
    arrays[slot] = replace(arrays[slot])
    with pytest.raises(TypeError):
        _from_packed(*arrays)


def test_private_packed_buffers_read_cpu_tensors():
    torch = pytest.importorskip("torch")
    arrays = _packed_buffers()
    corners = np.arange(len(arrays[2]) + 1, dtype=np.int64)
    tensors = [torch.from_numpy(a) for a in arrays]
    assert _from_packed(*tensors) == _from_packed(*arrays)
    assert _from_packed(*tensors[:3], torch.from_numpy(corners), tensors[3]) == _from_packed(
        *arrays[:3], corners, arrays[3]
    )


def test_private_packed_buffers_reject_accelerator_tensors():
    torch = pytest.importorskip("torch")
    device = _accelerator(torch)
    if device is None:
        pytest.skip("No accelerator device.")
    arrays = _packed_buffers()
    # Only device placement differs; the float64 grades stay on CPU since MPS has no float64.
    moved = [torch.from_numpy(a).to(device) for a in arrays[:3]]
    corners = torch.arange(len(arrays[2]) + 1, dtype=torch.int64, device=device)
    with pytest.raises(TypeError):
        _from_packed(*moved, arrays[3])
    with pytest.raises(TypeError):
        _from_packed(*moved, corners, arrays[3])
    assert all(tensor.device.type == device for tensor in (*moved, corners))


@pytest.mark.parametrize("kcritical", [False, True])
def test_configured_constructor_prepares_accelerator_triples_on_cpu(kcritical):
    torch = pytest.importorskip("torch")
    device = _accelerator(torch)
    if device is None:
        pytest.skip("No accelerator device.")
    maps = [[], [], [0, 1]]
    dimensions = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
    rows = torch.tensor([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]], dtype=torch.float32, device=device)
    grades = [rows[:2], rows[1:2], rows[2:]] if kcritical else rows
    # float32 rows are stored as float32 when that optional dtype is enabled, else converted to float64.
    stored = np.float32 if "float32" in _nb.available_dtype else np.float64
    ctor = mp.Slicer(return_type_only=True, dtype=stored, kcritical=kcritical)
    cpu_grades = [g.cpu().numpy() for g in grades] if kcritical else rows.cpu().numpy()
    expected = ctor(maps, dimensions.cpu().numpy(), cpu_grades)
    for style in ("positional", "keyword", "mixed"):
        assert _call(ctor, (maps, dimensions, grades), _TRIPLE_NAMES, style) == expected
    assert dimensions.device.type == rows.device.type == device


def test_private_four_and_five_buffers_differ_only_in_storage():
    indptr, flat, dimensions, grades = _packed_buffers()
    corners = np.arange(len(dimensions) + 1, dtype=np.int64)
    one = _from_packed(boundary_indptr=indptr, boundary_flat=flat, generator_dimensions=dimensions, grades_flat=grades)
    multi = _from_packed(indptr, flat, dimensions, corners, grades)
    assert multi == _from_packed(
        boundary_indptr=indptr, boundary_flat=flat, generator_dimensions=dimensions, grade_indptr=corners, grades_flat=grades
    )
    assert not one.is_kcritical and multi.is_kcritical
    assert _nb._slicer_descriptor(multi) == {**_nb._slicer_descriptor(one), "is_k_critical": True}
    for left, right in zip(one.get_boundaries(packed=True), multi.get_boundaries(packed=True), strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(one.get_dimensions(), multi.get_dimensions())
    offsets, rows = multi.get_filtrations(packed=True)
    np.testing.assert_array_equal(offsets, corners)
    np.testing.assert_array_equal(rows, one.get_filtrations())
    line = ([0.0, 0.0], [1.0, 1.0])
    for left, right in zip(one.persistence_on_line(*line), multi.persistence_on_line(*line), strict=True):
        np.testing.assert_array_equal(left, right)


def test_packed_construction_is_private():
    assert mps._from_packed is _nb._from_packed
    assert not hasattr(_nb, "build_contiguous_f64_slicer_from_packed_f64")


@pytest.mark.parametrize("empty", [False, True])
def test_birth_curve_presentation_publishes_a_matrix_slicer(empty):
    from multipers.invariants.end_curves import _birth_curve_presentation

    # Generators at (0, 1), (1, 0); relations g0 + g1 at (1, 1) and g0 at (0, 2); the last axis index is 1.
    boundaries, dimensions, grades = [[], [], [0, 1], [0]], [0, 0, 1, 1], [[0, 1], [1, 0], [1, 1], [0, 2]]
    expected = (
        [[], [], [0, 1], [0], [0], [1]],
        [0, 0, 1, 1, 1, 1],
        [[0, 1], [1, 0], [1, 1], [0, 2], [1, 2], [1, 1]],
    )
    if empty:
        boundaries, dimensions, grades = expected = ([], [], np.empty((0, 2)))
    presentation = _matrix_triple(boundaries, np.asarray(dimensions, dtype=np.int32), np.asarray(grades, dtype=float))
    presentation._mark_minpres(0)
    out = _birth_curve_presentation(presentation, np.array([1, 2]))
    reference = _matrix_triple(expected[0], np.asarray(expected[1], dtype=np.int32), np.asarray(expected[2], float))
    assert out == reference
    assert _nb._slicer_descriptor(out) == mp.Slicer(return_type_only=True, backend="Matrix").keywords
    assert len(out) == len(expected[1]) and not out.is_minpres
    np.testing.assert_array_equal(out.get_dimensions(), expected[1])
    np.testing.assert_array_equal(np.asarray(out.get_filtrations()).reshape(-1, 2), np.reshape(expected[2], (-1, 2)))
    assert [list(b) for b in out.get_boundaries()] == expected[0]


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
