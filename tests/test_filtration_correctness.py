import numpy as np
import pytest

import multipers as mp
from multipers.array_api import api_from_tensor, as_float
from multipers.grids import evaluate_in_grid


def _vertices(grades, *, kcritical=False):
    ctor = mp.Slicer(return_type_only=True, dtype=grades.dtype, kcritical=kcritical)
    values = grades[:, None, :] if kcritical else grades
    return ctor([[] for _ in grades], [0] * len(grades), values)


def test_squeeze_preserves_explicit_axis_precision():
    slicer = _vertices(np.array([[-1]], dtype=np.int32))
    squeezed = slicer.grid_squeeze((np.array([-1.6, -0.9]),))
    np.testing.assert_array_equal(squeezed.get_filtrations(), [[1]])
    np.testing.assert_array_equal(squeezed.get_filtrations(unsqueeze=True), [[-0.9]])

    origin = 2**53
    slicer = _vertices(np.array([[float(origin)]]))
    squeezed = slicer.grid_squeeze((np.array([origin - 1, origin + 1], dtype=np.int64),))
    np.testing.assert_array_equal(squeezed.get_filtrations(), [[1]])
    np.testing.assert_array_equal(squeezed.get_filtrations(unsqueeze=True), [[origin + 1]])


def test_repeated_squeeze_honors_explicit_grid():
    slicer = _vertices(np.array([[0.0, 0.0], [2.0, 2.0]]))
    grid = ([0.0, 3.0], [0.0, 3.0])
    direct = slicer.grid_squeeze(grid)
    repeated = slicer.grid_squeeze().grid_squeeze(grid)
    np.testing.assert_array_equal(repeated.filtration_grid, direct.filtration_grid)
    np.testing.assert_array_equal(
        repeated.get_filtrations(unsqueeze=True), direct.get_filtrations(unsqueeze=True)
    )


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
def test_unsqueeze_decodes_both_infinities(dtype):
    if dtype not in mp.slicer.available_dtype:
        pytest.skip(f"{dtype.__name__} Slicers unavailable")
    if np.issubdtype(dtype, np.integer):
        lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
    else:
        lo, hi = -np.inf, np.inf
    slicer = _vertices(np.array([[lo], [hi]], dtype=dtype))
    slicer.filtration_grid = [np.array([10.0, 20.0])]
    np.testing.assert_array_equal(slicer.unsqueeze().get_filtrations(), [[-np.inf], [np.inf]])
    np.testing.assert_array_equal(
        slicer.unsqueeze(inf_overflow=False).get_filtrations(), [[-np.inf], [20.0]]
    )


def test_unsqueeze_preserves_expanded_representative_ids():
    ctor = mp.Slicer(return_type_only=True, vineyard=True)
    slicer = ctor([[], [], [0, 1], [0, 1]], [0, 0, 1, 1], [[0.0], [0.0], [1.0], [2.0]])
    slicer._generator_basis = {
        "degree": 1,
        "columns": [[], [], [0, 1], [1, 2]],
        "row_boundaries": [[10], [11], [12]],
        "row_cell_indices": [100, 101, 102],
    }
    restored = slicer.grid_squeeze().unsqueeze()
    restored.compute_persistence(one_filtration=restored.get_filtrations()[:, 0])
    np.testing.assert_array_equal(restored.get_representative_cycle(-1), [100, 102])


@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize("ignore", [False, True])
def test_squeezed_line_obeys_infinity_flag(kcritical, ignore):
    slicer = _vertices(np.array([[0.0, 0.0], [np.inf, np.inf]]), kcritical=kcritical)
    options = {"ignore_infinite_filtration_values": ignore}
    expected = [[0.0, np.inf]] if ignore else [[0.0, np.inf], [np.inf, np.inf]]
    for candidate in (slicer, slicer.grid_squeeze()):
        np.testing.assert_array_equal(candidate.persistence_on_line([0.0, 0.0], **options)[0], expected)


@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize("squeezed", [False, True])
def test_batched_lines_share_direction_and_keep_stationary_axis(kcritical, squeezed):
    slicer = _vertices(np.array([[0.0, 0.0]]), kcritical=kcritical)
    if squeezed:
        slicer = slicer.grid_squeeze()
    basepoints = [[0.0, 3.0], [1.0, 4.0]]
    direction = [1.0, 0.0]
    with np.errstate(invalid="raise"):
        for full in (False, True):
            batch = slicer.persistence_on_lines(basepoints, direction, full=full)
            for bars, basepoint in zip(batch, basepoints, strict=True):
                expected = slicer.persistence_on_line(basepoint, direction, full=full)
                np.testing.assert_array_equal(bars[0], expected[0])
                if full:
                    np.testing.assert_array_equal(bars[0][0, 1], [np.inf, basepoint[1]])


@pytest.mark.parametrize("ks", [None, [0], [1], [0, 1]])
def test_degree_rips_edgeless(ks):
    distances = np.array([[0.0, 2.0], [2.0, 0.0]])
    tree = mp.filtrations.DegreeRips(distance_matrix=distances, ks=ks, threshold_radius=1.0)
    assert tree.num_vertices == 2
    if ks == [1]:
        expected = [[np.inf, -1.0]]
    elif ks == [0, 1]:
        expected = [[0.0, 0.0], [np.inf, -1.0]]
    else:
        expected = [[0.0, 0.0]]
    for values in mp.Slicer(tree).get_filtrations(unsqueeze=True):
        np.testing.assert_array_equal(values, expected)


def test_degree_rips_normalizes_integer_distance_grid():
    distances = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    for dtype in (np.int64, np.float64):
        tree = mp.filtrations.DegreeRips(
            distance_matrix=distances.astype(dtype), ks=[0, 1, 2], threshold_radius=2.0, normalize=True
        )
        np.testing.assert_array_equal(tree.filtration_grid[1], [-2 / 3, -1 / 3, 0.0])
        np.testing.assert_array_equal(
            evaluate_in_grid(np.array([[1, 1]]), tree.filtration_grid), [[1.0, -1 / 3]]
        )


@pytest.mark.parametrize("module", ["numpy", "torch", "jax.numpy"])
def test_as_float_preserves_backend_and_float_dtype(module):
    backend = pytest.importorskip(module)
    floating = backend.asarray([0.0, 1.0], dtype=backend.float32)
    api = api_from_tensor(floating)
    assert as_float(floating, api) is floating
    integral = backend.asarray([0, 1])
    result = as_float(integral, api)
    assert result.dtype == api.dtype_default()
    assert api.device(result) == api.device(integral)
    np.testing.assert_array_equal(api.asnumpy(result), [0.0, 1.0])


@pytest.mark.parametrize("sparse", [None, 0.5])
def test_one_parameter_rips_radius_grad_is_dense_only(sparse):
    torch = pytest.importorskip("torch")
    points = torch.tensor([[0.0], [2.0]], dtype=torch.float64, requires_grad=True)
    tree = mp.filtrations.RipsLowerstar(points=points, sparse=sparse, threshold_radius=2.0)
    assert tree.num_parameters == 1
    if sparse is not None:
        assert tree.filtration_grid is None
        return
    radius, = tree.filtration_grid
    torch.testing.assert_close(radius, torch.tensor([0.0, 2.0], dtype=points.dtype))
    gradient, = torch.autograd.grad(radius[-1], points)
    torch.testing.assert_close(gradient, torch.tensor([[-1.0], [1.0]], dtype=points.dtype))
