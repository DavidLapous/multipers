import pickle
import warnings

import multipers as mp
import numpy as np
import pytest
from multipers import _multi_critical_interface
from multipers.data import three_annulus
from multipers.distances import matching_distance
from multipers.filtrations import CoreDelaunay, DegreeRips
from multipers.tests import assert_sm

pytestmark = pytest.mark.skipif(
    not _multi_critical_interface.available(),
    reason="multi_critical interface unavailable in this build",
)


def _skip_if_fallback_was_used(caught):
    if any(
        "Falling back to external multi_critical binary" in str(w.message)
        for w in caught
    ):
        pytest.skip("multi_critical interface unavailable in this build")


def _run_or_skip(callable_):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = callable_()
        except RuntimeError as e:
            if "multi_critical interface is not available" in str(e):
                pytest.skip("multi_critical backend unavailable in this build")
            raise
        except ValueError as e:
            if "Did not find multi_critical" in str(e):
                pytest.skip("multi_critical backend unavailable in this environment")
            raise
    _skip_if_fallback_was_used(caught)
    return out


def _small_core_delaunay_slicer():
    np.random.seed(0)
    X = three_annulus(50, 50)
    k_max = len(X) // 10
    ks = np.unique(np.linspace(1, k_max, num=10, dtype=int)).tolist()
    st = CoreDelaunay(points=X, beta=1.5, ks=ks)
    return mp.Slicer(st)


def test_one_criticalify_resolves_general_h0_relation():
    slicer_type = mp.Slicer(return_type_only=True, kcritical=True, dtype=np.float64)
    source = slicer_type(
        [[], [0]],
        np.array([0, 1], dtype=np.int32),
        np.array([[[0.0, 0.0]], [[1.0, 1.0]]]),
    )

    result = _run_or_skip(
        lambda: mp.ops.one_criticalify(source, degree=0, force_resolution=True)
    )

    assert result.is_minres
    assert result.minpres_degree == 0
    np.testing.assert_array_equal(result.get_dimensions(), [0, 1])
    np.testing.assert_array_equal(result.get_filtrations(), [[0.0, 0.0], [1.0, 1.0]])
    assert [boundary.tolist() for boundary in result.get_boundaries()] == [[], [0]]


def test_one_criticalify_core_delaunay_random_points_regression():
    np.random.seed(0)
    points = np.random.uniform(size=(200, 2))
    st = CoreDelaunay(points=points, ks=np.arange(1, 20).tolist())
    slicer = mp.Slicer(st)

    out = _run_or_skip(lambda: mp.ops.one_criticalify(slicer))
    assert mp.slicer.is_slicer(out, allow_minpres=False)
    assert not out.is_kcritical


def _small_degree_rips_slicer():
    np.random.seed(0)
    points = three_annulus(50, 0)
    st = DegreeRips(points=points, ks=list(range(1, 10)), squeeze=False)
    return mp.Slicer(st)


@pytest.fixture(params=["core_delaunay", "degree_rips"])
def small_slicer(request):
    if request.param == "core_delaunay":
        return request.param, _small_core_delaunay_slicer()
    return request.param, _small_degree_rips_slicer()


def test_degree_rips_slicer_stores_explicit_contiguous_corners():
    points = np.asarray([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    st = DegreeRips(points=points, ks=[0, 1, 2, 4])
    assert st.filtration_container == "Flat"

    slicer = mp.Slicer(st)
    assert slicer.filtration_container == "Contiguous"
    assert slicer.is_kcritical
    np.testing.assert_array_equal(slicer.get_dimensions(), [0, 0, 0, 1, 1])
    assert [b.tolist() for b in slicer.get_boundaries()] == [[], [], [], [0, 1], [1, 2]]
    cells = [
        [[0, 3], [1, 2], [3, 0]],
        [[0, 3], [1, 2], [2, 1], [3, 0]],
        [[0, 3], [2, 2], [3, 0]],
        [[1, 2], [3, 0]],
        [[2, 2], [3, 0]],
    ]
    indptr, grades = slicer.get_filtrations(packed=True)
    np.testing.assert_array_equal(indptr, [0, 3, 7, 10, 12, 14])
    np.testing.assert_array_equal(grades, np.concatenate(cells))
    # Degree labels are the reversed negated ks, so degree coordinates only decode through the grid.
    radius_grid, degree_grid = slicer.filtration_grid
    np.testing.assert_array_equal(radius_grid, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(degree_grid, [-4.0, -2.0, -1.0, 0.0])

    physical = slicer.unsqueeze()
    assert physical.filtration_container == "Contiguous"
    physical_cells = [
        [[0, 0], [1, -1], [np.inf, -4]],
        [[0, 0], [1, -1], [2, -2], [np.inf, -4]],
        [[0, 0], [2, -1], [np.inf, -4]],
        [[1, -1], [np.inf, -4]],
        [[2, -1], [np.inf, -4]],
    ]
    physical_indptr, physical_grades = physical.get_filtrations(packed=True)
    np.testing.assert_array_equal(physical_indptr, indptr)
    np.testing.assert_array_equal(physical_grades, np.concatenate(physical_cells))

    restored = pickle.loads(pickle.dumps(slicer))
    assert restored == slicer
    assert restored.filtration_container == "Contiguous"
    for restored_axis, axis in zip(restored.filtration_grid, slicer.filtration_grid):
        np.testing.assert_array_equal(restored_axis, axis)


def test_one_criticalify_keeps_input_dimensions_small(small_slicer):
    kind, slicer = small_slicer
    assert slicer.num_parameters == 2

    input_dims = tuple(np.unique(slicer.get_dimensions()))
    out = _run_or_skip(lambda: mp.ops.one_criticalify(slicer))
    out_dims = np.unique(out.get_dimensions())
    assert np.array_equal(np.unique(slicer.get_dimensions()), input_dims)
    assert np.all(np.isin(input_dims, out_dims))
    assert kind in {"core_delaunay", "degree_rips"}


def test_one_criticalify_verbose_false_silences_backend_output(small_slicer, capfd):
    _, slicer = small_slicer

    capfd.readouterr()
    _run_or_skip(lambda: mp.ops.one_criticalify(slicer, verbose=False))
    captured = capfd.readouterr()

    assert captured.out == ""
    assert captured.err == ""


def test_one_criticalify_degree_force_resolution_profiles_small(small_slicer):
    kind, slicer = small_slicer

    for degree in (0, 1):
        out_degree = _run_or_skip(
            lambda: mp.ops.one_criticalify(
                slicer,
                degree=degree,
                force_resolution=False,
            )
        )
        assert out_degree.is_minpres
        assert not out_degree.is_minres
        assert tuple(np.unique(out_degree.get_dimensions())) == (degree, degree + 1)

        out_degree_res = _run_or_skip(
            lambda: mp.ops.one_criticalify(
                slicer,
                degree=degree,
                force_resolution=True,
            )
        )
        assert out_degree_res.is_minpres
        assert out_degree_res.is_minres
        if degree == 0:
            assert tuple(np.unique(out_degree_res.get_dimensions())) == (0, 1, 2)
        elif kind == "core_delaunay":
            assert tuple(np.unique(out_degree_res.get_dimensions())) == (1, 2, 3)
        else:
            assert tuple(np.unique(out_degree_res.get_dimensions())) == (1, 2)


def test_one_criticalify_reduce_outputs_profiles_small(small_slicer):
    _, slicer = small_slicer

    out_all = _run_or_skip(
        lambda: mp.ops.one_criticalify(
            slicer,
            reduce=True,
            force_resolution=False,
        )
    )
    assert isinstance(out_all, tuple)
    for i, block in enumerate(out_all):
        block_dims = np.unique(block.get_dimensions())
        if block_dims.size == 0:
            continue
        assert np.array_equal(block_dims, [i, i + 1])

    out_all_res = _run_or_skip(
        lambda: mp.ops.one_criticalify(
            slicer,
            reduce=True,
            force_resolution=True,
        )
    )
    assert isinstance(out_all_res, tuple)
    assert len(out_all_res) > 1
    for degree, block in enumerate(out_all_res):
        out_degree_res = _run_or_skip(
            lambda: mp.ops.one_criticalify(
                slicer,
                degree=degree,
                force_resolution=True,
            )
        )
        assert np.array_equal(
            np.unique(block.get_dimensions()),
            np.unique(out_degree_res.get_dimensions()),
        )


def test_one_criticalify_reduce_all_matches_degree_specific_by_matching_distance():
    hera = pytest.importorskip("multipers._hera_interface")
    if not hera.available():
        pytest.skip("Hera interface unavailable")

    points = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    slicer = mp.Slicer(DegreeRips(points=points, ks=[1, 2, 3], squeeze=False))

    out_all = _run_or_skip(
        lambda: mp.ops.one_criticalify(
            slicer,
            reduce=True,
            force_resolution=False,
        )
    )
    assert isinstance(out_all, tuple)

    for degree in (0, 1):
        out_degree = _run_or_skip(
            lambda: mp.ops.one_criticalify(
                slicer,
                degree=degree,
                force_resolution=False,
            )
        )
        assert matching_distance(
            out_all[degree],
            out_degree,
            degree=degree,
            strategy="monte_carlo",
            mc_nlines=64,
            mc_seed=4,
            mc_n_jobs=1,
        ) == pytest.approx(0.0, abs=1e-10)
        assert matching_distance(
            slicer,
            out_all[degree],
            degree=degree,
            strategy="monte_carlo",
            mc_nlines=64,
            mc_seed=4,
            mc_n_jobs=1,
        ) == pytest.approx(0.0, abs=1e-10)


def test_one_criticalify_hilbert_consistency_force_resolution_small(small_slicer):
    _, slicer = small_slicer
    out = _run_or_skip(lambda: mp.ops.one_criticalify(slicer))

    for degree in (0, 1):
        out_degree_res = _run_or_skip(
            lambda: mp.ops.one_criticalify(
                slicer,
                degree=degree,
                force_resolution=True,
            )
        )
        (sm_out,) = mp.signed_measure(out, degree=degree, invariant="hilbert")
        (sm_degree_res,) = mp.signed_measure(
            out_degree_res,
            degree=degree,
            invariant="hilbert",
        )
        assert_sm(
            sm_out,
            sm_degree_res,
            exact=False,
            max_error=1e-8,
            threshold=1,
            reg=0,
        )
