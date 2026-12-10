import pickle as pkl

import gudhi as gd
import numpy as np
import pytest
from numpy import array

import multipers as mp
import multipers.array_api.numpy as npapi
import multipers.slicer as mps
from multipers.tests import assert_sm, random_st
import multipers._2pac_interface as _2pac_interface
import multipers._function_delaunay_interface as _function_delaunay_interface
import multipers._mpfree_interface as _mpfree_interface

mpfree_flag = _mpfree_interface.available()
fd_flag = _function_delaunay_interface.available()


@pytest.mark.parametrize(
    "backend,vineyard,column",
    [
        ("matrix", vineyard, column)
        for vineyard in (False, True)
        for column in sorted(mps.available_columns)
    ]
    + [
        ("clement", True, column)
        for column in sorted(mps.available_columns)
        if "Clement" in mps.available_pers_backend
    ]
    + [
        ("graph", False, "UNORDERED_SET"),
        ("graph", True, "UNORDERED_SET"),
        ("gudhicohomology", False, "UNORDERED_SET"),
    ],
)
def test_1(backend, vineyard, column):
    slicer_factory = mp.Slicer(
        return_type_only=True, backend=backend, vineyard=vineyard, column_type=column
    )
    slicer = slicer_factory(
        [[], [], [0, 1]],
        np.asarray([0, 0, 1], dtype=np.int32),
        np.asarray([[0, 1], [1, 0], [1, 1]], dtype=np.float64),
    )
    barcode = slicer.persistence_on_line(
        [0, 0], [1, 1], ignore_infinite_filtration_values=False
    )
    np.testing.assert_array_equal(sorted(map(tuple, barcode[0])), [[1, 1], [1, np.inf]])
    np.testing.assert_array_equal(barcode[1], np.empty((0, 2)))


def test_2():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0, 1])
    st.insert([1], [1, 0])
    st.insert([0, 1], [1, 1])
    st.insert([0, 1, 2], [2, 2])
    slicer = mp.Slicer(st, dtype=st.dtype)
    assert mp.slicer.to_simplextree(slicer) == st
    assert mp.SimplexTreeMulti(slicer, dtype=st.dtype, kcritical=st.is_kcritical) == st


def test_3():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0, 1])
    st.insert([1], [1, 0])
    st.insert([0, 1], [1, 1])
    sm = mp.signed_measure(st, invariant="rank", degree=0)
    sm3 = mp.signed_measure(mp.Slicer(st, dtype=np.float64), invariant="rank", degree=0)

    ((pts, w),) = mp.signed_measure(
        mp.Slicer(st, dtype=np.int32), invariant="rank", degree=0
    )
    pts = np.array(pts, dtype=float)
    pts[pts == mp.grids._inf_value(np.int32)] = np.inf
    sm2 = ((pts, w),)

    it = [
        (
            array(
                [
                    [0.0, 1.0, np.inf, np.inf],
                    [1.0, 0.0, np.inf, np.inf],
                    [1.0, 1.0, np.inf, np.inf],
                ]
            ),
            array([1, 1, -1]),
        )
    ]
    assert_sm(sm, it)
    assert_sm(sm2, it)
    assert_sm(sm3, it)


def test_make_filtration_non_decreasing_propagates_transitively():
    slicer_type = mp.Slicer(return_type_only=True, dtype=np.float64)
    slicer = slicer_type(
        [[], [0, 2], [], [], [5], [1, 6], [2, 3]],
        np.asarray([0, 1, 0, 0, 3, 2, 2], dtype=np.int32),
        np.asarray(
            [[0, 2, 1], [0, 2, 0], [0, 1, 2], [3, 4, 5], [6, 4, 2], [3, 4, 3], [1, 2, 4]],
            dtype=np.float64,
        ),
    )

    slicer.make_filtration_non_decreasing()

    got = np.asarray(slicer.get_filtrations(), dtype=np.float64)
    expected = np.asarray(
        [[0, 2, 1], [0, 2, 2], [0, 1, 2], [3, 4, 5], [6, 4, 5], [3, 4, 5], [3, 4, 5]],
        dtype=np.float64,
    )
    assert np.array_equal(got, expected)


def test_rank_custom():
    B = [[], [0], [0], [0], [0]]
    F = np.asarray([[0, 0], [2, 1], [1, 2], [3, 0], [0, 3]], dtype=np.uint32)
    D = np.asarray([0, 1, 1, 1, 1])
    s = mp.Slicer(return_type_only=True, dtype=np.int32)(B, D, F)
    ((pts, w),) = mp.signed_measure(s, invariant="rank", degree=0)
    assert np.array_equal(
        pts,
        [
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 2.0, 1.0],
            [0.0, 0.0, 2.0, 2.0],
            [0.0, 0.0, 3.0, 1.0],
        ],
    )
    assert np.array_equal(w, [-1, 1, -1, 1, 1])
    B = [[]]
    D = np.asarray([0])
    F = np.asarray([[0, 0]], dtype=float)
    s = mp.Slicer(return_type_only=True)(B, D, F)
    ((a, b),) = mp.signed_measure(
        s,
        invariant="rank",
        degree=0,
    )
    assert np.array_equal(a, [[0, 0, np.inf, np.inf]])
    assert np.array_equal(b, [1])


def test_representative_cycles():
    truc = [
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {2, 3},
        {4, 5},
        {0, 2},
        {0, 1},
        {1, 3},
        {1, 2},
        {7, 11, 12},
        {9, 10, 12},
        {5, 6},
        {2, 4},
        {4, 6},
        {8, 15, 17},
        {3, 6},
    ]
    truc = [list(machin) for machin in truc]
    slicer = mp.Slicer(return_type_only=True, vineyard=True)(
        truc,
        np.array([max(len(x) - 1, 0) for x in truc]),
        np.array([list(range(len(truc))), list(range(len(truc)))], dtype=np.double).T,
    )
    slicer.compute_persistence(one_filtration=list(range(len(truc))))
    cycles = slicer.get_representative_cycles()
    assert len(cycles) == 3, f"There should be 3 dimensions here, found {len(cycles)}"
    assert len(cycles[0]) == 7, (
        f"Invalid number of 0-cycles, got {np.asarray(cycles[0]).size}"
    )
    for c in cycles[1]:
        assert (np.unique(cycles[1][0], return_counts=True)[1] == 2).all(), (
            f"Found a non-cycle, {cycles[1][0]}"
        )
    assert len(cycles[2]) == 0, "Found a 2-cycle, which should not exist"


def test_representative_cycles_intersect_points_descends_boundaries():
    boundaries = [
        [],
        [],
        [],
        [],
        [],  # isolated vertex
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 2],
        [1, 3],
        [2, 3],
        [5, 6, 8],
        [5, 7, 9],
        [6, 7, 10],
        [8, 9, 10],
        [11, 12, 13, 14],
    ]
    dimensions = np.asarray([0] * 5 + [1] * 6 + [2] * 4 + [3], dtype=np.int32)
    filtration = np.asarray([0] * 5 + [1] * 10 + [2], dtype=np.float64)
    slicer = mp.Slicer(return_type_only=True, vineyard=True, dtype=np.float64)(
        boundaries,
        dimensions,
        np.column_stack((filtration, filtration)),
    )
    slicer.compute_persistence(one_filtration=filtration)

    assert len(slicer.get_representative_cycles(intersect_points=np.asarray([4], dtype=np.uint32))[0]) == 1
    assert slicer.get_representative_cycles(intersect_points=np.asarray([100], dtype=np.uint32))[0] == []

    cycles = slicer.get_representative_cycles()[2]
    assert len(cycles) == 1
    filtered = slicer.get_representative_cycles(intersect_points=np.asarray([0], dtype=np.uint32))[2]
    assert len(filtered) == 1
    assert [boundary.tolist() for boundary in filtered[0]] == [boundary.tolist() for boundary in cycles[0]]
    assert slicer.get_representative_cycles(intersect_points=np.asarray([4], dtype=np.uint32))[2] == []
    assert slicer.get_representative_cycles(intersect_points=np.asarray([100], dtype=np.uint32))[2] == []


# def test_pruning():
#     from multipers.tests import random_st
#
#     st = random_st(num_parameters=3, max_dim=4)
#     s = mp.Slicer(st)
#     s.prune_above_dimension(2)
#     s2 = mp.Slicer(s, max_dim=2)
#     assert s.get_dimensions()[-1] == 2, "Failed to prune dimension"
#     st.prune_above_dimension(2)
#     assert (s.get_dimensions() == s2.get_dimensions()).all(), (
#         "pruned dimensions do not coincide"
#     )
#     assert s.get_boundaries() == s2.get_boundaries(), "Boundaries changed"
#     assert (s.get_filtrations_values() == s2.get_filtrations_values()).all(), (
#         "Filtrations have changed"
#     )


def test_scc():
    import numpy as np

    import multipers as mp
    from multipers.distances import sm_distance
    from multipers.tests import random_st

    st = random_st(npts=500, num_parameters=2)
    s = mp.Slicer(st, dtype=np.float64)
    s.to_scc("truc.scc", degree=1)
    s2 = mp.Slicer("truc.scc")
    (a,) = mp.signed_measure(s)
    (b,) = mp.signed_measure(s2)
    assert sm_distance(a, b) < np.finfo(np.float64).resolution * s.num_generators

    st = random_st(npts=500)
    s = mp.Slicer(st).grid_squeeze(inplace=True)
    s.filtration_grid = None
    s.to_scc("truc.scc", degree=1)
    s2 = mp.Slicer("truc.scc", dtype=np.float64)
    (a,) = mp.signed_measure(s)
    (b,) = mp.signed_measure(s2)
    assert sm_distance(a, b) == 0

    st = random_st(npts=200)
    s = mp.Slicer(st).grid_squeeze(inplace=True)
    s.filtration_grid = None
    s.to_scc(
        "truc.scc",
    )
    if _mpfree_interface.available():
        s2 = mp.Slicer("truc.scc", dtype=np.float64).minpres(1)
        (a,) = mp.signed_measure(s, degree=1)
        (b,) = mp.signed_measure(s2, degree=1)
        assert sm_distance(a, b) == 0
    else:
        pytest.skip("Skipped a test because the mpfree backend is unavailable.")


def test_bitmap():
    img = np.random.uniform(size=(12, 10, 11, 2))
    num_parameters = img.shape[-1]
    s = mp.filtrations.Cubical(img)
    num_vertices = np.searchsorted(s.get_dimensions(), 1)
    assert num_vertices == np.prod(img.shape[:-1])
    assert s.num_parameters == num_parameters
    assert s.dimension == img.ndim - 1
    assert np.all(
        np.asarray(s.get_filtrations()[:num_vertices])
        == img.reshape(-1, num_parameters)
    )


def test_get_filtrations_view_flag_one_critical():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 1.0])
    st.insert([1], [2.0, 3.0])
    st.insert([0, 1], [4.0, 5.0])
    s = mp.Slicer(st)

    copied = s.get_filtrations(view=False)
    assert isinstance(copied, np.ndarray)
    assert copied.shape == (len(s), s.num_parameters)

    viewed = s.get_filtrations(view=True)
    assert all(not row.flags.writeable for row in viewed)
    with pytest.raises(ValueError):
        viewed[0][0] += 10.0
    np.testing.assert_array_equal(viewed, copied)

    copied_after = s.get_filtrations(view=False)
    copied_after[0, 0] = copied_after[0, 0] + 5.0
    assert not np.isclose(copied_after[0, 0], s.get_filtrations(view=True)[0][0])

    copied_alias = s.get_filtrations(copy=True)
    viewed_alias = s.get_filtrations(copy=False)
    assert isinstance(copied_alias, np.ndarray)
    assert not viewed_alias.flags.writeable


def test_get_filtration_single_view_one_critical():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 1.0])
    st.insert([1], [2.0, 3.0])
    st.insert([0, 1], [4.0, 5.0])
    s = mp.Slicer(st)

    f0 = s.get_filtration(0)
    assert not f0.flags.writeable
    with pytest.raises(ValueError):
        f0[0] += 10.0
    np.testing.assert_array_equal(f0, [0.0, 1.0])
    assert np.allclose(s.get_filtration(-1), s.get_filtrations(view=True)[-1])

    with pytest.raises(IndexError):
        s.get_filtration(len(s))


def test_get_boundaries_copy_and_packed_one_critical():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 1.0])
    st.insert([1], [2.0, 3.0])
    st.insert([0, 1], [4.0, 5.0])
    s = mp.Slicer(st)

    boundaries = s.get_boundaries()
    assert isinstance(boundaries, tuple)
    assert all(isinstance(row, np.ndarray) for row in boundaries)

    assert all(not row.flags.writeable for row in boundaries)
    with pytest.raises(ValueError):
        boundaries[-1][0] = 123
    refreshed = s.get_boundaries()
    np.testing.assert_array_equal(refreshed[-1], [0, 1])

    indptr, indices = s.get_boundaries(packed=True)
    rebuilt = tuple(indices[indptr[i] : indptr[i + 1]] for i in range(len(indptr) - 1))
    assert len(rebuilt) == len(boundaries)
    for a, b in zip(refreshed, rebuilt):
        assert np.array_equal(a, b)
    assert not indptr.flags.writeable
    assert not indices.flags.writeable


def test_get_filtrations_packed_one_critical_raises():
    st = mp.SimplexTreeMulti(num_parameters=2)
    st.insert([0], [0.0, 1.0])
    st.insert([1], [2.0, 3.0])
    st.insert([0, 1], [4.0, 5.0])
    s = mp.Slicer(st)

    with pytest.raises(ValueError):
        s.get_filtrations(packed=True)


def test_get_filtrations_packed_multicritical():
    x = np.random.uniform(size=(100, 2))
    st = mp.filtrations.CoreDelaunay(x, ks=np.arange(1, 8).tolist())
    s = mp.Slicer(st)
    if not s.is_kcritical:
        pytest.skip("Expected k-critical slicer for packed multicritical test.")

    indptr, grades = s.get_filtrations(packed=True)
    dense = s.get_filtrations(view=False)

    assert indptr.shape == (len(s) + 1,)
    assert indptr[0] == 0
    assert indptr[-1] == grades.shape[0]
    assert grades.shape[1] == s.num_parameters

    num_check = min(len(s), 30)
    for i in range(num_check):
        a = np.asarray(dense[i], dtype=np.float64).reshape(-1, s.num_parameters)
        b = grades[indptr[i] : indptr[i + 1]]
        assert np.allclose(a, b)

    with pytest.raises(ValueError):
        s.get_filtrations(view=True, packed=True)


def test_get_filtration_single_view_multicritical():
    x = np.random.uniform(size=(100, 2))
    st = mp.filtrations.CoreDelaunay(x, ks=np.arange(1, 8).tolist())
    s = mp.Slicer(st)
    if not s.is_kcritical:
        pytest.skip(
            "Expected k-critical slicer for multicritical single filtration test."
        )

    all_views = s.get_filtrations(view=True)
    for i in [0, min(len(s) - 1, 5), -1]:
        got = np.asarray(s.get_filtration(i), dtype=np.float64).reshape(
            -1, s.num_parameters
        )
        ref = np.asarray(all_views[i], dtype=np.float64).reshape(-1, s.num_parameters)
        assert np.allclose(got, ref)


def test_get_boundaries_packed_multicritical():
    x = np.random.uniform(size=(100, 2))
    st = mp.filtrations.CoreDelaunay(x, ks=np.arange(1, 8).tolist())
    s = mp.Slicer(st)
    if not s.is_kcritical:
        pytest.skip("Expected k-critical slicer for packed boundaries test.")

    boundaries = s.get_boundaries()
    indptr, indices = s.get_boundaries(packed=True)

    assert indptr.shape == (len(s) + 1,)
    assert indptr[0] == 0
    assert indptr[-1] == indices.shape[0]

    num_check = min(len(s), 30)
    for i in range(num_check):
        expected = boundaries[i]
        got = indices[indptr[i] : indptr[i + 1]]
        assert np.array_equal(expected, got)


def test_get_filtrations_unsqueeze_multicritical():
    from multipers.grids import evaluate_in_grid

    x = np.random.uniform(size=(100, 2))
    st = mp.filtrations.CoreDelaunay(x, ks=np.arange(1, 8).tolist())
    s = mp.Slicer(st)
    if not s.is_kcritical:
        pytest.skip("Expected k-critical slicer for multicritical unsqueeze test.")

    ss = s.grid_squeeze()
    out = ss.get_filtrations(unsqueeze=True)

    idx, grades = ss.get_filtrations(packed=True)
    unsqueezed_grades = evaluate_in_grid(np.asarray(grades).copy(), ss.filtration_grid)

    num_check = min(len(ss), 30)
    for i in range(num_check):
        expected = unsqueezed_grades[idx[i] : idx[i + 1]]
        got = np.asarray(out[i], dtype=np.float64).reshape(-1, ss.num_parameters)
        assert np.allclose(got, expected)


def test_get_filtrations_unsqueeze_decodes_infinite_codes_per_axis():
    inf, imax, imin = np.inf, np.iinfo(np.int32).max, np.iinfo(np.int32).min
    vertices = ([[]] * 4, np.zeros(4, dtype=np.int32))
    # Axes of lengths 2 and 3: a code past its axis (its length or the int32 maximum) is +inf, the minimum -inf.
    grid = (np.array([0.5, 1.5]), np.array([1.0, 2.0, 3.0]))
    codes = mp.Slicer(return_type_only=True, dtype=np.int32)(
        *vertices, np.array([[1, 2], [2, 0], [0, 3], [imax, imin]], dtype=np.int32)
    )
    codes.filtration_grid = grid
    np.testing.assert_array_equal(
        codes.get_filtrations(unsqueeze=True),
        [[1.5, 3.0], [inf, 1.0], [0.5, inf], [inf, -inf]],
    )
    # Float codes follow the physical +-inf convention.
    floats = mp.Slicer(return_type_only=True, dtype=np.float64)(
        *vertices, np.array([[1, 2], [2, 0], [0, 3], [inf, -inf]], dtype=np.float64)
    )
    floats.filtration_grid = grid
    np.testing.assert_array_equal(
        floats.get_filtrations(unsqueeze=True), codes.get_filtrations(unsqueeze=True)
    )
    # Coarsening past the grid writes the axis length, which `unsqueeze` also reads as +inf.
    physical = mp.Slicer(return_type_only=True, dtype=np.float64)(
        *vertices, np.array([[1, 2], [2, 0], [0, 3], [inf, 0]], dtype=np.float64)
    )
    squeezed = physical.grid_squeeze(([0.0, 1.0], [0.0, 1.0, 2.0]))
    np.testing.assert_array_equal(squeezed.get_filtrations(), [[1, 2], [2, 0], [0, 3], [2, 0]])
    got = squeezed.get_filtrations(unsqueeze=True)
    np.testing.assert_array_equal(got, [[1.0, 2.0], [inf, 0.0], [0.0, inf], [inf, 0.0]])
    np.testing.assert_array_equal(got, squeezed.unsqueeze().get_filtrations())


def test_get_filtrations_unsqueeze_keeps_degree_rips_absent_radius_infinite():
    inf = np.inf
    st = mp.filtrations.DegreeRips(
        points=np.array([[0.0], [1.0], [3.0]]), ks=[0, 1, 2, 4], threshold_radius=2.0
    )
    slicer = mp.Slicer(st)
    assert slicer.is_squeezed and slicer.is_kcritical
    # No simplex has four incident edges: the degree-4 generators keep the radius sentinel (the axis length 3).
    _, codes = slicer.get_filtrations(packed=True)
    assert np.any(np.asarray(codes)[:, 0] == 3)
    got = slicer.get_filtrations(unsqueeze=True)
    expected = [
        [[0, 0], [1, -1], [inf, -4]],
        [[0, 0], [1, -1], [2, -2], [inf, -4]],
        [[0, 0], [2, -1], [inf, -4]],
        [[1, -1], [inf, -4]],
        [[2, -1], [inf, -4]],
    ]
    assert len(got) == len(expected)
    for cell, unsqueezed, value in zip(got, slicer.unsqueeze().get_filtrations(), expected):
        np.testing.assert_array_equal(cell, value)
        np.testing.assert_array_equal(cell, unsqueezed)


@pytest.mark.skipif(
    not fd_flag or not mpfree_flag,
    reason="Skipped function_delaunay/minpres test because the backend is unavailable.",
)
@pytest.mark.parametrize("dim", [1, 2, 3, 4])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_external(dim, degree):
    if degree >= dim:
        return
    X = np.random.uniform(size=(100, dim))
    f = np.random.uniform(size=(X.shape[0]))
    fd = mp.filtrations.DelaunayLowerstar(X, f)
    assert mp.simplex_tree_multi.is_simplextree_multi(fd)
    assert np.array_equal(np.unique(mp.Slicer(fd).get_dimensions()), np.arange(dim + 2))
    fd_ = mp.filtrations.DelaunayLowerstar(X, f, reduce_degree=degree)
    assert mps.is_slicer(fd_)
    assert np.array_equal(
        np.unique(fd_.get_dimensions()), [degree, degree + 1, degree + 2]
    )  ## only does presentations
    fd_ = mp.Slicer(fd).minpres(degree=degree)
    assert np.array_equal(
        np.unique(fd_.get_dimensions()), [degree, degree + 1, degree + 2]
    )  ## resolution by default


def test_pkl():
    for num_params in range(1, 4):
        img = np.random.uniform(size=(20, 20, num_params))
        img2 = np.array(img)
        img2[0, 0, 0] += 1
        s = mp.filtrations.Cubical(img)
        s2 = mp.filtrations.Cubical(img2)
        s3 = type(s)(
            s.get_boundaries()[:-1], s.get_dimensions()[:-1], s.get_filtrations()[:-1]
        )
        s4 = type(s)(s.get_boundaries(), s.get_dimensions() + 1, s.get_filtrations())
        assert len(s) > np.prod(img.shape[:-1]) + 1
        assert s == s.copy()
        assert s != s2
        assert s != s3
        assert s != s4
        restored = pkl.loads(pkl.dumps(s))
        assert s == restored
        assert restored.minpres_degree == s.minpres_degree


def test_colexical():
    from multipers.distances import sm_distance
    from multipers.tests import random_st

    s = mp.Slicer(random_st())
    (s1,) = mp.signed_measure(s, degree=1)
    (s2,) = mp.signed_measure(s.to_colexical(), degree=1)
    assert np.isclose(
        sm_distance(
            s1,
            s2,
        ),
        0.0,
    )

    _s = s.to_colexical()
    F = np.array(_s.get_filtrations())
    dims = _s.get_dimensions()
    dims_shift = np.searchsorted(dims, np.unique(dims)[1:])
    G = F[1:] - F[:-1]
    num_parameters = G.shape[1]
    idx = np.arange(G.shape[0])
    for i in range(num_parameters - 1, 0, -1):
        idx = np.argwhere(G[idx, i] < 0).squeeze()
    for stuff in idx:
        assert stuff + 1 in dims_shift, "Colexical sort issue"


def test_clean_filtration_grid():
    x = np.random.uniform(size=(100, 2))
    from multipers.filtrations import RipsCodensity

    st = RipsCodensity(x, bandwidth=0.1)
    st = st.grid_squeeze()
    st.collapse_edges(-1, auto_clean=False)
    st.expansion(2)
    s = [len(f) for f in st.filtration_grid]
    st2 = st.copy()
    st2._clean_filtration_grid()
    s2 = [len(f) for f in st2.filtration_grid]
    assert s2[0] < s[0] and s2[1] <= s[1]
    (sm1,) = mp.signed_measure(st, degree=1)
    (sm2,) = mp.signed_measure(st2, degree=1)
    assert_sm(sm1, sm2)

    s = mp.Slicer(st)
    s2 = mp.Slicer(st)
    s2._clean_filtration_grid()
    a = [len(f) for f in s.filtration_grid]
    b = [len(f) for f in s2.filtration_grid]
    assert b[0] < a[0] and b[1] <= a[1]
    (sm1,) = mp.signed_measure(s, degree=1)
    (sm2,) = mp.signed_measure(s2, degree=1)
    assert_sm(sm1, sm2)


@pytest.mark.skipif(
    not np.any(
        [a().is_kcritical for a in mp.simplex_tree_multi.available_simplextrees]
    ),
    reason="kcritical simplextree not compiled, skipping this test",
)
def test_slicer_grid_squeeze_roundtrip_on_gudhi_and_multipers_simplextree():
    pts = np.random.uniform(size=(100, 2))
    st_gudhi = gd.AlphaComplex(points=pts).create_simplex_tree()
    st1 = mp.SimplexTreeMulti(st_gudhi)
    st2 = mp.filtrations.CoreDelaunay(points=pts, ks=np.arange(1, 50))

    for st_ in [st1, st2]:
        grid = mp.grids.compute_grid(st_)
        st_sq = st_.grid_squeeze(grid)

        # The squeezed tree keeps its float dtype, Slicer.grid_squeeze stores int32 coordinates:
        # compare grids, grades evaluated on them, and a slice through either evaluation.
        from_tree, from_slicer = mp.Slicer(st_sq), mp.Slicer(st_).grid_squeeze()
        for axis, other in zip(
            from_tree.filtration_grid, from_slicer.filtration_grid, strict=True
        ):
            np.testing.assert_array_equal(axis, other)
        assert from_tree.unsqueeze() == from_slicer.unsqueeze()
        basepoint, direction = np.zeros(st_.num_parameters), np.ones(st_.num_parameters)
        for bars, other in zip(
            from_slicer.persistence_on_line(basepoint, direction),
            from_tree.unsqueeze().persistence_on_line(basepoint, direction),
            strict=True,
        ):
            np.testing.assert_array_equal(bars, other)
        assert (
            mp.Slicer(st_)._simplify_filtration()
            == mp.Slicer(st_sq).unsqueeze()._simplify_filtration()
        )


# Vertices 0, 1, 2 and edges 3 = 01, 4 = 12, 5 = 02. Swapping the arrivals of edges 4 and 5 exchanges the edge that
# kills vertex 2 with the one closing the cycle; the final tie keeps a vineyard's previous order.
_TRIANGLE_BOUNDARIES = [[], [], [], [0, 1], [1, 2], [0, 2]]
_TRIANGLE_DIMENSIONS = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
_TRIANGLE_SLICES = np.array([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 5, 4], [0, 1, 2, 3, 4, 4]])
_TRIANGLE_VINE_ORDERS = ([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 5, 4], [0, 1, 2, 3, 5, 4])
# Endpoint IDs per degree, in the slots of the first slice (an essential death is -1).
_TRIANGLE_VINE_SLOTS = (
    ([[0, -1], [1, 3], [2, 4]], [[5, -1]]),
    ([[0, -1], [1, 3], [2, 5]], [[4, -1]]),
    ([[0, -1], [1, 3], [2, 5]], [[4, -1]]),
)
_DTYPES = sorted(mps.available_dtype, key=lambda dtype: np.dtype(dtype).name)


def _triangle(backend, vineyard, dtype=np.float64):
    grades = np.array([[0, 0], [1, 0], [0, 2], [1, 1], [2, 2], [1, 3]], dtype=dtype)
    return mp.Slicer(return_type_only=True, backend=backend, vineyard=vineyard, dtype=dtype)(
        _TRIANGLE_BOUNDARIES, _TRIANGLE_DIMENSIONS, grades
    )


def _graph_oracle(order):
    """Elder-rule H0 pairs and essential H1 births of the triangle, as sorted endpoint IDs, for a total cell order."""
    position = {cell: rank for rank, cell in enumerate(order)}
    parent = {}

    def root(vertex):
        while parent[vertex] != vertex:
            vertex = parent[vertex]
        return vertex

    h0, h1 = [], []
    for cell in order:
        boundary = _TRIANGLE_BOUNDARIES[cell]
        if not boundary:
            parent[cell] = cell
            continue
        first, second = root(boundary[0]), root(boundary[1])
        if first == second:
            h1.append([cell, -1])
            continue
        young, old = sorted((first, second), key=position.__getitem__, reverse=True)
        h0.append([young, cell])
        parent[young] = old
    h0 += [[vertex, -1] for vertex in parent if parent[vertex] == vertex]
    return sorted(h0), sorted(h1)


def _sorted_rows(rows):
    rows = np.asarray(rows).reshape(-1, 2)
    return rows[np.lexsort(rows.T[::-1])]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_graph_vineyard_slots_follow_matrix(dtype):
    slicers = {backend: _triangle(backend, True, dtype) for backend in ("graph", "matrix")}
    first_slots = {}
    for step, (values, order) in enumerate(zip(_TRIANGLE_SLICES, _TRIANGLE_VINE_ORDERS)):
        current = {}
        for backend, slicer in slicers.items():
            if step == 0:
                slicer.initialize_persistence_computation(one_filtration=values)
            else:
                slicer.update_persistence_computation(one_filtration=values)
            bars = [np.asarray(degree_bars) for degree_bars in slicer.get_barcode_idx()]
            if step == 0:
                first_slots[backend] = [np.lexsort(degree_bars.T[::-1]) for degree_bars in bars]
            # A bar keeps its slot through vineyard swaps on the initialized basis.
            current[backend] = [degree_bars[slots] for degree_bars, slots in zip(bars, first_slots[backend])]
        for degree, expected in enumerate(_TRIANGLE_VINE_SLOTS[step]):
            np.testing.assert_array_equal(current["graph"][degree], expected)
            np.testing.assert_array_equal(current["matrix"][degree], expected)
            np.testing.assert_array_equal(_sorted_rows(expected), _graph_oracle(order)[degree])


@pytest.mark.parametrize("vineyard", [False, True])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_graph_scalar_batches_match_matrix(dtype, vineyard):
    out = {
        backend: _triangle(backend, vineyard, dtype).compute_persistence(_TRIANGLE_SLICES.astype(dtype))
        for backend in ("graph", "matrix")
    }
    inf = _triangle("graph", vineyard, dtype)._inf_value
    # Edge 5 arrives at 4 in the second slice and the edges tie at 4 in the third.
    expected_h1 = ([[5, inf]], [[5, inf]], [[4, inf]])
    assert len(out["graph"]) == len(out["matrix"]) == len(_TRIANGLE_SLICES)
    for graph, matrix, h1 in zip(out["graph"], out["matrix"], expected_h1):
        for degree, expected in enumerate(([[0, inf], [1, 3], [2, 4]], h1)):
            np.testing.assert_array_equal(_sorted_rows(graph[degree]), expected)
            np.testing.assert_array_equal(_sorted_rows(matrix[degree]), expected)


def _packed_kcritical_factory_arrays(width=2):
    # Two parallel edges form a genuine F2 cycle, with an empty-lifetime filling.
    grades = np.array(
        [[-0.0, 2.0], [2.0, 0.0], [0.0, 0.0], [2.0, 2.0], [3.0, 1.0]],
        dtype=np.float64,
    )
    if width != 2:
        grades = np.column_stack(
            [grades, np.zeros((len(grades), width - 2), dtype=np.float64)]
        )
    return [
        np.array([0, 0, 0, 2, 4, 6], dtype=np.int64),
        np.array([0, 1, 0, 1, 2, 3], dtype=np.int32),
        np.array([0, 0, 1, 1, 2], dtype=np.int32),
        np.array([0, 2, 3, 5, 5, 5], dtype=np.int64),
        grades,
    ]


@pytest.mark.parametrize("width", [2, 3, 5])
def test_packed_kcritical_factory_values_pickle_and_input_ownership(width):
    from multipers import _slicer_nanobind as slicer_nb

    arrays = _packed_kcritical_factory_arrays(width)
    expected = [a.copy() for a in arrays]
    slicer = slicer_nb._from_packed(*arrays)
    configured = mp.Slicer(
        return_type_only=True,
        vineyard=False,
        kcritical=True,
        dtype=np.float64,
        backend="Matrix",
        filtration_container="Contiguous",
    )
    assert callable(configured)
    configured_slicer = configured()
    assert configured_slicer.is_kcritical == slicer.is_kcritical
    assert configured_slicer.is_vine == slicer.is_vine
    assert configured_slicer.pers_backend == slicer.pers_backend
    assert np.dtype(configured_slicer.dtype) == np.dtype(slicer.dtype)
    assert mps.is_slicer(slicer)
    assert slicer.num_parameters == width
    assert not slicer.is_minpres
    assert not slicer.is_minres
    assert slicer.filtration_grid is None
    # Inputs may be mutated/released immediately; no native view may borrow them.
    for a in arrays:
        a.fill(99)
    del arrays
    boundaries = [
        expected[1][expected[0][i] : expected[0][i + 1]].tolist()
        for i in range(len(expected[2]))
    ]
    lifetimes = [
        expected[4][expected[3][i] : expected[3][i + 1]]
        for i in range(len(expected[2]))
    ]
    reference = mp.Slicer(slicer, return_type_only=True)(
        boundaries, expected[2], lifetimes
    )
    reference_bars = reference.persistence_on_line(np.zeros(width), np.ones(width))
    for restored in (slicer, pkl.loads(pkl.dumps(slicer))):
        np.testing.assert_array_equal(restored.get_dimensions(), expected[2])
        for actual, wanted in zip(restored.get_boundaries(packed=True), expected[:2]):
            np.testing.assert_array_equal(actual, wanted)
        offsets, grades = restored.get_filtrations(packed=True)
        np.testing.assert_array_equal(offsets, expected[3])
        np.testing.assert_array_equal(grades, expected[4])
        assert restored.num_parameters == width
        for actual_bars, wanted_bars in zip(
            restored.persistence_on_line(np.zeros(width), np.ones(width)),
            reference_bars,
        ):
            np.testing.assert_array_equal(actual_bars, wanted_bars)


@pytest.mark.parametrize("width", [0, 1, 2, 5])
@pytest.mark.parametrize("cells", [0, 3])
def test_packed_kcritical_factory_empty_lifetimes_and_schema(width, cells):
    from multipers import _slicer_nanobind as slicer_nb

    slicer = slicer_nb._from_packed(
        np.zeros(cells + 1, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        np.zeros(cells, dtype=np.int32),
        np.zeros(cells + 1, dtype=np.int64),
        np.empty((0, width), dtype=np.float64),
    )
    expected_width = width if cells else 0
    assert len(slicer) == cells
    assert slicer.num_parameters == expected_width
    offsets, grades = slicer.get_filtrations(packed=True)
    np.testing.assert_array_equal(offsets, np.zeros(cells + 1, dtype=np.int64))
    expected_shape = (cells, 0) if width == 0 else (0, expected_width)
    assert grades.shape == expected_shape
    restored = pkl.loads(pkl.dumps(slicer))
    assert restored.num_parameters == expected_width
    np.testing.assert_array_equal(restored.get_filtrations(packed=True)[0], offsets)
    assert restored.get_filtrations(packed=True)[1].shape == expected_shape


def test_packed_kcritical_factory_first_empty_lifetime_preserves_later_rows():
    from multipers import _slicer_nanobind as slicer_nb

    grades = np.array([[1.0, np.inf, -np.inf], [np.inf, 2.0, -np.inf]])
    offsets = np.array([0, 0, 2], dtype=np.int64)
    slicer = slicer_nb._from_packed(
        np.zeros(3, dtype=np.int64),
        np.empty(0, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
        offsets,
        grades,
    )
    actual_offsets, actual_grades = slicer.get_filtrations(packed=True)
    np.testing.assert_array_equal(actual_offsets, offsets)
    np.testing.assert_array_equal(actual_grades, grades)
    assert slicer.get_filtration(0).shape == (0, 3)


@pytest.mark.parametrize(
    "slot,replacement",
    [
        (0, np.array([], dtype=np.int64)),
        (0, np.array([0, 0, 0, 2, 4], dtype=np.int64)),
        (0, np.array([1, 1, 1, 3, 5, 6], dtype=np.int64)),
        (0, np.array([0, 0, -1, 2, 4, 6], dtype=np.int64)),
        (0, np.array([0, 0, 0, 4, 2, 6], dtype=np.int64)),
        (0, np.array([0, 0, 0, 2, 4, 7], dtype=np.int64)),
        (0, np.array([0, 0, 0, 2, 4, 5], dtype=np.int64)),
        (1, np.array([-1, 1, 0, 1, 2, 3], dtype=np.int32)),
        (1, np.array([2, 1, 0, 1, 2, 3], dtype=np.int32)),
        (1, np.array([0, 1, 0, 1, 0, 3], dtype=np.int32)),
        (2, np.array([0, 0, -1, 1, 2], dtype=np.int32)),
        (2, np.array([0, 0, 0, 1, 2], dtype=np.int32)),
        (2, np.array([0, 0, 2, 1, 2], dtype=np.int32)),
        (2, np.zeros(4, dtype=np.int32)),
        (3, np.array([], dtype=np.int64)),
        (3, np.array([0, 2, 3, 5, 5], dtype=np.int64)),
        (3, np.array([1, 2, 3, 5, 5, 5], dtype=np.int64)),
        (3, np.array([0, -1, 3, 5, 5, 5], dtype=np.int64)),
        (3, np.array([0, 3, 2, 5, 5, 5], dtype=np.int64)),
        (3, np.array([0, 2, 3, 5, 5, 6], dtype=np.int64)),
        (3, np.array([0, 2, 3, 4, 4, 4], dtype=np.int64)),
        (4, np.full((5, 2), np.nan, dtype=np.float64)),
        (4, np.empty((1, 0), dtype=np.float64)),
    ],
)
def test_packed_kcritical_factory_rejects_malformed_native_input(slot, replacement):
    from multipers import _slicer_nanobind as slicer_nb

    arrays = _packed_kcritical_factory_arrays()
    arrays[slot] = replacement
    before = [a.copy() for a in arrays]
    with pytest.raises(ValueError):
        slicer_nb._from_packed(*arrays)
    for actual, wanted in zip(arrays, before):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.parametrize("slot", range(5))
def test_packed_kcritical_factory_rejects_dtype_conversion(slot):
    from multipers import _slicer_nanobind as slicer_nb

    arrays = _packed_kcritical_factory_arrays()
    dtype = np.float32 if slot == 4 else np.float64
    arrays[slot] = arrays[slot].astype(dtype)
    with pytest.raises(TypeError):
        slicer_nb._from_packed(*arrays)


def test_packed_kcritical_factory_rejects_noncontiguous_grades():
    from multipers import _slicer_nanobind as slicer_nb

    arrays = _packed_kcritical_factory_arrays()
    arrays[4] = np.asfortranarray(arrays[4])
    with pytest.raises(TypeError):
        slicer_nb._from_packed(*arrays)


def test_packed_kcritical_factory_private_names():
    from multipers import _slicer_nanobind as slicer_nb

    assert mps._from_packed is slicer_nb._from_packed
    assert not hasattr(slicer_nb, "build_kcritical_contiguous_slicer_from_packed_f64")
    assert not hasattr(slicer_nb, "build_kcritical_contiguous_slicer_from_ptr")
