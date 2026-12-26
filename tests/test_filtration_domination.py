"""Edge collapses of SimplexTreeMulti, against an oracle that visits every grade."""

import warnings
from itertools import combinations, product

import numpy as np
import pytest

import multipers as mp
import multipers.simplex_tree_multi as stm
from multipers.tests import assert_sm


def _tree(vertices, edges, num_parameters=2, dtype=np.int32, kcritical=False, ftype="Contiguous"):
    """Graph with the given vertices, alive from 0, and {(u, v): corners}."""
    st = mp.SimplexTreeMulti(
        num_parameters=num_parameters, dtype=dtype, kcritical=kcritical, ftype=ftype
    )
    if ftype == "Flat":
        start = [[0, degree] for degree in range(4)]
    else:
        start = [[0] * num_parameters]
    for v in vertices:
        st.insert([v], start if kcritical else start[0])
    for edge, corners in edges.items():
        st.insert(edge, corners if kcritical else corners[0])
    return st


def _simplices(st):
    """{sorted simplex: sorted corners}, with exact Python scalars."""
    return {
        tuple(sorted(simplex.tolist())): sorted(
            tuple(corner) for corner in np.atleast_2d(filtration).tolist()
        )
        for simplex, filtration in list(st.get_simplices())
    }


def _edges(st):
    return {s: f for s, f in _simplices(st).items() if len(s) == 2}


def _oracle(edges, num, strong, full):
    """Same reduction, one edge at a time, from the definition at each grade of the grid."""
    corners = [corner for grades in edges.values() for corner in grades]
    grid = list(product(*(sorted(set(axis)) for axis in zip(*corners))))
    alive = {
        frozenset(edge): {
            grade
            for grade in grid
            if any(all(c <= g for c, g in zip(corner, grade)) for corner in grades)
        }
        for edge, grades in edges.items()
    }
    order = sorted(edges, key=lambda e: ([x for c in sorted(edges[e]) for x in c], e), reverse=True)
    vertices = {v for edge in edges for v in edge}

    def apexes(edge, grade):
        def adjacent(u, v):
            return grade in alive.get(frozenset((u, v)), ())

        common = [v for v in vertices.difference(edge) if all(adjacent(v, u) for u in edge)]
        return {v for v in common if all(v == w or adjacent(v, w) for w in common)}

    for _ in range(100 if full else num):
        before = len(order)
        for edge in list(order):
            choices = [apexes(edge, grade) for grade in alive[frozenset(edge)]]
            if set.intersection(*choices) if strong else all(choices):
                order.remove(edge)
                del alive[frozenset(edge)]
        if len(order) == before:
            if not (strong and full):
                break
            strong = False
    return {edge: sorted(edges[edge]) for edge in order}


def _antichain(corners):
    def is_redundant(c):
        return any(d != c and all(x <= y for x, y in zip(d, c)) for d in corners)

    return [c for c in set(corners) if not is_redundant(c)]


@pytest.mark.parametrize(
    "schedule",
    [
        {"num": 1},
        {"num": 1, "strong": False},
        {"num": 2},
        {"num": -1},
        {"num": -2},
        {"full": True},
        {"num": -1, "strong": False},
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "num_parameters, levels, kcritical, dtype, ftype",
    [
        (1, 4, False, np.float64, "Contiguous"),
        (1, 4, True, np.int64, "Contiguous"),
        (2, 4, False, np.float64, "Contiguous"),
        (2, 4, True, np.int32, "Contiguous"),
        (2, 4, True, np.float64, "Flat"),
        (3, 4, False, np.int64, "Contiguous"),
        (3, 4, True, np.float32, "Contiguous"),
        (4, 3, False, np.float32, "Contiguous"),
        (4, 3, True, np.float64, "Contiguous"),
        (5, 2, False, np.int32, "Contiguous"),
        (5, 2, True, np.int64, "Contiguous"),
    ],
)
def test_matches_oracle(schedule, num_parameters, levels, kcritical, dtype, ftype):
    rng = np.random.default_rng(0)
    num = schedule.get("num", 1)
    strong = schedule.get("strong", True)
    full = schedule.get("full", False) or num == -2
    vertices = [11, 2, 30, 7, 19, 5, 101]
    isolated = 64
    removed = 0
    for _ in range(12):
        edges = {}
        for edge in combinations(sorted(vertices), 2):
            if rng.random() < 0.15:
                continue
            size = rng.integers(1, 4) if kcritical else 1
            corners = rng.integers(0, levels, size=(size, num_parameters)).tolist()
            edges[edge] = _antichain([tuple(c) for c in corners])
        st = _tree([*vertices, isolated], edges, num_parameters, dtype, kcritical, ftype)
        before = _simplices(st)
        if ftype == "Flat":  # The second coordinate of a corner is its position.
            edges = {edge: _antichain(before[edge]) for edge in edges}
        else:
            assert {e: before[e] for e in edges} == {e: sorted(c) for e, c in edges.items()}
        expected = _oracle(edges, 100 if num < 0 else num, strong, full)

        assert st.collapse_edges(**schedule) is st
        after = _simplices(st)
        assert set(after) == {(v,) for v in [*vertices, isolated]} | set(expected)
        assert all(after[simplex] == before[simplex] for simplex in after)
        assert st.num_parameters == num_parameters
        removed += len(edges) - len(expected)
    assert removed


def _stored(st):
    """{sorted simplex: corners as they are stored}"""
    return {
        tuple(sorted(simplex.tolist())): np.asarray(filtration).tolist()
        for simplex, filtration in list(st.get_simplices())
    }


@pytest.mark.parametrize("num", [1, -1, -2])
@pytest.mark.parametrize("num_parameters", [1, 2, 3, 4, 5])
def test_redundant_corners(num_parameters, num):
    # A coarse grid gives repeated, dominated and unsorted corners, which are stored as such.
    rng = np.random.default_rng(1)
    grid = [np.array([0.0, 4.0, 8.0])] * num_parameters
    redundant = unsorted = kept = removed = 0
    for _ in range(10):
        edges = {
            edge: _antichain(
                [tuple(c) for c in rng.integers(0, 11, size=(4, num_parameters)).tolist()]
            )
            for edge in combinations(range(6), 2)
            if rng.random() < 0.85
        }
        st = _tree(range(6), edges, num_parameters, np.float64, kcritical=True)
        st = st.grid_squeeze(grid)
        before = _stored(st)
        edges = {edge: _antichain([tuple(c) for c in before[edge]]) for edge in edges}
        expected = _oracle(edges, 100 if num < 0 else num, True, num == -2)
        after = _stored(st.collapse_edges(num, auto_clean=False))
        assert set(after) == {(v,) for v in range(6)} | set(expected)
        assert all(after[simplex] == before[simplex] for simplex in after)
        removed += len(edges) - len(expected)
        kept += len(expected)
        redundant += sum(len(before[edge]) > len(edges[edge]) for edge in expected)
        unsorted += sum(before[edge] != sorted(before[edge]) for edge in expected)
    assert removed and kept
    if num_parameters > 1:
        assert redundant and unsorted


def test_int64_grades_are_not_rounded():
    big = 2**53
    edges = {(0, 1): [(big, 1)], (0, 2): [(0, 0)], (1, 2): [(big + 1, 0)]}
    # As floats, (1, 2) is alive whenever (0, 1) is, and 2 dominates (0, 1).
    assert float(big) == float(big + 1)
    st = _tree(range(3), edges, dtype=np.int64).collapse_edges(-2)
    assert _edges(st) == edges


def test_edge_values_are_kept_exactly():
    values = [(0.1, 1 / 3), (np.nextafter(0.1, 1), 0.0)]
    st = _tree(range(3), {(0, 1): values[:1], (1, 2): values[1:]}, dtype=np.float64)
    assert _edges(st.collapse_edges(-2)) == {(0, 1): values[:1], (1, 2): values[1:]}


@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize("num_parameters", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_never_alive_edges_are_removed(dtype, num_parameters, kcritical):
    if np.issubdtype(dtype, np.integer):
        infinity, greatest = np.iinfo(dtype).max, np.iinfo(dtype).max - 1
    else:
        infinity, greatest = np.inf, np.finfo(dtype).max
    zeros = (0,) * (num_parameters - 1)
    never, late = (*zeros, infinity), (*zeros, greatest)
    edges = {(0, 1): [never], (1, 2): [late], (2, 3): [(*zeros, 1)]}
    if kcritical and num_parameters > 1:
        # The unreachable corner of a remaining edge is kept.
        edges[2, 3].append((infinity, *zeros))
    st = _tree(range(4), edges, num_parameters, dtype, kcritical)
    before = _stored(st)
    after = _stored(st.collapse_edges(1))
    assert set(after) == {(0,), (1,), (2,), (3,), (1, 2), (2, 3)}
    assert all(after[simplex] == before[simplex] for simplex in after)


@pytest.mark.parametrize("vertices", [(), (4, 9)])
def test_no_edge(vertices):
    st = _tree(vertices, {})
    before = _simplices(st)
    assert st.collapse_edges(-2) is st
    assert _simplices(st) == before


def test_no_pass():
    st = _tree(range(3), {e: [(0, 0)] for e in combinations(range(3), 2)})
    assert st.collapse_edges(0) is st
    assert len(_edges(st)) == 3


def _random_rips(num_points=25, dtype=np.float64):
    rng = np.random.default_rng(3)
    points = rng.uniform(size=(num_points, 2))
    codensity = rng.uniform(size=num_points)
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=dtype)
    for v in range(num_points):
        st.insert([v], [0, codensity[v]])
    for u, v in combinations(range(num_points), 2):
        distance = np.linalg.norm(points[u] - points[v])
        if distance < 0.6:
            st.insert([u, v], [distance, max(codensity[u], codensity[v])])
    return st


def _assert_same_persistence(*trees):
    for degree in (0, 1):
        assert_sm(
            *(
                mp.signed_measure(tree.copy().expansion(degree + 1), degree=degree)[0]
                for tree in trees
            )
        )


@pytest.mark.parametrize("num", [-1, -2])
def test_persistence_is_preserved(num):
    st = _random_rips()
    collapsed = st.copy().collapse_edges(num)
    assert len(_edges(collapsed)) < len(_edges(st))
    _assert_same_persistence(st, collapsed)


@pytest.mark.parametrize("max_dimension", [0, 1, 2, 3])
def test_flag_expansion(max_dimension):
    st = _random_rips(12)
    graph = st.copy().collapse_edges(1)
    st.expansion(2)
    with pytest.warns(UserWarning, match="dimension > 1"):
        st.copy().collapse_edges(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st.collapse_edges(1, max_dimension=max_dimension, ignore_warning=True)
    # The current dimension is the default.
    assert _simplices(st) == _simplices(graph.expansion(max_dimension or 2))


def test_squeezed_grid():
    st = _random_rips()
    expected = _simplices(st.copy().collapse_edges(-2))
    squeezed = st.grid_squeeze()
    sizes = [len(axis) for axis in squeezed.filtration_grid]

    kept = squeezed.copy()
    grid = kept.filtration_grid
    assert kept.collapse_edges(-2, auto_clean=False) is kept
    assert kept.filtration_grid is grid
    cleaned = squeezed.copy().collapse_edges(-2)
    assert len(cleaned.filtration_grid[0]) < sizes[0]

    for tree in (kept, cleaned):
        assert tree.is_squeezed
        axes = tree.filtration_grid
        decoded = {
            simplex: [tuple(float(axis[int(i)]) for axis, i in zip(axes, corner)) for corner in corners]
            for simplex, corners in _simplices(tree).items()
        }
        assert decoded == expected


@pytest.mark.parametrize("num", [-1, -2])
@pytest.mark.parametrize("auto_clean", [False, True])
@pytest.mark.parametrize("kcritical", [False, True])
@pytest.mark.parametrize(
    "last, value, index, decoded",
    [
        # +inf is the length of a finite axis, and so is a finite value after the end.
        (3, np.inf, 4, np.inf),
        (3, 9, 4, np.inf),
        # An infinite grid value has its own index, and finite values stay on the finite ones.
        (np.inf, np.inf, 4, np.inf),
        (np.inf, 9, 3, 3),
        (3, 3, 3, 3),
    ],
)
def test_last_squeezed_coordinates_are_ordinary(
    last, value, index, decoded, kcritical, auto_clean, num
):
    # (2, 3) closes a cycle, and (4, 5) is dominated by 0, both at the last coordinate.
    edges = {e: [(0, 0)] for e in [(0, 1), (0, 2), (1, 3), (0, 4), (0, 5)]}
    edges |= {(2, 3): [(1, value)], (4, 5): [(1, value)]}
    axis = np.array([0.0, 1.0, 2.0, 3.0] + [np.inf] * (last == np.inf))
    st = _tree(range(6), edges, dtype=np.float64, kcritical=kcritical).grid_squeeze([axis, axis])
    assert _edges(st)[2, 3] == [(1, index)]
    before = st.copy()
    st.collapse_edges(num, auto_clean=auto_clean)
    assert set(_edges(st)) == set(edges) - {(4, 5)}
    assert _edges(st.unsqueeze())[2, 3] == [(1, decoded)]
    if not auto_clean:
        assert _edges(st)[2, 3] == [(1, index)]
    _assert_same_persistence(before, st)


@pytest.mark.parametrize("num", [-1, -2])
@pytest.mark.parametrize("end", [[], [np.inf]], ids=["finite", "infinite"])
def test_persistence_on_a_coarse_grid_is_preserved(end, num):
    st = _random_rips()
    for edge in list(_edges(st))[::10]:
        st.assign_filtration(edge, [0.3, np.inf])
    grid = [np.array([*np.linspace(0, 0.4, 6), *end]), np.array([*np.linspace(0, 0.8, 5), *end])]
    st = st.grid_squeeze(grid)
    collapsed = st.copy().collapse_edges(num)
    assert len(_edges(collapsed)) < len(_edges(st))
    _assert_same_persistence(st, collapsed)


class _Bar:
    """Stands for tqdm, and stops the reduction at the given pass."""

    last = None

    def __init__(self, total, desc, disable, stop=None):
        self.total, self.disable, self.updates, self.stop = total, disable, 0, stop
        _Bar.last = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def update(self):
        self.updates += 1
        if self.updates == self.stop:
            raise KeyboardInterrupt


@pytest.mark.parametrize(
    "schedule, total, updates",
    [
        # One pass removes an edge of the triangle, and the next one removes nothing.
        ({"num": 1}, 1, 1),
        ({"num": 5}, 5, 1),
        ({"num": -1}, 100, 1),
        # The strong pass that removes nothing is followed by an ordinary one.
        ({"num": -2}, 100, 2),
        ({"num": 5, "full": True}, 100, 2),
        ({"num": -2, "strong": False}, 100, 1),
    ],
    ids=str,
)
def test_progress(monkeypatch, schedule, total, updates):
    monkeypatch.setattr(stm, "tqdm", _Bar)
    edges = {e: [(0, 0)] for e in combinations(range(3), 2)}
    silent, shown = _tree(range(3), edges), _tree(range(3), edges)
    silent.collapse_edges(**schedule)
    assert _Bar.last.disable and _Bar.last.updates == 0
    shown.collapse_edges(**schedule, progress=True)
    assert not _Bar.last.disable
    assert (_Bar.last.total, _Bar.last.updates) == (total, updates)
    assert _simplices(shown) == _simplices(silent)
    assert len(_edges(shown)) == 2


def test_interruption_keeps_the_tree(monkeypatch):
    monkeypatch.setattr(stm, "tqdm", lambda **kwargs: _Bar(**kwargs, stop=1))
    st = _tree(range(3), {e: [(0, 0)] for e in combinations(range(3), 2)})
    before = _simplices(st)
    with pytest.raises(KeyboardInterrupt):
        st.collapse_edges(-2, progress=True)
    assert _simplices(st) == before
