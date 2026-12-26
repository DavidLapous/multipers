import numpy as np
import pytest

import multipers as mp
from multipers.simplex_tree_multi import _euler_signed_measure

GRID = (np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0, 4.0]))


def _squeezed_vertex(codes, dtype):
    """One vertex on a (3, 4) grid, whose squeezed grade is then set to `codes`."""
    st = mp.SimplexTreeMulti(num_parameters=2, dtype=dtype)
    st.insert([0], np.array([20, 3], dtype=dtype))
    st = st.grid_squeeze(GRID)
    st.assign_filtration([0], np.array(codes, dtype=dtype))
    return st


# SimplexTreeMulti codes are physical: -2 is below the grid, not the indexed +inf sentinel of a Slicer.
@pytest.mark.parametrize(
    ("code", "dtype"),
    [
        (-1, np.int32),
        (-2, np.int32),
        (np.iinfo(np.int32).min, np.int32),
        (-1, np.float64),
        (-2, np.float64),
        (-np.inf, np.float64),
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_unpadded_euler_clamps_codes_below_the_grid(code, dtype, axis):
    codes = [1, 2]
    codes[axis] = code
    expected = [1, 2]
    expected[axis] = 0
    st = _squeezed_vertex(codes, dtype)

    points, weights = _euler_signed_measure(st)
    np.testing.assert_array_equal(points, [expected])
    np.testing.assert_array_equal(weights, [1])

    ((values, weights),) = mp.signed_measure(st, degree=None, mass_default=None)
    np.testing.assert_array_equal(values, [[g[i] for g, i in zip(GRID, expected)]])
    np.testing.assert_array_equal(weights, [1])


@pytest.mark.parametrize(
    ("code", "dtype"),
    [
        ("extent", np.int32),
        (np.iinfo(np.int32).max, np.int32),
        ("extent", np.float64),
        (np.inf, np.float64),
        (np.nan, np.float64),
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
def test_unpadded_euler_skips_codes_past_the_grid(code, dtype, axis):
    # The other axis is below the grid: clamping it must not bring the simplex back.
    codes = [-1, -1]
    codes[axis] = len(GRID[axis]) if code == "extent" else code
    points, weights = _euler_signed_measure(_squeezed_vertex(codes, dtype))
    assert points.shape == (0, 2)
    assert weights.shape == (0,)
