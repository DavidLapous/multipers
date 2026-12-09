import numpy as np
import pytest

import multipers as mp
from multipers.invariants import rank_invariant


@pytest.mark.parametrize("dtype,origin", [(np.int32, 0), (np.int64, 2**53), (np.float64, 0)])
def test_dense_rank_with_finite_and_essential_classes(dtype, origin):
    if dtype not in mp.slicer.available_dtype:
        pytest.skip(f"{dtype.__name__} Slicers unavailable")
    ctor = mp.Slicer(return_type_only=True, dtype=dtype)
    grades = np.array([[origin, origin], [origin, origin], [origin + 1, origin + 1]], dtype=dtype)
    slicer = ctor([[], [], [0, 1]], [0, 0, 1], grades)
    axis = np.array([origin, origin + 1, origin + 2], dtype=dtype)
    expected = np.zeros((3,) * 4, dtype=int)
    for a, b, c, d in np.ndindex(expected.shape):
        if a <= c and b <= d:
            expected[a, b, c, d] = 1 + (c < 1 or d < 1)
    np.testing.assert_array_equal(
        rank_invariant(slicer, degree=0, grid=(axis, axis), n_jobs=1), expected
    )
