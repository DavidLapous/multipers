import numpy as np
import pytest

import multipers as mp


@pytest.mark.parametrize("dtype", [np.int32, np.float64])
@pytest.mark.parametrize("keep_inf", [False, True])
def test_squeezed_kcritical_lines_decode_nonidentity_grid(dtype, keep_inf):
    boundaries = [[], [], [0, 1]]
    dimensions = np.array([0, 0, 1], dtype=np.int32)
    grid = (np.array([10.0, 12.0, 16.0]), np.array([100.0, 104.0, 106.0]))
    physical = mp.Slicer(return_type_only=True, kcritical=True, dtype=np.float64)(
        boundaries,
        dimensions,
        [
            np.array([[10.0, 104.0], [np.inf, 100.0]]),
            [[12.0, 100.0]],
            [[16.0, 106.0]],
        ],
    )
    sentinel = np.iinfo(dtype).max if dtype is np.int32 else np.inf
    squeezed = mp.Slicer(return_type_only=True, kcritical=True, dtype=dtype)(
        boundaries,
        dimensions,
        [np.array([[0, 1], [sentinel, 0]], dtype=dtype), [[1, 0]], [[2, 2]]],
    )
    squeezed.filtration_grid = grid
    basepoints = np.array([[0.0, 0.0], [8.0, 98.0]])
    directions = np.array([[1.0, 10.0], [2.0, 2.0]])

    expected = physical.persistence_on_lines(basepoints, directions)
    for candidate in (squeezed, physical.grid_squeeze(grid)):
        with np.errstate(invalid="raise"):
            actual = candidate.persistence_on_lines(
                basepoints, directions, keep_inf=keep_inf
            )
            single = candidate.persistence_on_line(
                basepoints[0], directions[0], keep_inf=keep_inf
            )
        for barcode, wanted in zip(actual, expected, strict=True):
            wanted_h0 = wanted[0] if keep_inf else wanted[0][np.isfinite(wanted[0][:, 1])]
            np.testing.assert_array_equal(
                barcode[0][np.argsort(barcode[0][:, 1])],
                wanted_h0[np.argsort(wanted_h0[:, 1])],
            )
            assert len(barcode[0]) == 1 + keep_inf
        np.testing.assert_array_equal(single[0], actual[0][0])
