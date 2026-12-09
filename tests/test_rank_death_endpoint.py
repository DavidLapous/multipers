import numpy as np

from multipers.point_measure import estimate_rank_from_rank_sm


def test_rank_measure_rectangles_have_exclusive_death():
    measure = (np.array([[0, 0, 2, 3]]), np.array([1]))
    for end, rank in (([1, 1], 1), ([2, 1], 0), ([1, 3], 0), ([-1, 1], 0)):
        assert estimate_rank_from_rank_sm(measure, [0, 0], end) == rank
