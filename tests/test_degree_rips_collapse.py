import numpy as np
import pytest

import multipers as mp
from multipers import _deg_rips_interface


@pytest.mark.skipif(
    not _deg_rips_interface.available(), reason="Degree Rips backend unavailable"
)
def test_degree_rips_collapse_preserves_beta_zero():
    points = np.array([[7, 1], [10, 4], [2, 1], [3, 10], [8, 2]])
    for collapse in (None, 5):
        tree = mp.filtrations.DegreeRips(
            points=points,
            ks=range(5),
            threshold_radius=15,
            backend="deg_rips",
            collapse=collapse,
            squeeze=False,
        )
        h0 = mp.Slicer(tree).persistence_on_line([8.7, -3], [1.0, 1.0])[0]
        assert np.count_nonzero((h0[:, 0] <= 0) & (h0[:, 1] > 0)) == 1, collapse
