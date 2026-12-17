import numpy as np
import pytest

import multipers as mp


@pytest.mark.parametrize("full", [False, True])
def test_module_barcodes_keep_zero_requested_lines(full):
    t = mp.SimplexTreeMulti(num_parameters=2)
    t.insert([0], [0., 1.])
    mod = mp.module_approximation(t, box=[[0, 0], [2, 2]])
    assert mod.barcodes2(basepoints=np.empty((0, 2)), keep_inf=False, full=full) == ((),)
