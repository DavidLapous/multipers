import numpy as np
import pytest

import multipers as mp
from multipers.filtrations import Cubical
from multipers.invariants import rank_invariant


def test_cubical_rectangular_image_betti():
    image = np.array([[1., 1., 0.], [0., 1., 1.]])
    grid = (np.array([0., 1.]),) * 2
    ((points, weights),) = mp.signed_measure(
        Cubical(np.stack((image, image), axis=-1)), degree=0, invariant="hilbert", grid=grid
    )
    assert weights[(points <= 0).all(axis=1)].sum() == 2


def test_cubical_rectangular_image_rank():
    image = np.array(
        [[(1., 1.), (0., 0.), (0., 1.), (1., 0.)], [(0., 1.), (1., 0.), (0., 0.), (0., 0.)]]
    )
    grid = (np.array([0., 1.]),) * 2
    assert rank_invariant(Cubical(image), degree=0, grid=grid, n_jobs=1)[0, 0, 0, 1] == 1


def test_cubical_indexed_rectangular_volume():
    torch = pytest.importorskip("torch")
    image = np.ones((2, 3, 4, 2))
    image[0, 0, 1:3] = 0
    slicer = Cubical(torch.tensor(image, requires_grad=True))
    (h0, *_) = slicer.unsqueeze().persistence_on_line([0., 0.], [1., 1.])
    assert np.count_nonzero((h0[:, 0] <= 0) & (h0[:, 1] > 0)) == 1
