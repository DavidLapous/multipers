import numpy as np
import pytest

from multipers.filtrations import RipsCodensity
from multipers.filtrations.density import DTM
from multipers.filtrations.filtrations import _compute_codensity


_POINTS = np.array([[0.0], [2.0], [5.0]])
_GRADIENT = np.array([[0.0], [-1.0], [1.0]]) / np.sqrt(2)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_torch_dtm_codensity_keeps_values_and_gradients(dtype):
    torch = pytest.importorskip("torch")
    points = torch.tensor(_POINTS, dtype=getattr(torch, dtype), requires_grad=True)
    tree = RipsCodensity(points=points, dtm_mass=0.5, threshold_radius=6.0)
    axis = tree.filtration_grid[1]
    expected = DTM(masses=[0.5]).fit(_POINTS).score_samples(_POINTS)[0]
    np.testing.assert_allclose(axis.detach(), np.unique(expected), rtol=1e-6)
    gradient, = torch.autograd.grad(axis[-1], points)
    np.testing.assert_allclose(gradient, _GRADIENT, rtol=1e-6)
    zero_score = _compute_codensity(points, dtm_mass=0.1)
    zero_gradient, = torch.autograd.grad(zero_score.sum(), points)
    np.testing.assert_array_equal(zero_gradient, np.zeros_like(_POINTS))


def test_jax_dtm_codensity_routes_traced_values_to_the_same_scorer():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    points = jnp.asarray(_POINTS)
    values = _compute_codensity(points, dtm_mass=0.5)
    expected = DTM(masses=[0.5]).fit(_POINTS).score_samples(_POINTS)[0]
    np.testing.assert_allclose(values, expected, rtol=1e-6)
    gradient = jax.grad(lambda x: _compute_codensity(x, dtm_mass=0.5)[-1])(points)
    np.testing.assert_allclose(gradient, _GRADIENT, rtol=1e-6)
    zero_gradient = jax.grad(lambda x: _compute_codensity(x, dtm_mass=0.1).sum())(points)
    np.testing.assert_array_equal(zero_gradient, np.zeros_like(_POINTS))


def test_untracked_dtm_keeps_non_euclidean_metric():
    points = np.array([[0.0, 0.0], [1.0, 2.0]])
    dtm = DTM(masses=[0.5], metric="manhattan").fit(points)
    np.testing.assert_allclose(dtm.score_samples(points), [[3 / np.sqrt(2)] * 2])
