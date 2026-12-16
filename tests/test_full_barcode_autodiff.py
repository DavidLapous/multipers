import numpy as np
import pytest

import multipers as mp


def _coded_vertex(kcritical):
    ctor = mp.Slicer(return_type_only=True, dtype=np.int32, kcritical=kcritical)
    grades = np.array([[1, 0]], dtype=np.int32)
    return ctor([[]], [0], grades[:, None, :] if kcritical else grades)


@pytest.mark.parametrize("kcritical", [False, True])
def test_full_torch_barcode_stays_differentiable(kcritical):
    torch = pytest.importorskip("torch")
    axis = torch.tensor([0.0, 2.0], dtype=torch.float64, requires_grad=True)
    slicer = _coded_vertex(kcritical)
    slicer.filtration_grid = (axis, torch.tensor([0.0], dtype=axis.dtype))
    basepoints = torch.tensor([[1.0, 3.0], [0.0, 4.0]], dtype=axis.dtype)
    direction = torch.tensor([1.0, 0.0], dtype=axis.dtype, requires_grad=True)
    barcodes = slicer.persistence_on_lines(basepoints, direction, full=True)
    for barcode, stationary in zip(barcodes, [3.0, 4.0], strict=True):
        assert isinstance(barcode[0], torch.Tensor)
        np.testing.assert_array_equal(
            barcode[0].detach(), [[[2.0, stationary], [np.inf, stationary]]]
        )
    gradients = torch.autograd.grad(barcodes[0][0][0, 0].sum(), (axis, direction))
    np.testing.assert_array_equal(gradients[0], [0.0, 1.0])
    # The finite birth is at time 1, so its second coordinate varies with direction[1].
    np.testing.assert_array_equal(gradients[1], [0.0, 1.0])


@pytest.mark.parametrize("kcritical", [False, True])
def test_full_jax_barcode_stays_differentiable(kcritical):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    def full(axis, direction):
        slicer = _coded_vertex(kcritical)
        slicer.filtration_grid = (axis, jnp.array([0.0]))
        return slicer.persistence_on_line(jnp.array([1.0, 3.0]), direction, full=True)[0]

    axis = jnp.array([0.0, 2.0])
    direction = jnp.array([1.0, 0.0])
    np.testing.assert_array_equal(full(axis, direction), [[[2.0, 3.0], [np.inf, 3.0]]])
    grads = jax.grad(lambda a, d: full(a, d)[0, 0].sum(), argnums=(0, 1))(axis, direction)
    np.testing.assert_array_equal(grads[0], [0.0, 1.0])
    np.testing.assert_array_equal(grads[1], [0.0, 1.0])


def test_full_numpy_barcode_preserves_both_infinity_signs():
    ctor = mp.Slicer(return_type_only=True)
    slicer = ctor([[]], [0], [[-np.inf, 0.0]])
    with np.errstate(invalid="raise"):
        np.testing.assert_array_equal(
            slicer.persistence_on_line([1.0, 3.0], [1.0, 0.0], full=True)[0],
            [[[-np.inf, 3.0], [np.inf, 3.0]]],
        )
