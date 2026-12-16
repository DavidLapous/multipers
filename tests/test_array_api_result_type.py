"""Array API ``result_type`` on the dispatched NumPy, Torch and JAX namespaces."""

from types import SimpleNamespace

import numpy as np
import pytest

from multipers.array_api import api_from_tensor, api_from_tensors, inf_bounds
from multipers.grids import _astype_axis

_X64_ONLY = {"int64", "uint64", "float64", "complex128"}


def _backend(name):
    if name == "numpy":
        return SimpleNamespace(
            name=name,
            dtype=np.dtype,
            array=lambda dtype, shape=(3,): np.zeros(shape, dtype=dtype),
            x64=True,
        )
    if name == "torch":
        torch = pytest.importorskip("torch")
        return SimpleNamespace(
            name=name,
            dtype=lambda dtype: getattr(torch, dtype),
            array=lambda dtype, shape=(3,): torch.zeros(shape, dtype=dtype),
            x64=True,
        )
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    return SimpleNamespace(
        name=name,
        dtype=jnp.dtype,
        array=lambda dtype, shape=(3,): jnp.zeros(shape, dtype=dtype),
        x64=bool(jax.config.jax_enable_x64),
    )


@pytest.fixture(params=["numpy", "torch", "jax"])
def backend(request):
    return _backend(request.param)


def _require(backend, *names):
    if not backend.x64 and _X64_ONLY.intersection(names):
        pytest.skip("JAX x64 is disabled")


def test_dispatched_namespace_provides_result_type(backend):
    x = backend.array(backend.dtype("int8"))
    y = backend.array(backend.dtype("int16"), shape=())

    api = api_from_tensors(x, y)

    assert api is api_from_tensor(x)
    assert api.name == backend.name
    assert api.result_type(x) == backend.dtype("int8")
    assert api.result_type(backend.dtype("float32")) == backend.dtype("float32")
    assert api.result_type(x, y) == backend.dtype("int16")


def test_numpy_and_jax_alias_native_result_type():
    import multipers.array_api.numpy as numpy_api

    assert numpy_api.result_type is np.result_type

    pytest.importorskip("jax")
    import jax.numpy as jnp
    import multipers.array_api.jax as jax_api

    assert jax_api.result_type is jnp.result_type


SAME_KIND = [
    (("bool", "bool"), "bool"),
    (("int8", "int16"), "int16"),
    (("int16", "int32"), "int32"),
    (("int32", "int64"), "int64"),
    (("uint8", "uint8"), "uint8"),
    (("uint8", "int8"), "int16"),
    (("uint8", "int16"), "int16"),
    (("int8", "uint8", "int32"), "int32"),
    (("float16", "float32"), "float32"),
    (("float32", "float64"), "float64"),
    (("float16", "float32", "float64"), "float64"),
    (("complex64", "complex128"), "complex128"),
    (("float64", "complex64"), "complex128"),
]


@pytest.mark.parametrize(("names", "expected"), SAME_KIND)
def test_same_kind_promotion_mixes_arrays_and_dtypes(backend, names, expected):
    _require(backend, expected, *names)
    dtypes = [backend.dtype(name) for name in names]
    arrays = [backend.array(dtype) for dtype in dtypes]
    mixed = [
        backend.array(dtype, shape=()) if i % 2 else dtype
        for i, dtype in enumerate(dtypes)
    ]
    api = api_from_tensors(*arrays)
    expected = backend.dtype(expected)

    assert api.result_type(*arrays) == expected
    assert api.result_type(*dtypes) == expected
    assert api.result_type(*mixed) == expected
    assert api.result_type(*reversed(mixed)) == expected


@pytest.mark.parametrize(
    ("small", "large"), [("int8", "int32"), ("uint8", "int16"), ("float16", "float32")]
)
def test_zero_d_and_nd_arrays_are_peers(backend, small, large):
    nd = backend.array(backend.dtype(small), shape=(2, 3))
    scalar = backend.array(backend.dtype(large), shape=())
    api = api_from_tensors(nd, scalar)

    assert api.result_type(nd, scalar) == backend.dtype(large)
    assert api.result_type(scalar, nd) == backend.dtype(large)


def test_cross_kind_promotion_is_floating(backend):
    ints = backend.array(backend.dtype("int16"))
    floats = backend.array(backend.dtype("float32"), shape=())
    api = api_from_tensors(ints, floats)

    # Cross-kind widths are implementation-defined and differ across libraries.
    assert api.is_float(api.result_type(ints, floats))
    assert api.is_float(api.result_type(ints, backend.dtype("float16")))


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_torch_result_type_on_device(device):
    torch = pytest.importorskip("torch")
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if not available[device]:
        pytest.skip(f"torch {device} is unavailable")
    x = torch.ones(3, dtype=torch.float16, device=device)
    y = torch.ones((), dtype=torch.float32, device=device)
    api = api_from_tensor(x)

    dtype = api.result_type(x, torch.int8, y)
    out = api.astype(x, dtype) * y

    assert dtype == torch.float32
    assert x.device.type == y.device.type == device
    assert out.dtype == dtype
    assert out.device == x.device


def test_torch_result_type_keeps_autograd():
    torch = pytest.importorskip("torch")
    leaf = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    hidden = leaf * 3
    scale = torch.tensor(0.5, dtype=torch.float64)
    grad_fn = hidden.grad_fn
    api = api_from_tensors(hidden, scale)

    dtype = api.result_type(hidden, scale)

    assert dtype == torch.float64
    assert hidden.requires_grad
    assert hidden.grad_fn is grad_fn
    (api.astype(hidden, dtype) * scale).sum().backward()
    torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 1.5))


def test_jax_result_type_under_jit_and_grad():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    x = jnp.ones(3, dtype=jnp.float16)
    y = jnp.ones((), dtype=jnp.float32)
    api = api_from_tensors(x, y)

    @jax.jit
    def combine(x, y):
        dtype = api.result_type(x, jnp.int8, y)
        return api.astype(x, dtype) * y

    out = combine(x, y)
    grad = jax.grad(lambda x: combine(x, y).sum())(x)

    assert out.dtype == jnp.float32
    assert grad.dtype == jnp.float16
    np.testing.assert_allclose(np.asarray(grad), np.ones(3))


INF_BOUNDS = {
    "int32": (-(2**31), 2**31 - 1),
    "int64": (-(2**63), 2**63 - 1),
    "float32": (-np.inf, np.inf),
    "float64": (-np.inf, np.inf),
}


@pytest.mark.parametrize("name", list(INF_BOUNDS))
def test_inf_bounds_and_astype_axis_keep_signed_infinities(backend, name):
    """Integer extrema stand for -inf/+inf, as GUDHI's MF_T_m_inf/MF_T_inf; casts keep their signs."""
    _require(backend, name)
    dtype = backend.dtype(name)
    api = api_from_tensor(backend.array(dtype))
    lo, hi = INF_BOUNDS[name]

    assert tuple(inf_bounds(api, dtype)) == (lo, hi)

    other = "float32" if name.startswith("int") else "int32"
    out = _astype_axis(api, api.astensor([lo, 0, hi], dtype=dtype), backend.dtype(other))
    other_lo, other_hi = INF_BOUNDS[other]
    assert api.asnumpy(out).tolist() == [other_lo, 0, other_hi]
