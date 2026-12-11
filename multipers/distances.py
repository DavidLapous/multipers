import importlib
import re

import numpy as np
from joblib import Parallel, delayed

import multipers as mp
import multipers.logs as _mp_logs
from multipers.array_api import api_from_tensor, api_from_tensors


def _iter_arrays(obj):
    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_arrays(item)
    elif hasattr(obj, "shape") or hasattr(obj, "dtype"):
        yield obj


def _infer_api(X, Y=None, api=None):
    if api is not None:
        return api
    for data in (X, [] if Y is None else Y):
        for entry in data:
            for arr in _iter_arrays(entry):
                return api_from_tensor(arr)
    return api_from_tensor(np.asarray(0.0))


def _extract_measure(entry, api):
    arrays = [api.astensor(arr) for arr in _iter_arrays(entry)]
    if len(arrays) == 2 and getattr(arrays[0], "ndim", 0) == 2:
        return arrays[0], arrays[1]
    for arr in arrays:
        if getattr(arr, "ndim", 0) == 2 and arr.shape[1] >= 2:
            return arr[:, :-1], arr[:, -1]
    raise TypeError(
        "Unsupported signed-measure shape passed to sliced-wasserstein projection."
    )


def _normalize_signed_measures(X, api=None):
    api = _infer_api(X, api=api)
    if len(X) == 0:
        return [], api, None, api.dtype_default(), None

    measures = []
    dimension = None
    coord_dtype = None
    device = None
    for entry in X:
        C, M = _extract_measure(entry, api)
        if device is None:
            device = api.device(C)
        C = api.to_device(api.astensor(C), device)
        M = api.to_device(api.astensor(M).reshape(-1), device)
        if C.ndim != 2:
            raise TypeError("Signed-measure coordinates must be 2D arrays.")
        if M.ndim != 1:
            raise TypeError("Signed-measure weights must be 1D arrays.")
        if C.shape[0] != M.shape[0]:
            raise ValueError(
                "Coordinate and weight arrays must have identical lengths."
            )
        if dimension is None:
            dimension = C.shape[1]
        elif C.shape[1] != dimension:
            raise ValueError(
                "All signed measures must share the same ambient dimension."
            )
        if coord_dtype is None:
            coord_dtype = (
                C.dtype if api.dtype_is_float(C.dtype) else api.dtype_default()
            )
        weight_dtype = M.dtype if api.dtype_is_float(M.dtype) else api.dtype_default()
        measures.append((api.astype(C, coord_dtype), api.astype(M, weight_dtype)))
    return measures, api, dimension, coord_dtype, device


def _repeat_signed_points(pts, weights, sign, api):
    idx = api.where(sign * weights > 0)[0]
    if api.size(idx) == 0:
        return pts[idx]
    repeats = api.astype(api.abs(weights[idx]).round(), api.int64)
    return api.repeat_interleave(pts[idx], repeats, 0)


def _compute_signed_measure_projections(
    X, num_directions, scales=None, api=None, seed: int = 42
):
    if len(X) == 0:
        return []

    measures, api, dimension, coord_dtype, device = _normalize_signed_measures(
        X, api=api
    )

    def _to_backend(value, dtype=None):
        tensor = api.astensor(value)
        if dtype is not None:
            tensor = api.astype(tensor, dtype)
        return api.to_device(tensor, device)

    import ot

    lines = ot.sliced.get_random_projections(
        dimension,
        num_directions,
        seed=seed,
        type_as=measures[0][0],
    )
    lines = _to_backend(lines, dtype=coord_dtype)

    if scales is not None:
        scales_tensor = _to_backend(scales, dtype=coord_dtype).reshape(-1)
        if scales_tensor.shape[0] != dimension:
            raise ValueError("Scales must match the ambient dimension.")
        weights = api.norm(scales_tensor[:, None] * lines, axis=0)
    else:
        weights = _to_backend(np.ones(num_directions), dtype=coord_dtype)

    projections = []
    for C, M in measures:
        pos_pts = _repeat_signed_points(C, M, 1, api)
        neg_pts = _repeat_signed_points(C, M, -1, api)
        projections.append(
            [api.matmul(pos_pts, lines), api.matmul(neg_pts, lines), weights]
        )
    return projections


def _require_balanced_effective_mass(left_size: int, right_size: int, *, metric: str):
    if left_size != right_size:
        raise ValueError(
            f"Signed-measure {metric} requires equal effective mass under the current repeated-point model. "
            f"Got transformed transport sizes {left_size} and {right_size}."
        )


def _sliced_wasserstein_distance_on_projections(meas1, meas2):
    api = api_from_tensor(meas1[0])
    weights = meas1[2]
    meas1_plus, meas1_minus = meas1[0], meas1[1]
    meas2_plus, meas2_minus = meas2[0], meas2[1]
    A = api.sort(api.cat([meas1_plus, meas2_minus], 0), axis=0)
    B = api.sort(api.cat([meas2_plus, meas1_minus], 0), axis=0)
    if A.shape[0] == 0 and B.shape[0] == 0:
        return api.to_device(api.zeros((), dtype=weights.dtype), api.device(weights))
    _require_balanced_effective_mass(
        int(A.shape[0]),
        int(B.shape[0]),
        metric="sliced Wasserstein distance",
    )
    L1 = api.sum(api.abs(A - B), axis=0)
    return api.mean(L1 * weights)


def pairwise_distances(items_X, items_Y=None, metric=None, n_jobs=None, api=None):
    if metric is None:
        raise ValueError("A metric callable is required.")
    if items_Y is not None:
        num_x = len(items_X)
        num_y = len(items_Y)
        if api is None:
            api = _infer_api(items_X, items_Y)
        if num_x == 0:
            return api.empty((0, num_y))
        if num_y == 0:
            return api.empty((num_x, 0))
        par = Parallel(n_jobs=n_jobs, prefer="threads")
        pairs = [(i, j) for i in range(num_x) for j in range(num_y)]
        dists = par(delayed(metric)(items_X[i], items_Y[j]) for i, j in pairs)
        if len(dists) == 0:
            return api.empty((num_x, num_y))
        return api.reshape(api.stack(dists), (num_x, num_y))

    num_items = len(items_X)
    if api is None:
        api = _infer_api(items_X)
    if num_items == 0:
        return api.empty((0, 0))
    if num_items == 1:
        zero = api.astensor(0.0, dtype=api.dtype_default())
        return api.reshape(api.stack([zero]), (1, 1))

    triu = np.triu_indices(num_items, k=1)
    par = Parallel(n_jobs=n_jobs, prefer="threads")
    dists = par(
        delayed(metric)(items_X[i], items_X[j]) for i, j in zip(triu[0], triu[1])
    )
    dists = api.stack(dists)
    matrix = api.zeros((num_items, num_items), dtype=dists.dtype)
    matrix = api.set_at(matrix, triu, dists)
    return api.set_at(matrix, (triu[1], triu[0]), dists)


def sm2diff(sm1, sm2, threshold=None, api=None, flatten_weights: bool = True):
    """Transform two discrete signed measures into a difference representation.

    Parameters
    ----------
    sm1, sm2 : tuple[array-like, array-like]
        Discrete signed measures encoded as `sm = (x, w)`, representing
        `mu = sum_i w_i delta_{x_i}`. `x` has shape `(num_points, dimension)`
        and stores Dirac locations; `w` has shape `(num_points,)` and stores
        signed weights.
    threshold : scalar or array-like, optional
        Coordinate-wise upper clipping value applied before constructing the
        output.
    api : multipers.array_api module, optional
        Array backend. If `None`, inferred from `sm1` points.
    flatten_weights : bool, default=True
        If `True`, return the repeated positive and negative point clouds used
        by Wasserstein code. If `False`, return concatenated points and signed
        weights without expanding weights into repeated points.

    Output
    ------
    tuple
        `(x, y)` repeated point clouds when `flatten_weights=True`; otherwise
        `(points, weights)` for the signed difference `sm1 - sm2`.
    """
    pts1, w1 = sm1
    pts2, w2 = sm2
    if api is None:
        api = api_from_tensor(pts1)
    pts1 = api.astensor(pts1)
    device = api.device(pts1)
    pts2 = api.to_device(api.astensor(pts2), device)
    w1 = api.to_device(api.astensor(w1).reshape(-1), device)
    w2 = api.to_device(api.astensor(w2).reshape(-1), device)

    if threshold is not None:
        threshold = api.to_device(api.astensor(threshold, dtype=pts1.dtype), device)
        pts1 = api.where(pts1 > threshold, threshold, pts1)
        pts2 = api.where(pts2 > threshold, threshold, pts2)

    if not flatten_weights:
        return api.cat([pts1, pts2], 0), api.cat([w1, -w2], 0)

    x = api.cat(
        [
            _repeat_signed_points(pts1, w1, 1, api),
            _repeat_signed_points(pts2, w2, -1, api),
        ],
        0,
    )
    y = api.cat(
        [
            _repeat_signed_points(pts1, w1, -1, api),
            _repeat_signed_points(pts2, w2, 1, api),
        ],
        0,
    )
    return x, y


def _half_plus_half_minus_orientation(dimension: int, invariant: str):
    half_dimension = dimension >> 1
    if (half_dimension << 1) != dimension:
        raise ValueError(
            f"{invariant!r} invariant orientation requires an even ambient dimension. "
            f"Got {dimension}."
        )
    return np.concatenate(
        [
            np.ones(half_dimension, dtype=np.float64),
            -np.ones(half_dimension, dtype=np.float64),
        ]
    )


def _validate_orientation(orientation, dimension: int):
    orientation = np.asarray(orientation, dtype=np.float64)
    if orientation.shape != (dimension,):
        raise ValueError(
            "orientation must contain one +/-1 entry per signed-measure coordinate. "
            f"Got shape {orientation.shape} for dimension {dimension}."
        )
    if not np.all(np.isin(orientation, (-1.0, 1.0))):
        raise ValueError("orientation entries must be +1 or -1.")
    return orientation


def _orientation_from_invariant(invariant, dimension: int):
    if invariant is None:
        return np.ones(dimension, dtype=np.float64)

    if not isinstance(invariant, str):
        raise TypeError(f"invariant must be None or a string. Got {type(invariant)!r}.")
    invariant = invariant.lower().replace("-", "_")
    if invariant in {"hilbert", "hilbert_function", "euler", "euler_characteristic"}:
        return np.ones(dimension, dtype=np.float64)
    if invariant in {"rank", "rank_invariant", "rectangle", "hook"}:
        return _half_plus_half_minus_orientation(dimension, invariant)
    raise ValueError(
        "Unknown invariant for integral distance. Expected None, 'hilbert', "
        "'euler', 'rank', 'rectangle', 'hook', or explicit orientation. "
        f"Got {invariant!r}."
    )


def _normalize_orientation(
    *, invariant, orientation, dimension: int, api, dtype, device
):
    if orientation is not None:
        if invariant is not None:
            raise ValueError("orientation and invariant are mutually exclusive.")
        orientation = _validate_orientation(orientation, dimension)
    else:
        orientation = _orientation_from_invariant(invariant, dimension)
    return api.astensor(orientation, dtype=dtype, device=device)


def _normalize_two_signed_measures(sm1, sm2, api=None):
    measures, api, dimension, _, _ = _normalize_signed_measures([sm1, sm2], api=api)
    left_pts, left_weights = measures[0]
    right_pts, right_weights = measures[1]
    return left_pts, left_weights, right_pts, right_weights, dimension, api


def _auto_oriented_top(point_sets, orientation):
    nonempty = [pts for pts in point_sets if pts.shape[0] > 0]
    if not nonempty:
        raise ValueError("top='auto' requires at least one signed-measure point.")
    api = api_from_tensor(nonempty[0])
    pts = api.cat(nonempty, 0)
    return api.maxvalues(pts * orientation, axis=0)


def _oriented_top(top, point_sets, orientation, dimension: int, api, dtype, device):
    if top is None:
        return _auto_oriented_top(point_sets, orientation)
    if isinstance(top, str):
        if top.lower().replace("-", "_") == "auto":
            return _auto_oriented_top(point_sets, orientation)
        raise ValueError(f"Unknown top value {top!r}. Expected 'auto' or an array.")

    top = api.astensor(top, dtype=dtype, device=device)
    if top.ndim == 0 and dimension == 1:
        top = api.reshape(top, (1,))
    if top.shape != (dimension,):
        raise ValueError(
            "top must contain one value per coordinate. "
            f"Got shape {top.shape} for dimension {dimension}."
        )
    return top * orientation


def _signed_integral(pts, weights, oriented_top, orientation, api):
    if pts.shape[0] == 0:
        return api.astensor(0.0, dtype=weights.dtype, device=api.device(weights))

    oriented_pts = pts * orientation
    deltas = oriented_top[None, :] - oriented_pts
    zeros = api.zeros(deltas.shape, dtype=deltas.dtype, device=api.device(deltas))
    deltas = api.where(oriented_pts == oriented_top[None, :], zeros, deltas)
    rectangle_edges = api.relu(deltas)
    if rectangle_edges.shape[1] == 0:
        rectangle_volumes = api.zeros(
            (rectangle_edges.shape[0],),
            dtype=rectangle_edges.dtype,
            device=api.device(rectangle_edges),
        )
    else:
        rectangle_volumes = rectangle_edges[:, 0]
        for axis in range(1, rectangle_edges.shape[1]):
            rectangle_volumes = rectangle_volumes * rectangle_edges[:, axis]
    return api.sum(rectangle_volumes * weights)


def signed_integral_distance(
    sm1: tuple,
    sm2: tuple,
    *,
    top="auto",
    invariant=None,
    orientation=None,
    absolute: bool = True,
    api=None,
):
    """Integrate the signed difference of two cumulative signed measures.

    The signed measures encode ``F(x) = sum_{z <= x} w_z`` in the product poset
    selected by ``invariant`` or explicit ``orientation``.  Use
    ``invariant='rectangle'`` or ``invariant='hook'`` for endpoint measures whose
    last half of coordinates have the opposite order.  ``top='auto'`` uses the
    least upper bound of all input points in that poset.

    Parameters
    ----------
    sm1, sm2 : tuple[array-like, array-like]
        Discrete signed measures encoded as `sm = (x, w)`, representing
        `mu = sum_i w_i delta_{x_i}`. `x` has shape `(num_points, dimension)`
        and stores Dirac locations; `w` has shape `(num_points,)` and stores
        signed weights.
    top : "auto" or array-like, default="auto"
        Integration upper corner in the oriented product order.
    invariant : {None, "hilbert", "euler", "rank", "rectangle", "hook"}, optional
        Named orientation convention.
    orientation : array-like, optional
        Explicit +/-1 orientation per coordinate. Mutually exclusive with
        `invariant`.
    absolute : bool, default=True
        If `True`, return the absolute value of the signed integral.
    api : multipers.array_api module, optional
        Array backend. If `None`, inferred from inputs.

    Output
    ------
    scalar
        Signed integral value, or its absolute value when `absolute=True`.
    """
    left_pts, left_weights, right_pts, right_weights, dimension, api = (
        _normalize_two_signed_measures(sm1, sm2, api=api)
    )
    device = api.device(left_pts)
    if left_pts.shape[0] == 0 and right_pts.shape[0] == 0:
        return api.astensor(0.0, dtype=left_weights.dtype, device=device)

    orientation = _normalize_orientation(
        invariant=invariant,
        orientation=orientation,
        dimension=dimension,
        api=api,
        dtype=left_pts.dtype,
        device=device,
    )
    oriented_top = _oriented_top(
        top,
        (left_pts, right_pts),
        orientation,
        dimension,
        api,
        left_pts.dtype,
        device,
    )
    pts, weights = sm2diff(
        (left_pts, left_weights),
        (right_pts, right_weights),
        api=api,
        flatten_weights=False,
    )
    value = _signed_integral(pts, weights, oriented_top, orientation, api)
    return api.abs(value) if absolute else value


def integral_distance(
    sm1: tuple,
    sm2: tuple,
    *,
    top="auto",
    invariant=None,
    orientation=None,
    api=None,
):
    """Exact L1 distance between cumulative functions of two signed measures.

    ``invariant='hilbert'`` uses usual coordinate order.  ``invariant='rectangle'``
    and ``invariant='hook'`` use usual order on lower endpoints and opposite
    order on upper endpoints.  ``orientation`` can be an explicit +/-1 array with
    one entry per coordinate, and is mutually exclusive with ``invariant``.
    ``top='auto'`` uses the least upper bound of all input points in this poset.

    Parameters
    ----------
    sm1, sm2 : tuple[array-like, array-like]
        Discrete signed measures encoded as `sm = (x, w)`, representing
        `mu = sum_i w_i delta_{x_i}`. `x` has shape `(num_points, dimension)`
        and stores Dirac locations; `w` has shape `(num_points,)` and stores
        signed weights.
    top : "auto" or array-like, default="auto"
        Integration upper corner in the oriented product order.
    invariant : {None, "hilbert", "euler", "rank", "rectangle", "hook"}, optional
        Named orientation convention.
    orientation : array-like, optional
        Explicit +/-1 orientation per coordinate. Mutually exclusive with
        `invariant`.
    api : multipers.array_api module, optional
        Array backend. If `None`, inferred from inputs.

    Output
    ------
    scalar
        Exact L1 distance between cumulative signed measures.
    """
    left_pts, left_weights, right_pts, right_weights, dimension, api = (
        _normalize_two_signed_measures(sm1, sm2, api=api)
    )
    device = api.device(left_pts)
    if left_pts.shape[0] == 0 and right_pts.shape[0] == 0:
        return api.astensor(0.0, dtype=left_weights.dtype, device=device)

    orientation = _normalize_orientation(
        invariant=invariant,
        orientation=orientation,
        dimension=dimension,
        api=api,
        dtype=left_pts.dtype,
        device=device,
    )
    oriented_top = _oriented_top(
        top,
        (left_pts, right_pts),
        orientation,
        dimension,
        api,
        left_pts.dtype,
        device,
    )
    pts, weights = sm2diff(
        (left_pts, left_weights),
        (right_pts, right_weights),
        api=api,
        flatten_weights=False,
    )
    if pts.shape[0] == 0:
        return api.astensor(0.0, dtype=weights.dtype, device=device)

    oriented_pts = pts * orientation
    active = ~api.any(oriented_pts > oriented_top[None, :], axis=1)
    oriented_pts = oriented_pts[active]
    weights = weights[active]
    if oriented_pts.shape[0] == 0:
        return api.astensor(0.0, dtype=weights.dtype, device=device)

    axes = [
        api.sort(
            api.cat([oriented_pts[:, dim], oriented_top[dim : dim + 1]], 0),
            axis=0,
        )
        for dim in range(dimension)
    ]
    cell_counts = tuple(axis.shape[0] - 1 for axis in axes)
    if any(count <= 0 for count in cell_counts):
        return api.astensor(0.0, dtype=weights.dtype, device=device)

    total_cells = 1
    for count in cell_counts:
        total_cells *= count

    strides = [1] * dimension
    for dim in range(dimension - 2, -1, -1):
        strides[dim] = strides[dim + 1] * cell_counts[dim + 1]

    flat_indices = api.zeros((oriented_pts.shape[0],), dtype=api.int64, device=device)
    active_cells = api.astensor(
        np.ones(oriented_pts.shape[0], dtype=bool), device=device
    )
    for dim, count in enumerate(cell_counts):
        indices = api.astype(
            api.searchsorted(axes[dim], oriented_pts[:, dim], side="left"),
            api.int64,
        )
        indices_active = indices < count
        active_cells = active_cells & indices_active
        indices = api.where(
            indices_active,
            indices,
            api.zeros(indices.shape, dtype=api.int64, device=device),
        )
        flat_indices = flat_indices + indices * strides[dim]

    weights = api.where(
        active_cells,
        weights,
        api.zeros(weights.shape, dtype=weights.dtype, device=device),
    )
    cumulative = api.reshape(
        api.add_at(
            api.zeros((total_cells,), dtype=weights.dtype, device=device),
            api.astype(flat_indices, api.int64),
            weights,
        ),
        cell_counts,
    )

    for axis in range(dimension):
        cumulative = api.cumsum(cumulative, axis=axis)

    cell_volumes = api.astensor(1.0, dtype=oriented_pts.dtype, device=device)
    for dim, grid_axis in enumerate(axes):
        widths = grid_axis[1:] - grid_axis[:-1]
        shape = [1] * dimension
        shape[dim] = widths.shape[0]
        cell_volumes = cell_volumes * api.reshape(widths, tuple(shape))

    return api.sum(api.abs(cumulative) * cell_volumes)


def sm_distance(
    sm1: tuple,
    sm2: tuple,
    sliced: bool = False,
    api=None,
    reg: float = 0,
    reg_m: float = 0,
    numItermax: int = 10000,
    p: float = 1,
    threshold=None,
    num_directions: int = 10,
    seed: int = 42,
):
    """Compute a transport distance between two signed measures.

    Regularisation:
      - sinkhorn if reg != 0
      - sinkhorn unbalanced if reg_m != 0

    Balanced sliced Wasserstein, exact EMD, and balanced Sinkhorn paths require
    equal effective mass under the current repeated-point model. Unequal masses
    are only supported by the unbalanced Sinkhorn path (`reg != 0` and
    `reg_m != 0`).

    Parameters
    ----------
    sm1, sm2 : tuple[array-like, array-like]
        Discrete signed measures encoded as `sm = (x, w)`, representing
        `mu = sum_i w_i delta_{x_i}`. `x` has shape `(num_points, dimension)`
        and stores Dirac locations; `w` has shape `(num_points,)` and stores
        signed weights.
    sliced : bool, default=False
        If `True`, compute balanced sliced Wasserstein distance on the expanded
        signed measures.
    api : multipers.array_api module, optional
        Array backend. If `None`, inferred from `sm1` points.
    reg : float, default=0
        Sinkhorn entropy regularization. `0` selects exact EMD unless `sliced`
        is enabled.
    reg_m : float, default=0
        Unbalanced Sinkhorn mass regularization. Only used when `reg != 0`.
    numItermax : int, default=10000
        Maximum Sinkhorn iterations.
    p : float, default=1
        Ground metric order for pairwise distances.
    threshold : scalar or array-like, optional
        Coordinate-wise upper clipping value applied before transport.
    num_directions : int, default=10
        Number of random projections for sliced Wasserstein mode.
    seed : int, default=42
        Random seed for sliced Wasserstein projections.

    Output
    ------
    scalar
        Transport distance between the signed measures.

    References
    ----------
    Loiseaux, Scoccola, Carrière, Botnan, and Oudot, "Stable Vectorization of
    Multiparameter Persistent Homology Using Signed Barcodes as Measures",
    Advances in Neural Information Processing Systems, 2023.
    """
    import ot

    if api is None:
        api = api_from_tensor(sm1[0])
    x, y = sm2diff(sm1, sm2, threshold=threshold, api=api)
    x_size = int(x.shape[0])
    y_size = int(y.shape[0])
    if sliced:
        _require_balanced_effective_mass(
            x_size,
            y_size,
            metric="sliced Wasserstein distance",
        )
        dist = ot.sliced.sliced_wasserstein_distance(
            x,
            y,
            n_projections=num_directions,
            p=1,
            seed=seed,
        )
        return dist * len(x)

    if p < 1:
        raise ValueError("Only lp metrics with p >= 1 are supported.")
    if reg == 0 or reg_m == 0:
        _require_balanced_effective_mass(
            x_size,
            y_size,
            metric="Wasserstein distance",
        )
    loss = api.cdist(x, y, p=p)
    empty_tensor = api.to_device(api.astensor([]), api.device(x))

    if reg == 0:
        return ot.lp.emd2(empty_tensor, empty_tensor, M=loss) * len(x)
    if reg_m == 0:
        return ot.sinkhorn2(
            a=empty_tensor, b=empty_tensor, M=loss, reg=reg, numItermax=numItermax
        )
    return ot.sinkhorn_unbalanced2(
        a=empty_tensor,
        b=empty_tensor,
        M=loss,
        reg=reg,
        reg_m=reg_m,
        numItermax=numItermax,
    )
    # return ot.sinkhorn2(a=onesx,b=onesy,M=loss,reg=reg, numItermax=numItermax)
    # return ot.bregman.empirical_sinkhorn2(x,y,reg=reg)


_MATCHING_DISTANCE_BOUND_STRATEGIES: dict[str, int] = {
    "bruteforce": 0,
    "local_dual_bound": 1,
    "local_dual_bound_refined": 2,
    "local_dual_bound_for_each_point": 3,
    "local_combined": 4,
}

_MATCHING_DISTANCE_TRAVERSE_STRATEGIES: dict[str, int] = {
    "depth_first": 0,
    "breadth_first": 1,
    "breadth_first_value": 2,
    "upper_bound": 3,
}


_MATCHING_DISTANCE_MONTE_CARLO_LP_REDUCTION = re.compile(r"l(\d+)")
_MATCHING_DISTANCE_MONTE_CARLO_SOFTMAX_REDUCTION = re.compile(r"softmax(\d+(?:\.\d+)?)")


def _normalize_hera_strategy(strategy, options, name: str) -> int:
    if isinstance(strategy, str):
        try:
            return options[strategy]
        except KeyError as exc:
            allowed = ", ".join(sorted(options))
            raise ValueError(
                f"Unknown {name} {strategy!r}. Expected one of: {allowed}."
            ) from exc

    if isinstance(strategy, (int, np.integer)):
        value = int(strategy)
        if value not in options.values():
            allowed = ", ".join(str(v) for v in sorted(set(options.values())))
            raise ValueError(
                f"Unknown {name} {strategy!r}. Expected one of: {allowed}."
            )
        return value

    raise TypeError(
        f"Invalid {name} type {type(strategy)!r}. Expected str or int-like value."
    )


def hera_bottleneck_distances(
    left_diagrams, right_diagrams, *, delta: float = 0.01, n_jobs: int = 0
):
    """
    Compute Hera bottleneck distances for aligned batches of persistence diagrams.

    The compiled Hera bridge drops diagonal points once, then evaluates the
    batch with a native TBB loop when available. `n_jobs <= 0` keeps backend
    default concurrency.

    Parameters
    ----------
    left_diagrams, right_diagrams : sequence[array-like]
        Aligned persistence diagram batches. Each diagram has shape `(n, 2)`.
    delta : float, default=0.01
        Hera relative approximation parameter. Use `0` for exact bottleneck.
    n_jobs : int, default=0
        Native worker count. `n_jobs <= 0` keeps backend default concurrency.

    Output
    ------
    numpy.ndarray
        One bottleneck distance per aligned diagram pair.

    References
    ----------
    Hera project: https://github.com/anigmetov/hera
    """
    from multipers import _hera_interface

    _hera_interface.require()
    return _hera_interface.bottleneck_distances(
        left_diagrams,
        right_diagrams,
        delta=delta,
        n_jobs=int(n_jobs),
    )


def hera_wasserstein_distances(
    left_diagrams,
    right_diagrams,
    *,
    order: float = 1.0,
    internal_p: float = np.inf,
    delta: float = 0.01,
    n_jobs: int = 0,
):
    """
    Compute Hera Wasserstein distances for aligned batches of persistence diagrams.

    The compiled Hera bridge drops diagonal points internally and evaluates the
    batch with a native TBB loop when available. `n_jobs <= 0` keeps backend
    default concurrency.

    Parameters
    ----------
    left_diagrams, right_diagrams : sequence[array-like]
        Aligned persistence diagram batches. Each diagram has shape `(n, 2)`.
    order : float, default=1.0
        Wasserstein order.
    internal_p : float, default=numpy.inf
        Ground metric order inside diagrams.
    delta : float, default=0.01
        Hera relative approximation parameter.
    n_jobs : int, default=0
        Native worker count. `n_jobs <= 0` keeps backend default concurrency.

    Output
    ------
    numpy.ndarray
        One Wasserstein distance per aligned diagram pair.

    References
    ----------
    Hera project: https://github.com/anigmetov/hera
    """
    from multipers import _hera_interface

    _hera_interface.require()
    return _hera_interface.wasserstein_distances(
        left_diagrams,
        right_diagrams,
        order=float(order),
        internal_p=float(internal_p),
        delta=delta,
        n_jobs=int(n_jobs),
    )


def _normalize_monte_carlo_wasserstein_order(order):
    if order is None:
        return None
    order = float(order)
    if np.isinf(order):
        return None
    if not np.isfinite(order) or order < 1.0:
        raise ValueError("`mc_wp` must be >= 1, `np.inf`, or `None`.")
    return order


def _parse_monte_carlo_line_reduction(line_reduction: str):
    if line_reduction in ("max", "linf"):
        return "max", None
    if line_reduction in ("l1", "mean"):
        return "mean", None
    if line_reduction == "softmax":
        return "softmax", 1.0

    match = _MATCHING_DISTANCE_MONTE_CARLO_SOFTMAX_REDUCTION.fullmatch(line_reduction)
    if match is not None:
        return "softmax", float(match.group(1))

    match = _MATCHING_DISTANCE_MONTE_CARLO_LP_REDUCTION.fullmatch(line_reduction)
    if match is not None:
        return "lp", int(match.group(1))

    raise ValueError(
        "Unknown Monte Carlo line reduction "
        f"{line_reduction!r}. Expected one of: max, mean, softmax, `l<p>` for an Lp mean, or `softmax<d>` for scaled softmax."
    )


def _reduce_monte_carlo_line_distances(weighted_distances, *, line_reduction: str, api):
    reduction_kind, reduction_parameter = _parse_monte_carlo_line_reduction(
        line_reduction
    )
    if reduction_kind == "max":
        return api.max(weighted_distances)
    if reduction_kind == "mean":
        return api.mean(weighted_distances)
    if reduction_kind == "softmax":
        shifted = reduction_parameter * (
            weighted_distances - api.max(weighted_distances)
        )
        softmax_weights = api.exp(shifted)
        softmax_weights = softmax_weights / api.sum(softmax_weights)
        return api.sum(softmax_weights * weighted_distances)
    p = reduction_parameter
    return api.mean(weighted_distances**p) ** (1 / p)


def _slicer_filtration_grid_has_grad(slicer) -> bool:
    if slicer.filtration_grid is None or len(slicer.filtration_grid) == 0:
        return False
    api = api_from_tensors(*slicer.filtration_grid)
    return any(api.has_grad(grid) for grid in slicer.filtration_grid)


def _prepare_native_monte_carlo_matching_distance_slicer(slicer):
    if slicer.is_squeezed:
        if _slicer_filtration_grid_has_grad(slicer):
            return None
        try:
            slicer = slicer.unsqueeze()
        except NotImplementedError:
            return None

    if not np.issubdtype(np.dtype(slicer.dtype), np.floating):
        return None
    return slicer


def _prepare_native_monte_carlo_matching_distance_pair(left, right):
    from multipers.slicer import is_slicer

    if not is_slicer(left) or not is_slicer(right):
        return None
    left = _prepare_native_monte_carlo_matching_distance_slicer(left)
    if left is None:
        return None
    right = _prepare_native_monte_carlo_matching_distance_slicer(right)
    if right is None:
        return None
    return left, right


def _prepare_native_monte_carlo_matching_distance_batch(lefts, rights):
    prepared_pairs = tuple(
        _prepare_native_monte_carlo_matching_distance_pair(left, right)
        for left, right in zip(lefts, rights)
    )
    if any(pair is None for pair in prepared_pairs):
        return None
    return tuple(pair[0] for pair in prepared_pairs), tuple(
        pair[1] for pair in prepared_pairs
    )


def _can_use_native_monte_carlo_matching_distance(left, right) -> bool:
    return _prepare_native_monte_carlo_matching_distance_pair(left, right) is not None


def _process_monte_carlo_raw_distances(
    raw_distances,
    *,
    api,
    directions,
    line_reduction: str,
    line_distance_kind: str,
    line_distance_order: float,
    return_stats: bool,
):
    raw_distances = api.to_device(
        api.astype(api.from_numpy(raw_distances), directions.dtype),
        api.device(directions),
    )
    if directions.ndim == 1:
        directions = api.reshape(directions, (1, directions.shape[0]))
    weights = api.astype(api.minvalues(directions, axis=1), raw_distances.dtype)
    weighted_distances = weights * raw_distances
    reduced_distance = _reduce_monte_carlo_line_distances(
        weighted_distances, line_reduction=line_reduction, api=api
    )
    distance = float(np.asarray(api.asnumpy(reduced_distance), dtype=np.float64))
    if not return_stats:
        return distance
    weighted_distances_np = np.asarray(
        api.asnumpy(weighted_distances), dtype=np.float64
    )
    raw_distances_np = np.asarray(api.asnumpy(raw_distances), dtype=np.float64)
    weights_np = np.asarray(api.asnumpy(weights), dtype=np.float64)
    num_lines = int(len(raw_distances_np))
    best_index = (
        int(np.argmax(weighted_distances_np)) if len(weighted_distances_np) else -1
    )
    return distance, {
        "num_lines": int(num_lines),
        "line_reduction": line_reduction,
        "line_distance_kind": line_distance_kind,
        "line_distance_order": float(line_distance_order),
        "best_line_index": int(best_index),
        "best_raw_line_distance": float(raw_distances_np[best_index])
        if best_index >= 0
        else 0.0,
        "best_weight": float(weights_np[best_index]) if best_index >= 0 else 0.0,
    }


def _validate_monte_carlo_lines(basepoints, directions, *, api=None):
    if api is None:
        api = _infer_api([basepoints, directions], api=api)

    basepoints = api.astensor(basepoints)
    directions = api.astensor(directions)
    if basepoints.ndim == 1:
        basepoints = api.reshape(basepoints, (1, basepoints.shape[0]))
    if directions.ndim == 1:
        directions = api.reshape(directions, (1, directions.shape[0]))
    if basepoints.ndim == 0 or basepoints.ndim > 2:
        raise ValueError(
            "Expected a basepoint shape of the form (num_parameters,). "
            f"Got {basepoints.shape=}"
        )
    if directions.ndim == 0 or directions.ndim > 2:
        raise ValueError(
            "Expected a direction shape of the form (num_parameters,). "
            f"Got {directions.shape=}"
        )
    if basepoints.shape != directions.shape:
        raise ValueError(
            "Monte Carlo matching distance expects basepoints and directions "
            f"with identical shapes. Got {basepoints.shape=} and {directions.shape=}."
        )

    directions_np = np.asarray(api.asnumpy(directions), dtype=np.float64)
    invalid_rows = np.any(directions_np <= 0.0, axis=1)
    if np.any(invalid_rows):
        invalid_direction = directions_np[invalid_rows][0]
        raise ValueError(
            "Monte Carlo matching distance expects strictly positive directions. "
            f"Got invalid direction {invalid_direction}."
        )

    return basepoints, directions


def _sample_monte_carlo_lines(
    left,
    right,
    *,
    nlines: int,
    seed: int,
    oversampling: int,
    fpsample_bucket_height: int,
):
    import multipers.grids as mpg

    if nlines <= 0:
        raise ValueError("nlines must be positive.")
    if oversampling <= 0:
        raise ValueError("oversampling must be positive.")

    rng = np.random.default_rng(seed)
    dimension = int(left.num_parameters)
    left_box = mpg.compute_bounding_box(left)
    right_box = mpg.compute_bounding_box(right)
    low = np.minimum(left_box[0], right_box[0])
    high = np.maximum(left_box[1], right_box[1])

    fpsample_spec = importlib.util.find_spec("fpsample")
    fpsample = (
        importlib.import_module("fpsample") if fpsample_spec is not None else None
    )
    sampler = None
    if fpsample is None:
        _mp_logs.warn_fallback(
            "`fpsample` is unavailable; Monte Carlo matching distance falls back to random direction sampling.",
            stacklevel=3,
        )
        oversampling = 1
    else:
        sampler = fpsample.bucket_fps_kdline_sampling

    num_candidates = max(nlines, int(oversampling) * nlines)
    basepoints = rng.uniform(low=low, high=high, size=(num_candidates, dimension))
    directions = np.abs(rng.standard_normal(size=(num_candidates, dimension)))
    directions /= np.max(directions, axis=1, keepdims=True)

    if num_candidates > nlines:
        if sampler is not None:
            # Keep FPS subsampling reproducible for a fixed Monte Carlo seed.
            fpsample_start_idx = int(rng.integers(0, num_candidates))
            indices = np.asarray(
                sampler(
                    directions,
                    nlines,
                    h=int(fpsample_bucket_height),
                    start_idx=fpsample_start_idx,
                ),
                dtype=np.int64,
            )
        else:
            indices = rng.choice(num_candidates, size=nlines, replace=False)
        directions = directions[indices]
        basepoints = basepoints[indices]

    directions = np.ascontiguousarray(directions, dtype=np.float64)
    return basepoints, directions


def _prepare_monte_carlo_lines(
    left,
    right,
    *,
    num_lines: int,
    seed: int,
    line_oversampling: int,
    fpsample_bucket_height: int,
    api,
    basepoints,
    directions,
):
    if basepoints is None or directions is None:
        basepoints, directions = _sample_monte_carlo_lines(
            left,
            right,
            nlines=num_lines,
            seed=seed,
            oversampling=line_oversampling,
            fpsample_bucket_height=fpsample_bucket_height,
        )
    return _validate_monte_carlo_lines(basepoints, directions, api=api)


def _python_monte_carlo_raw_distances(
    left,
    right,
    *,
    degree,
    line_distance_delta: float,
    n_jobs: int,
    wasserstein_order: float | None,
    basepoints,
    directions,
):
    # Python fallback slices lines directly on input slicers, so work on local
    # copies when callers reuse same slicer across threads.
    left = left.copy()
    right = right.copy()

    left_diagrams = tuple(
        barcodes[degree]
        for barcodes in left.persistence_on_lines(basepoints, directions)
    )
    right_diagrams = tuple(
        barcodes[degree]
        for barcodes in right.persistence_on_lines(basepoints, directions)
    )
    if wasserstein_order is None:
        return (
            hera_bottleneck_distances(
                left_diagrams,
                right_diagrams,
                delta=line_distance_delta,
                n_jobs=int(n_jobs),
            ),
            "bottleneck",
            np.inf,
        )
    return (
        hera_wasserstein_distances(
            left_diagrams,
            right_diagrams,
            order=wasserstein_order,
            internal_p=np.inf,
            delta=line_distance_delta,
            n_jobs=int(n_jobs),
        ),
        "wasserstein",
        wasserstein_order,
    )


def _broadcast_and_normalize_matching_distance_inputs(
    left, right, is_slicer, is_simplextree_multi
):
    left_is_batch = (
        isinstance(left, (list, tuple))
        and not is_slicer(left)
        and not is_simplextree_multi(left)
    )
    right_is_batch = (
        isinstance(right, (list, tuple))
        and not is_slicer(right)
        and not is_simplextree_multi(right)
    )
    scalar_input = not left_is_batch and not right_is_batch
    lefts = tuple(left) if left_is_batch else (left,)
    rights = tuple(right) if right_is_batch else (right,)
    if len(lefts) == 1 and len(rights) != 1:
        lefts = lefts * len(rights)
    elif len(rights) == 1 and len(lefts) != 1:
        rights = rights * len(lefts)
    elif len(lefts) != len(rights):
        raise ValueError(
            "Broadcasted matching-distance batches require equal lengths or one side of length 1. "
            f"Got {len(lefts)=} and {len(rights)=}."
        )

    def as_slicer(input_):
        if is_simplextree_multi(input_):
            input_ = mp.Slicer(input_)
        if not is_slicer(input_):
            raise ValueError(
                "Invalid input. Expected slicers or simplex trees. "
                f"Got {type(input_)=}."
            )
        return input_

    return (
        scalar_input,
        tuple(as_slicer(left) for left in lefts),
        tuple(as_slicer(right) for right in rights),
    )


def _native_matching_distance_degree(lefts, rights, degree):
    slicers = (*lefts, *rights)
    if not slicers:
        return None
    if degree is None:
        first_degree = slicers[0].minpres_degree
        if first_degree >= 0 and all(s.minpres_degree == first_degree for s in slicers):
            return first_degree
        return None
    if all(s.minpres_degree < 0 or s.minpres_degree == degree for s in slicers):
        return degree
    return None


def _prepare_matching_distance_pair(left, right, *, degree, api):
    if api is None:
        pair_api = (
            api_from_tensor(left.filtration_grid[0])
            if left.filtration_grid is not None
            else api_from_tensor([])
        )
    else:
        pair_api = api

    pair_degree = degree
    if pair_degree is None:
        pair_degree = left.minpres_degree
        if pair_degree < 0:
            raise ValueError("`degree` has to be provided, unless inputs are minpres.")
        if right.minpres_degree != pair_degree:
            raise ValueError(
                "Matching distance expects inputs to be in the same homological degree. "
                f"Got {left.minpres_degree=} and {right.minpres_degree=}."
            )
    else:
        if left.minpres_degree >= 0 and left.minpres_degree != pair_degree:
            raise ValueError(
                "Matching distance expects minpres inputs to match `degree`. "
                f"Got {degree=} and {left.minpres_degree=}."
            )
        if right.minpres_degree >= 0 and right.minpres_degree != pair_degree:
            raise ValueError(
                "Matching distance expects minpres inputs to match `degree`. "
                f"Got {degree=} and {right.minpres_degree=}."
            )

    if left.num_parameters != right.num_parameters:
        raise ValueError(
            "Matching distance expects slicers with the same number of parameters. "
            f"Got {left.num_parameters=} and {right.num_parameters=}."
        )
    return left, right, pair_degree, pair_api


def _matching_distance_scalar_prepared(
    left,
    right,
    *,
    api,
    degree,
    strategy: str,
    epsilon: float,
    delta: float,
    mc_nlines: int,
    mc_seed: int,
    mc_oversampling: int,
    mc_fpsample_bucket_height: int,
    mc_n_jobs: int,
    mc_wp: float | None,
    mc_line_reduction: str,
    hera_max_depth: int,
    hera_initialization_depth: int,
    hera_bound_strategy,
    hera_traverse_strategy,
    hera_n_jobs: int,
    hera_tolerate_max_iter_exceeded: bool,
    hera_stop_asap: bool,
    return_stats: bool,
    verbose: bool,
    mc_basepoints,
    mc_directions,
):
    with _mp_logs.timings(
        "matching_distance",
        enabled=verbose,
        details={"strategy": strategy, "degree": degree, "return_stats": return_stats},
    ) as timing:
        timing.substep("validated_inputs")

        if strategy == "monte_carlo":
            native_pair = _prepare_native_monte_carlo_matching_distance_pair(
                left, right
            )
            route = "native" if native_pair is not None else "python"
            with timing.step(
                "monte_carlo",
                details={"nlines": int(mc_nlines), "route": route},
            ) as step:
                _parse_monte_carlo_line_reduction(mc_line_reduction)
                if native_pair is not None:
                    native_left, native_right = native_pair
                    batch_out = _native_monte_carlo_matching_distance_batch(
                        (native_left,),
                        (native_right,),
                        api=api,
                        degree=degree,
                        delta=float(delta),
                        mc_nlines=int(mc_nlines),
                        mc_seed=int(mc_seed),
                        mc_oversampling=int(mc_oversampling),
                        mc_fpsample_bucket_height=int(mc_fpsample_bucket_height),
                        mc_n_jobs=int(mc_n_jobs),
                        mc_wp=mc_wp,
                        mc_line_reduction=mc_line_reduction,
                        mc_basepoints=mc_basepoints,
                        mc_directions=mc_directions,
                        return_stats=bool(return_stats),
                    )
                    if return_stats:
                        out = float(batch_out[0][0]), batch_out[1][0]
                    else:
                        out = float(batch_out[0])
                else:
                    basepoints, directions = _prepare_monte_carlo_lines(
                        left,
                        right,
                        num_lines=int(mc_nlines),
                        seed=int(mc_seed),
                        line_oversampling=int(mc_oversampling),
                        fpsample_bucket_height=int(mc_fpsample_bucket_height),
                        api=api,
                        basepoints=mc_basepoints,
                        directions=mc_directions,
                    )
                    raw_distances, line_distance_kind, line_distance_order = (
                        _python_monte_carlo_raw_distances(
                            left,
                            right,
                            degree=degree,
                            line_distance_delta=float(delta),
                            n_jobs=int(mc_n_jobs),
                            wasserstein_order=_normalize_monte_carlo_wasserstein_order(
                                mc_wp
                            ),
                            basepoints=basepoints,
                            directions=directions,
                        )
                    )
                    out = _process_monte_carlo_raw_distances(
                        raw_distances,
                        api=api,
                        directions=directions,
                        line_reduction=mc_line_reduction,
                        line_distance_kind=line_distance_kind,
                        line_distance_order=line_distance_order,
                        return_stats=bool(return_stats),
                    )
                if return_stats and isinstance(out, tuple):
                    step.add_stats(out[1])
                return out

        if strategy == "hera":
            if left.num_parameters != 2 or right.num_parameters != 2:
                raise ValueError(
                    "Hera matching distance only supports 2-parameter slicers."
                )
            with timing.step("hera", details={"route": "hera"}) as step:
                if not left.is_minpres or not right.is_minpres:
                    mp.logs.warn_superfluous_computation(
                        "Didn't get a presentation as an input (hera strategy), computing minimal presentations."
                    )
                    left = left.minpres(degree, full_resolution=False, force=False)
                    right = right.minpres(degree, full_resolution=False, force=False)
                    step.substep("computed_minpres")
                from multipers import _hera_interface

                _hera_interface.require()
                out = _hera_interface.matching_distance(
                    left,
                    right,
                    hera_epsilon=float(epsilon),
                    delta=float(delta),
                    max_depth=int(hera_max_depth),
                    initialization_depth=int(hera_initialization_depth),
                    bound_strategy=_normalize_hera_strategy(
                        hera_bound_strategy,
                        _MATCHING_DISTANCE_BOUND_STRATEGIES,
                        "Hera bound strategy",
                    ),
                    traverse_strategy=_normalize_hera_strategy(
                        hera_traverse_strategy,
                        _MATCHING_DISTANCE_TRAVERSE_STRATEGIES,
                        "Hera traverse strategy",
                    ),
                    n_jobs=int(hera_n_jobs),
                    tolerate_max_iter_exceeded=bool(hera_tolerate_max_iter_exceeded),
                    stop_asap=bool(hera_stop_asap),
                    return_stats=bool(return_stats),
                )
                if return_stats:
                    step.add_stats(out[1])
                return out

        raise ValueError(
            f"Unknown matching-distance strategy {strategy!r}. Expected 'monte_carlo' or 'hera'."
        )


def matching_distance(
    left,
    right,
    *,
    api=None,
    degree=None,
    strategy: str = "monte_carlo",
    epsilon: float = 1e-5,
    delta: float = 0.001,
    mc_nlines: int = 128,
    mc_seed: int = 42,
    mc_oversampling: int = 10,
    mc_fpsample_bucket_height: int = 2,
    mc_n_jobs: int = 0,
    mc_wp: float | None = None,
    mc_line_reduction: str = "max",
    hera_max_depth: int = 8,
    hera_initialization_depth: int = 2,
    hera_bound_strategy: str = "local_combined",
    hera_traverse_strategy: str = "breadth_first",
    hera_n_jobs: int = 0,
    hera_tolerate_max_iter_exceeded: bool = False,
    hera_stop_asap: bool = True,
    return_stats: bool = False,
    verbose: bool = False,
    mc_basepoints=None,
    mc_directions=None,
):
    """
    Compute 2-parameter matching-distance estimates between filtrations/presentations.

    The input should be a pair of simplextrees/slicers, or list/tuple batches
    of such inputs. Batched inputs are broadcast when one side has length 1.
    The Hera strategy requires presentations, is usually slower,
    but guarantees the output precision to the specified parameters.

    Parameters
    ----------
    left, right : multipers.Slicer, multipers.SimplexTreeMulti, or list/tuple
        Simplex trees are converted to slicers first. Both backends then require
        slicer inputs. The exact `"hera"` backend additionally requires
        2-parameter 1-critical slicers. List/tuple inputs compute a batch; if
        only one side is batched, or one batched side has length 1, that side is
        broadcast to the other length.
    api : multipers.array_api.available_interfaces, optional
        WIP for autodiff.
    strategy : {"monte_carlo", "hera"}, default="monte_carlo"
        Backend used to estimate the matching distance. `"monte_carlo"` samples
        lines, computes per-line bottleneck or Wasserstein distances according
        to `mc_wp`, and aggregates according to `mc_line_reduction` across
        sampled lines. When both inputs are native unsqueezed floating slicers,
        this path uses a fused compiled fast path; otherwise it falls back to
        the Python batch implementation.
        `"hera"` runs Hera's 2-parameter matching-distance algorithm
        on the presentations.
    epsilon : float, default=1e-5
        Hera slice-bottleneck approximation tolerance used by the exact
        `"hera"` backend.
    delta : float, default=0.001
        Relative tolerance used by Hera-backed approximations. The exact
        `"hera"` backend uses it for adaptive search over line directions. The
        Monte Carlo backend uses it for per-line bottleneck or Wasserstein
        computations.
    mc_nlines : int, default=128
        Number of sampled lines for the Monte Carlo backend.
    mc_seed : int, default=42
        Random seed used to sample Monte Carlo basepoints and directions.
    mc_oversampling : int, default=10
        Monte Carlo direction oversampling factor before optional farthest-point
        subsampling with `fpsample`.
    mc_fpsample_bucket_height : int, default=2
        Bucket height passed to `fpsample` when direction resampling is enabled.
    mc_n_jobs : int, default=0
        Worker count used by the Monte Carlo backend for per-line bottleneck or
        Wasserstein computations. `mc_n_jobs <= 0` keeps backend default
        concurrency.
    mc_wp : float, optional
        Per-line Wasserstein order used by the Monte Carlo backend. If `None`
        or `np.inf`, use bottleneck distance on sampled lines. If finite,
        compute Hera's `W_p` on sampled line diagrams with `internal_p=np.inf`.
    mc_line_reduction : {"max", "mean", "softmax", "softmax<d>", "l<p>"}, default="max"
        Reduction applied to the sampled Monte Carlo line scores
        `line_distance`. `"max"` is the `Linf` reduction, `"mean"`
        is the `L1` mean across sampled line scores, `"l<p>"` applies the
        corresponding `Lp` mean (for example, `"l3"`), `"softmax"` uses
        unscaled softmax weights, and `"softmax<d>"` rescales sampled line
        scores by `d` before applying softmax weights.
        Ignored by the exact `"hera"` backend.
    hera_max_depth : int, default=8
        Maximum quadtree refinement depth used by the exact `"hera"` backend.
        Larger values allow more refinement but increase runtime.
    hera_initialization_depth : int, default=2
        Initial uniform refinement depth before the exact `"hera"` backend
        switches to adaptive subdivision.
    hera_bound_strategy : {"bruteforce", "local_dual_bound", "local_dual_bound_refined", "local_dual_bound_for_each_point", "local_combined"} or int, default="local_combined"
        Strategy used by the exact `"hera"` backend to estimate upper and lower
        bounds on each dual cell. String values are mapped to Hera's
        `BoundStrategy` enum; integer enum values are also accepted.
    hera_traverse_strategy : {"depth_first", "breadth_first", "breadth_first_value", "upper_bound"} or int, default="breadth_first"
        Order in which the exact `"hera"` backend explores candidate dual cells
        during refinement. String values are mapped to Hera's
        `TraverseStrategy` enum; integer enum values are also accepted.
    hera_n_jobs : int, default=0
        Native worker count for Hera adaptive matching distance. `hera_n_jobs <= 0`
        uses backend default concurrency. Currently only breadth-first adaptive
        line evaluations are parallelized; other traversals remain serial.
    hera_tolerate_max_iter_exceeded : bool, default=False
        Forwarded to Hera's internal bottleneck computations in the exact
        `"hera"` backend. If `True`, the current estimate is accepted when
        Hera's bottleneck solver hits its iteration limit instead of raising an
        error.
    hera_stop_asap : bool, default=True
        If `True`, the exact `"hera"` backend stops evaluating a slice as soon
        as the current point is already too far to improve the active bound.
        This is usually faster, at the cost of less informative intermediate
        bounds.
    return_stats : bool, default=False
        If `False`, return only the matching distance. If `True`, also return a
        backend-specific diagnostics. The exact `"hera"` backend returns
        `actual_error`, `actual_max_depth`, and `n_hera_calls`. The Monte Carlo
        backend returns the number of sampled lines, the reduction, the line
        metric, the best sampled line, and its raw line distance.
    verbose : bool, default=False
        If `True`, print timing scopes for validation and backend work.
    mc_basepoints, mc_directions : array-like, optional
        Optional pre-sampled Monte Carlo lines. When provided, both must share
        the same shape `(nlines, num_parameters)` or `(num_parameters,)`, and
        every direction coordinate must be strictly positive.

    Output
    ------
    float, numpy.ndarray, or tuple[float | numpy.ndarray, dict | list[dict]]
        Scalar inputs return one matching distance, optionally paired with Hera
        diagnostics when `return_stats=True`. Batched inputs return a 1D NumPy
        array, or `(distances, stats_list)` when `return_stats=True`.

    References
    ----------
    Hera project: https://github.com/anigmetov/hera

    Kerber, Nigmetov, Cabello, and Chen, "Efficient Approximation of the
    Matching Distance for 2-Parameter Persistence", 36th International
    Symposium on Computational Geometry (SoCG), 2020. DOI:
    10.4230/LIPIcs.SoCG.2020.53.
    """
    from multipers.simplex_tree_multi import is_simplextree_multi
    from multipers.slicer import is_slicer

    scalar_input, lefts, rights = _broadcast_and_normalize_matching_distance_inputs(
        left, right, is_slicer, is_simplextree_multi
    )

    native_degree = _native_matching_distance_degree(lefts, rights, degree)
    if native_degree is None:
        if degree is None:
            raise ValueError(
                "`degree` has to be provided unless all minpres inputs share the same minpres_degree."
            )
        raise ValueError("Matching distance expects minpres inputs to match `degree`.")

    native_batch = None
    if (
        not scalar_input
        and lefts
        and strategy == "monte_carlo"
        and mc_basepoints is not None
        and mc_directions is not None
    ):
        native_batch = _prepare_native_monte_carlo_matching_distance_batch(
            lefts, rights
        )
    if native_batch is not None:
        native_lefts, native_rights = native_batch
        with _mp_logs.timings(
            "matching_distance",
            enabled=verbose,
            details={
                "strategy": strategy,
                "degree": native_degree,
                "return_stats": return_stats,
                "route": "native_batch",
                "batch_size": len(native_lefts),
            },
        ) as timing:
            timing.substep("validated_inputs")
            with timing.step(
                "monte_carlo",
                details={"nlines": int(mc_nlines), "route": "native_batch"},
            ):
                return _native_monte_carlo_matching_distance_batch(
                    native_lefts,
                    native_rights,
                    api=api,
                    degree=native_degree,
                    delta=delta,
                    mc_nlines=mc_nlines,
                    mc_seed=mc_seed,
                    mc_oversampling=mc_oversampling,
                    mc_fpsample_bucket_height=mc_fpsample_bucket_height,
                    mc_n_jobs=mc_n_jobs,
                    mc_wp=mc_wp,
                    mc_line_reduction=mc_line_reduction,
                    mc_basepoints=mc_basepoints,
                    mc_directions=mc_directions,
                    return_stats=return_stats,
                )

    rows = []
    for pair_left, pair_right in zip(lefts, rights):
        pair_left, pair_right, pair_degree, pair_api = _prepare_matching_distance_pair(
            pair_left,
            pair_right,
            degree=degree,
            api=api,
        )
        rows.append(
            _matching_distance_scalar_prepared(
                pair_left,
                pair_right,
                api=pair_api,
                degree=pair_degree,
                strategy=strategy,
                epsilon=epsilon,
                delta=delta,
                mc_nlines=mc_nlines,
                mc_seed=mc_seed,
                mc_oversampling=mc_oversampling,
                mc_fpsample_bucket_height=mc_fpsample_bucket_height,
                mc_n_jobs=mc_n_jobs,
                mc_wp=mc_wp,
                mc_line_reduction=mc_line_reduction,
                hera_max_depth=hera_max_depth,
                hera_initialization_depth=hera_initialization_depth,
                hera_bound_strategy=hera_bound_strategy,
                hera_traverse_strategy=hera_traverse_strategy,
                hera_n_jobs=hera_n_jobs,
                hera_tolerate_max_iter_exceeded=hera_tolerate_max_iter_exceeded,
                hera_stop_asap=hera_stop_asap,
                return_stats=return_stats,
                verbose=verbose,
                mc_basepoints=mc_basepoints,
                mc_directions=mc_directions,
            )
        )

    if scalar_input:
        return rows[0]
    if return_stats:
        distances, stats = zip(*rows) if rows else ((), ())
        return np.asarray(distances, dtype=np.float64), list(stats)
    return np.asarray(rows, dtype=np.float64)


def _native_monte_carlo_matching_distance_batch(
    lefts,
    rights,
    *,
    api,
    degree,
    delta,
    mc_nlines,
    mc_seed,
    mc_oversampling,
    mc_fpsample_bucket_height,
    mc_n_jobs,
    mc_wp,
    mc_line_reduction,
    mc_basepoints,
    mc_directions,
    return_stats=False,
):
    from multipers import _hera_interface

    _hera_interface.require()
    if api is None:
        api = api_from_tensor([])
    _parse_monte_carlo_line_reduction(mc_line_reduction)
    degree = int(degree)
    basepoints, directions = _prepare_monte_carlo_lines(
        lefts[0],
        rights[0],
        num_lines=int(mc_nlines),
        seed=int(mc_seed),
        line_oversampling=int(mc_oversampling),
        fpsample_bucket_height=int(mc_fpsample_bucket_height),
        api=api,
        basepoints=mc_basepoints,
        directions=mc_directions,
    )
    basepoints_np = api.asnumpy(basepoints, dtype=np.float64, contiguous=True)
    directions_np = api.asnumpy(directions, dtype=np.float64, contiguous=True)

    wasserstein_order = _normalize_monte_carlo_wasserstein_order(mc_wp)
    if wasserstein_order is None:
        raw_distances = _hera_interface.monte_carlo_bottleneck_distances(
            lefts,
            rights,
            basepoints_np,
            directions_np,
            degree=degree,
            delta=float(delta),
            n_jobs=int(mc_n_jobs),
        )
        line_distance_kind = "bottleneck"
        line_distance_order = np.inf
    else:
        raw_distances = _hera_interface.monte_carlo_wasserstein_distances(
            lefts,
            rights,
            basepoints_np,
            directions_np,
            degree=degree,
            order=wasserstein_order,
            internal_p=np.inf,
            delta=float(delta),
            n_jobs=int(mc_n_jobs),
        )
        line_distance_kind = "wasserstein"
        line_distance_order = wasserstein_order

    rows = [
        _process_monte_carlo_raw_distances(
            row,
            api=api,
            directions=directions,
            line_reduction=mc_line_reduction,
            line_distance_kind=line_distance_kind,
            line_distance_order=line_distance_order,
            return_stats=return_stats,
        )
        for row in raw_distances
    ]
    if return_stats:
        distances, stats = zip(*rows) if rows else ((), ())
        return np.asarray(distances, dtype=np.float64), list(stats)
    return np.asarray(rows, dtype=np.float64)
