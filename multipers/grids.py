from typing import Iterable, Literal, Optional

import numpy as np

import multipers.logs as _mp_logs
from multipers.array_api import api_from_tensor, api_from_tensors
from multipers.array_api import numpy as npapi

from . import _grid_helper_nanobind as _mg_nb

available_strategies = [
    "exact",
    "regular",
    "regular_closest",
    "regular_left",
    "partition",
    "quantile",
    "precomputed",
]
Lstrategies = Literal[
    "exact",
    "regular",
    "regular_closest",
    "regular_left",
    "partition",
    "quantile",
    "precomputed",
]


def sanitize_grid(grid, numpyfy=False, add_inf=False, api=None):
    num_parameters = len(grid)
    if num_parameters == 0:
        raise ValueError("empty filtration grid")
    api = api_from_tensors(*grid) if api is None else api
    if numpyfy:
        grid = tuple(api.asnumpy(grid[i]) for i in range(num_parameters))
    else:
        # copy here may not be necessary, but cheap
        grid = [api.astensor(grid[i], contiguous=True) for i in range(num_parameters)]
    if add_inf:
        api = api_from_tensors(grid[0])
        inf = api.astensor(_inf_value(grid[0]))
        grid = tuple(
            grid[i] if grid[i][-1] == inf else api.cat([grid[i], inf[None]])
            for i in range(num_parameters)
        )
    assert np.all([g.ndim == 1 for g in grid])
    return grid


def threshold_slice(a, m, M):
    if m is not None:
        a = a[a >= m]
    if M is not None:
        a = a[a <= M]
    return a


def _exact_grid(x, api, _mean):
    return [api.unique(api.astensor(f), _mean=_mean) for f in x]


def get_exact_grid(
    x,
    threshold_min=None,
    threshold_max=None,
    return_api=False,
    _mean=False,
    api=None,
):
    """
    Computes an initial exact grid
    """
    from multipers.mma_structures import is_mma
    from multipers.simplex_tree_multi import is_simplextree_multi
    from multipers.slicer import is_slicer

    if (is_slicer(x) or is_simplextree_multi(x)) and x.is_squeezed:
        initial_grid = x.filtration_grid
        api = api_from_tensors(*initial_grid) if api is None else api
        initial_grid = _exact_grid(initial_grid, api, _mean)
    elif is_slicer(x):
        initial_grid = x.get_filtrations_values().T
        api = npapi if api is None else api
        initial_grid = _exact_grid(initial_grid, api, _mean)
    elif is_simplextree_multi(x):
        initial_grid = x._get_filtration_values()[0]
        api = npapi if api is None else api
        initial_grid = _exact_grid(initial_grid, api, _mean)
    elif is_mma(x):
        initial_grid = x.get_filtration_values()
        api = npapi if api is None else api
        initial_grid = _exact_grid(initial_grid, api, _mean)
    elif isinstance(x, np.ndarray):
        api = npapi if api is None else api
        initial_grid = _exact_grid(x, api, _mean)
    else:
        if len(x) == 0:
            return [], npapi
        api = api_from_tensors(*x) if api is None else api
        initial_grid = _exact_grid(x, api, _mean)

    num_parameters = len(initial_grid)

    if threshold_min is not None or threshold_max is not None:
        if threshold_min is None:
            threshold_min = [None] * num_parameters
        if threshold_max is None:
            threshold_max = [None] * num_parameters

        initial_grid = [
            threshold_slice(xx, a, b)
            for xx, a, b in zip(initial_grid, threshold_min, threshold_max)
        ]
    for i in range(num_parameters):
        initial_grid[i] = api.ascontiguous(initial_grid[i])
    if return_api:
        return initial_grid, api
    return initial_grid


def compute_grid(
    x,
    resolution: Optional[int | Iterable[int]] = None,
    strategy: Lstrategies = "exact",
    unique=True,
    _q_factor=1.0,
    drop_quantiles=[0, 0],
    dense=False,
    threshold_min=None,
    threshold_max=None,
    _mean=False,
    force_contiguous=True,
    api=None,
):
    """
    Compute one sorted grid axis per parameter from filtration values, using some strategy.

    Parameters
    ----------
    x
        Filtration values to grid, one of:

        - a Slicer, ``SimplexTreeMulti`` or MMA module, whose filtration values
          are used; a squeezed Slicer or ``SimplexTreeMulti`` uses its stored
          ``filtration_grid`` axes instead;
        - a NumPy array of shape ``(num_parameters, num_values)``, one row per
          parameter;
        - a sequence with one 1D array or array-API tensor per parameter.
    resolution
        Number of values per axis, as one int or one int per parameter.
        Required by every strategy except ``"exact"``, which rejects it.
    strategy
        One of

        - ``"exact"``: every distinct value, sorted;
        - ``"regular"``: ``resolution`` evenly spaced values from the minimum to
          the maximum (not differentiable);
        - ``"regular_closest"``: the values closest to an evenly spaced
          subdivision;
        - ``"regular_left"``: for each point of an evenly spaced subdivision,
          the smallest value at or above it;
        - ``"partition"``: values selected with ``numpy.partition`` (not
          differentiable);
        - ``"quantile"``: ``resolution`` quantiles of the values;
        - ``"precomputed"``: the exact axes, as for ``"exact"``.
    unique
        If true, doesn't repeat values in the output grid.
    drop_quantiles
        ``(lower, upper)`` quantiles of the values dropped before the
        ``"quantile"`` strategy; other strategies ignore it.
    dense
        If true, return the Cartesian product of the axes instead of the axes.
    threshold_min, threshold_max
        One lower or upper bound per parameter (``None`` entries allowed).
        Values outside the bounds are dropped before the strategy applies.
    force_contiguous
        If true (the default), return a tuple of contiguous axes.
    api
        Array-API namespace override; inferred from ``x`` by default.

    Returns
    -------
    tuple of 1D arrays
        One sorted axis per parameter, or their Cartesian product when
        ``dense=True``. An input without parameters gives an empty list.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from multipers.grids import compute_grid

        grid = compute_grid(np.array([[2, 0, 2], [4, 1, 4]]))  # one row per parameter
        assert [axis.tolist() for axis in grid] == [[0, 2], [1, 4]]
    """

    # Extract initial_grid and api using the helper function
    initial_grid, api = get_exact_grid(
        x,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        return_api=True,
        api=api,
    )
    if len(initial_grid) == 0:
        return initial_grid
    num_parameters = len(initial_grid)
    try:
        int(resolution)
        resolution = [resolution] * num_parameters
    except TypeError:
        pass

    grid = _compute_grid(
        initial_grid,
        resolution=resolution,
        strategy=strategy,
        unique=unique,
        _q_factor=_q_factor,
        drop_quantiles=drop_quantiles,
        api=api,
    )
    if force_contiguous:
        grid = tuple(api.astensor(x, contiguous=True) for x in grid)
    if dense:
        grid = todense(grid)
    return grid


def compute_grid_from_iterable(
    xs,
    resolution: Optional[int | Iterable[int]] = None,
    strategy: Lstrategies = "exact",
    unique=True,
    _q_factor=1.0,
    drop_quantiles=[0, 0],
    dense=False,
    threshold_min=None,
    threshold_max=None,
):
    initial_grids = tuple(
        get_exact_grid(
            x,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
        )
        for x in xs
    )
    api = api_from_tensors(*initial_grids[0])
    num_parameters = len(initial_grids[0])
    grid = tuple(api.cat([x[i] for x in initial_grids]) for i in range(num_parameters))
    return compute_grid(
        grid,
        resolution=resolution,
        strategy=strategy,
        unique=unique,
        _q_factor=_q_factor,
        drop_quantiles=drop_quantiles,
        dense=dense,
    )


def todense(grid, api=None):
    if len(grid) == 0:
        return np.empty(0)
    if api is None:
        api = api_from_tensors(*grid)
    return api.cartesian_product(*grid)


def _compute_grid(
    filtrations_values,
    resolution=None,
    strategy: Lstrategies = "exact",
    unique=True,
    _q_factor=1.0,
    drop_quantiles=[0, 0],
    api=None,
):
    """
    Computes a grid from filtration values, using some strategy.

    Input
    -----
     - `filtrations_values`: `Iterable[filtration of parameter for parameter]`
       where `filtration_of_parameter` is a array[float, ndim=1]
     - `resolution`:Optional[int|tuple[int]]
     - `strategy`: either exact, regular, regular_closest, regular_left, partition, quantile, or precomputed.
     - `unique`: if true, doesn't repeat values in the output grid.
     - `drop_quantiles` : drop some filtration values according to these quantiles
    Output
    ------
    Iterable[array[float, ndim=1]] : the 1d-grid for each parameter.
    """
    if api is None:
        api = api_from_tensors(*filtrations_values)
    try:
        a, b = drop_quantiles
    except:
        a, b = drop_quantiles, drop_quantiles

    ## match doesn't work with cython BUG
    if strategy == "exact":
        if resolution is not None:
            raise ValueError(
                f"Exact strategy cannot have a resolution. Got {resolution=}."
            )
        return filtrations_values
    if resolution is None:
        raise ValueError(f"Strategy {strategy} need a resolution. Got {resolution=}.")
    if strategy == "regular_closest":
        return tuple(
            _todo_regular_closest(f, r, unique, api)
            for f, r in zip(filtrations_values, resolution)
        )
    if strategy == "regular":
        return tuple(
            _todo_regular(f, r, api) for f, r in zip(filtrations_values, resolution)
        )
    if strategy == "regular_left":
        return tuple(
            _todo_regular_left(f, r, unique, api)
            for f, r in zip(filtrations_values, resolution)
        )
    if strategy == "partition":
        return tuple(
            _todo_partition(f, r, unique, api)
            for f, r in zip(filtrations_values, resolution)
        )
    if strategy == "precomputed":
        return filtrations_values
    if a != 0 or b != 0:
        boxes = [
            api.quantile_closest(filtration, [a, b], axis=0)
            for filtration in filtrations_values
        ]
        filtrations_values = [
            filtration[(box[0] < filtration) * (filtration < box[1])]
            for filtration, box in zip(filtrations_values, boxes)
        ]

    if strategy == "quantile":
        F = filtrations_values
        # F = tuple(api.unique(f) for f in filtrations_values)
        max_resolution = [min(len(f), r) for f, r in zip(F, resolution)]
        F = tuple(
            api.quantile_closest(
                f,
                q=api.linspace(0, 1, int(r * _q_factor)),
                axis=0,
            )
            for f, r in zip(F, resolution)
        )

        if unique:
            F = tuple(api.unique(f) for f in F)
            if np.all(np.asarray(max_resolution) > np.asarray([len(f) for f in F])):
                return _compute_grid(
                    filtrations_values=filtrations_values,
                    resolution=resolution,
                    strategy="quantile",
                    _q_factor=1.5 * _q_factor,
                )
        return F
    raise ValueError(
        f"Invalid strategy {strategy}. Pick something in {available_strategies}."
    )


def _todo_regular(f, r, api):
    if api.has_grad(f):
        _mp_logs.warn_autodiff(
            "`strategy=regular` is not differentiable. Removing grad."
        )
    with api.no_grad():
        return api.linspace(api.min(f), api.max(f), r)


def _todo_regular_closest(f, r, unique, api=None):
    if api is None:
        api = api_from_tensor(f)
    f = api.astensor(f)
    if f.ndim != 1:
        raise ValueError(f"Got ndim!=1. {f=}")
    sorted_f = api.sort(f)
    sorted_f_np = api.asnumpy(sorted_f, contiguous=True)
    indices = _mg_nb.regular_closest_1d_indices(sorted_f_np, int(r), unique)
    indices = np.ascontiguousarray(indices)
    return sorted_f[indices]


def _todo_regular_left(f, r, unique, api):
    sorted_f = api.sort(f)
    with api.no_grad():
        f_regular = api.linspace(
            sorted_f[0],
            sorted_f[-1],
            r,
            dtype=sorted_f.dtype,
            device=api.device(sorted_f),
        )
        idx = api.searchsorted(sorted_f, f_regular)
    f_regular_closest = sorted_f[idx]
    if unique:
        f_regular_closest = api.unique(f_regular_closest)
    return f_regular_closest


def _todo_partition(x, resolution, unique, api):
    if api.has_grad(x):
        _mp_logs.warn_autodiff(
            "`strategy=partition` is not differentiable. Removing grad."
        )
    out = _todo_partition_(api.asnumpy(x), resolution, unique)
    return api.from_numpy(out)


def _todo_partition_(data, resolution, unique):
    if data.shape[0] < resolution:
        resolution = data.shape[0]
    k = data.shape[0] // resolution
    partitions = np.partition(data, k)
    f = partitions[[i * k for i in range(resolution)]]
    if unique:
        f = np.unique(f)
    return f


def _inflate_box(box, inflate, relative, api):
    if not inflate:
        return box
    if relative:
        span = box[1] - box[0]
        padding = inflate * api.where(span > 0, span, span * 0 + 1)
    else:
        padding = inflate
    return api.stack((box[0] - padding, box[1] + padding))


def _normalization_box(box, num_parameters):
    api = api_from_tensor(box)
    box = api.astensor(box)
    if box.shape != (2, num_parameters):
        raise ValueError(f"Expected box shape (2, {num_parameters}). Got {box.shape}.")
    if bool(api.asnumpy(api.any(box[1] < box[0]))):
        raise ValueError("Box upper corner must be coordinatewise >= lower corner.")
    return box


def _grid_normalization_box(grid):
    if not grid:
        return np.empty((2, 0), dtype=np.float64)
    api = api_from_tensors(*grid)
    device = api.device(grid[0])
    lower, upper = [], []
    for values in grid:
        values = api.astensor(values, device=device)
        if api.size(values) == 0:
            bounds = api.astensor((0.0, 1.0), device=device)
            lower.append(bounds[0])
            upper.append(bounds[1])
            continue
        finite = (values == values) & (api.abs(values) != api.inf)
        has_finite = api.any(finite)
        zero = api.zeros((), dtype=values.dtype, device=device)
        lower.append(
            api.where(
                has_finite, api.minvalues(api.where(finite, values, api.inf)), zero
            )
        )
        upper.append(
            api.where(
                has_finite, api.maxvalues(api.where(finite, values, -api.inf)), zero + 1
            )
        )
    return api.stack((api.stack(lower), api.stack(upper)))


def _normalize_grid(grid, box):
    if not grid:
        return []
    api = api_from_tensors(*grid)
    device = api.device(grid[0])
    box = api.astensor(box, device=device)
    lower, upper = box
    scale = api.where(upper > lower, upper - lower, upper * 0 + 1)
    return [
        api.where(
            (values == values) & (api.abs(values) != api.inf),
            (values - lower[parameter]) / scale[parameter],
            values,
        )
        for parameter, raw_values in enumerate(grid)
        for values in (api.astensor(raw_values, device=device),)
    ]


def compute_bounding_box(stuff, inflate=0.0, *, relative=False):
    r"""
    Returns an array of shape (2, num_parameters)
    such that for any filtration value $y$ of something in stuff,
    then if (x,z) is the output of this function, we have
    $x\le y \le z$.

    If ``relative`` is true, ``inflate`` is interpreted as a fraction of each
    parameter's range. Otherwise it is an absolute padding value.
    """
    grid = compute_grid(stuff, strategy="regular", resolution=2)
    api = api_from_tensors(*grid)
    box = api.moveaxis(api.stack(grid), 0, 1)
    return _inflate_box(box, inflate, relative, api)


def compute_bounding_box_from_iterable(stuff, inflate=0.0, *, relative=False):
    r"""
    Returns an array of shape (2, num_parameters) bounding all filtration values
    appearing in the iterable ``stuff``. If ``relative`` is true, ``inflate``
    is interpreted as a fraction of each parameter's range. Otherwise it is an
    absolute padding value.
    """
    grid = compute_grid_from_iterable(stuff, strategy="regular", resolution=2)
    api = api_from_tensors(*grid)
    box = api.moveaxis(api.stack(grid), 0, 1)
    return _inflate_box(box, inflate, relative, api)


def push_to_grid(points, grid, return_coordinate=False):
    """
    Given points and a grid (list of one parameter grids),
    pushes the points onto the grid.
    """
    api = api_from_tensors(points, *grid)
    points = api.astensor(points, contiguous=True)
    grid = tuple(api.astensor(g, contiguous=True) for g in grid)
    coordinates = _mg_nb.push_to_grid_coordinates(
        api.asnumpy(points, contiguous=True),
        tuple(api.asnumpy(g, contiguous=True) for g in grid),
    )
    coordinates = np.ascontiguousarray(coordinates)
    if return_coordinate:
        return coordinates
    return evaluate_in_grid(coordinates, grid)


def coarsen_points(points, strategy="exact", resolution=None, coordinate=False):
    grid = _compute_grid(points.T, strategy=strategy, resolution=resolution)
    if coordinate:
        return push_to_grid(points, grid, coordinate), grid
    return push_to_grid(points, grid, coordinate)


def _inf_value(array):
    if isinstance(array, np.dtype):
        return npapi.inf_value(array)

    try:
        api = api_from_tensor(array, strict=True)
    except Exception:
        try:
            import torch
        except Exception:
            torch = None
        if torch is not None and isinstance(array, torch.dtype):
            import multipers.array_api.torch as torchapi

            return torchapi.inf_value(array)
        try:
            return npapi.inf_value(array)
        except Exception as exc:
            raise ValueError(f"Unsupported dtype object: {array!r}") from exc

    return api.inf_value(array)


def _astype_axis(api, axis, dtype):
    """Cast grid values to `dtype`, keeping signed infinities: the extremes of an integer dtype stand for them.
    Values already of `dtype` are returned as is."""
    if axis.dtype == dtype:
        return axis
    if api.is_int(axis):
        limits = api.backend.iinfo(axis.dtype)
        top, bottom = (
            (api.inf, -api.inf)
            if api.is_float(dtype)
            else (api.backend.iinfo(dtype).max, api.backend.iinfo(dtype).min)
        )
        out = api.astype(axis, dtype)
        return api.where(axis == limits.max, top, api.where(axis == limits.min, bottom, out))
    if api.is_int(dtype):
        limits = api.backend.iinfo(dtype)
        top, bottom = axis == api.inf, axis == -api.inf
        out = api.astype(api.where(top | bottom, 0, axis), dtype)
        return api.where(top, limits.max, api.where(bottom, limits.min, out))
    return api.astype(axis, dtype)


def evaluate_in_grid(
    pts,
    grid,
    mass_default=None,
    input_inf_value=None,
    output_inf_value=None,
    api=None,
):
    """
    Input
    -----
     - pts: of the form array[int, ndim=2]
     - grid of the form Iterable[array[float, ndim=1]]
    """
    if pts.ndim != 2:
        raise ValueError(f"`pts` must have ndim == 2. Got {pts.ndim}.")
    if api is None:
        api = api_from_tensors(*grid)
    # The output scalar is the common one of the axes. Integer extremes are signed infinities: they are decoded
    # whenever a value changes scalar, and only gathered values are cast.
    dtype = api.result_type(*grid)
    device = api.device(grid[0])
    if mass_default is not None:
        # A mass value extends its axis. Both are decoded into the output scalar first, so appending promotes no
        # sentinel. The value is decoded on its own device, then moved.
        grid = tuple(
            api.cat([
                _astype_axis(api, g, dtype),
                api.astensor(_astype_axis(api, api.astensor(m).reshape(1), dtype), device=device),
            ])
            for g, m in zip(grid, mass_default)
        )

    if 0 in pts.shape:
        return api.empty(pts.shape, dtype=dtype, device=device)
    pts_api = api_from_tensor(pts)
    pts_inf = pts_api.inf_value(pts) if input_inf_value is None else input_inf_value
    coords_inf = api.inf_value(dtype) if output_inf_value is None else output_inf_value
    infinite = pts == pts_inf
    indices = api.astensor(pts_api.where(infinite, 0, pts), device=device)
    columns = []
    for i, axis in enumerate(grid):
        if axis.shape[0] == 0 and not pts_api.any(~infinite[:, i]):
            # An empty axis has no value: its infinite points read none of it.
            columns.append(api.zeros(indices.shape[:1], dtype=dtype, device=device))
        else:
            columns.append(_astype_axis(api, axis[indices[:, i]], dtype))
    coords = api.where(api.astensor(infinite, device=device), coords_inf, api.stack(columns, axis=1))
    return _astype_axis(api, coords, dtype)


_push_pts_to_lines_jit = {}


def _get_push_pts_to_lines_kernel(api, with_directions):
    key = (api, with_directions)
    if key in _push_pts_to_lines_jit:
        return _push_pts_to_lines_jit[key]

    if with_directions:

        def kernel(pts, basepoints, directions):
            finite = api.isfinite(pts)
            delta = api.where(finite, pts, 0)[None, :, :] - basepoints[:, None, :]
            positive_idx = directions > 0
            safe_directions = api.where(positive_idx, directions, 1)
            terms = api.where(finite, delta / safe_directions[:, None, :], pts)
            within = api.where(finite, delta <= 0, pts < 0)
            zero_terms = api.where(within, -np.inf, np.inf)
            return api.maxvalues(
                api.where(
                    positive_idx[:, None, :],
                    terms,
                    api.where((directions == 0)[:, None, :], zero_terms, -np.inf),
                ),
                axis=2,
            )

    else:

        def kernel(pts, basepoints):
            finite = api.isfinite(pts)
            delta = api.where(finite, pts, 0)[None, :, :] - basepoints[:, None, :]
            return api.maxvalues(api.where(finite, delta, pts), axis=2)

    kernel = api.jit(kernel)
    _push_pts_to_lines_jit[key] = kernel
    return kernel


def sm_in_grid(pts, weights, grid, mass_default=None):
    """Given a measure whose points are coordinates,
    pushes this measure in this grid.

    Parameters
    ----------
    pts
        Integer array of grid coordinates, with one row per point.
    weights
        One-dimensional integer array of weights.
    grid
        Iterable of one-dimensional arrays of grid values.
    mass_default
        Optional extra filtration values appended to the grid axes.
    """
    if pts.ndim != 2:
        raise ValueError(f"invalid dirac locations. got {pts.ndim=} != 2")
    if len(grid) == 0:
        raise ValueError(f"Empty grid given. Got {grid=}")
    num_parameters = pts.shape[1]
    # The grid alone selects the backend: evaluate_in_grid moves mass values to it.
    api = api_from_tensors(*grid)
    grid = [api.astensor(g) for g in grid]

    _grid = list(grid)
    _mass_default = None if mass_default is None else list(mass_default)
    while len(_grid) < num_parameters:
        # Rank deaths past an axis read its infinity, typed and placed as the axis so that it stays a sentinel.
        _grid += [
            api.cat([gt, api.astensor(api.inf_value(gt), dtype=gt.dtype, device=api.device(gt)).reshape(1)])
            for gt in grid
        ]
        if mass_default is not None:
            _mass_default += list(mass_default)

    if not api_from_tensor(pts).is_int(pts):
        pts = np.asarray(pts, dtype=int)
    # Integer coordinates keep their dtype, so that its maximum still reads +inf.
    coords = evaluate_in_grid(pts, tuple(_grid), _mass_default, api=api)
    return (coords, weights)


# TODO : optimize with memoryviews / typing
def sms_in_grid(sms, grid, mass_default=None):
    """Given a measure whose points are coordinates,
    pushes this measure in this grid.

    Parameters
    ----------
    sms
        of the form (signed_measure_like for num_measures)
        where signed_measure_like = tuple(array[int, ndim=2], array[int])
    grid
        Iterable of one-dimensional arrays of grid values.
    mass_default
        Optional default filtration value passed to :func:`sm_in_grid`.
    """
    sms = tuple(
        sm_in_grid(pts, weights, grid=grid, mass_default=mass_default)
        for pts, weights in sms
    )
    return sms


def _push_pts_to_line(
    pts, basepoint, direction=None, api=None, return_coordinate=False
):
    basepoint = api_from_tensors(basepoint).astensor(basepoint)
    if basepoint.ndim != 1:
        raise ValueError(
            f"Expected a basepoint shape of the form (num_parameters,). Got {basepoint.shape=}"
        )
    if direction is not None:
        direction = api_from_tensors(direction).astensor(direction)
        if direction.ndim != 1:
            raise ValueError(
                f"Expected a direction shape of the form (num_parameters,). Got {direction.shape=}"
            )
        direction = direction[None]
    out = _push_pts_to_lines(
        pts,
        basepoint[None],
        directions=direction,
        api=api,
        return_coordinate=return_coordinate,
    )
    if not return_coordinate:
        return out[0]
    projected, coordinates = out
    return projected[0], coordinates[0]


def _push_pts_to_lines(
    pts, basepoints, directions=None, api=None, return_coordinate=False
):
    """Auto-select a JIT backend on CPU; explicit APIs retain their device."""
    device = None
    if api is None:
        tensors = (
            (pts, basepoints) if directions is None else (pts, basepoints, directions)
        )
        api = api_from_tensors(*tensors, jit_promote=True)
        device = "cpu"

    pts = api.astensor(pts, device=device)
    basepoints = api.astensor(basepoints, device=device)

    if directions is None:
        kernel = _get_push_pts_to_lines_kernel(api, with_directions=False)
        out = kernel(pts, basepoints)
    else:
        directions = api.astensor(directions, device=device)
        invalid_rows = api.sum(directions > 0, axis=1) <= 0
        if api.any(invalid_rows):
            invalid_direction = directions[invalid_rows][0]
            raise ValueError(f"Got invalid direction {invalid_direction}")

        kernel = _get_push_pts_to_lines_kernel(api, with_directions=True)
        out = kernel(pts, basepoints, directions)

    if not return_coordinate:
        return out

    order = np.argsort(api.asnumpy(out, contiguous=True), axis=1, kind="stable")
    coordinates = np.empty_like(order)
    coordinates[np.arange(order.shape[0])[:, None], order] = np.arange(
        order.shape[1], dtype=order.dtype
    )
    coordinates = api.astensor(coordinates, dtype=api.int64, device=api.device(out))
    return out, coordinates


def evaluate_mod_in_grid(mod, grid, box=None):
    """Given an MMA module, pushes it into the specified grid.
    Useful for e.g., make it differentiable.

    Input
    -----

    - mod: PyModule
    - grid: Iterable of 1d array, for num_parameters

    Output
    ------

    torch-compatible module in the format:
    ``(num_degrees) x (num_interval of degree) x ((num_birth, num_parameter), (num_death, num_parameters))``

    """
    (birth_sizes, death_sizes), births, deaths = mod.to_flat_idx(grid)
    births = evaluate_in_grid(births, grid)
    deaths = evaluate_in_grid(deaths, grid)
    api = api_from_tensors(births, deaths)
    diff_mod = tuple(
        zip(
            api.split_with_sizes(births, birth_sizes.tolist()),
            api.split_with_sizes(deaths, death_sizes.tolist()),
        )
    )
    return diff_mod
