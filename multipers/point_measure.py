import numpy as np
from typing import Iterable, Optional

from collections import defaultdict

from multipers.array_api import api_from_tensor, api_from_tensors, to_numpy

import multipers.grids as mpg
import multipers.logs as _mp_logs

from . import _grid_helper_nanobind as _mg_nb


# from scipy.sparse import coo_array
# from scipy.ndimage import convolve1d


def signed_betti(hilbert_function: np.ndarray, threshold=False):
    api = api_from_tensor(hilbert_function)
    if api.has_grad(hilbert_function):
        _mp_logs.warn_autodiff(
            "`signed_betti` converts its input to NumPy and loses autodiff information."
        )
    hilbert_function = api.asnumpy(hilbert_function, contiguous=True)
    return _mg_nb.signed_betti_inplace(hilbert_function, threshold=threshold)


def rank_decomposition_by_rectangles(rank_invariant: np.ndarray, threshold=False):
    # takes as input the rank invariant of an n-parameter persistence module
    #   M  :  [0, ..., s_1 - 1] x ... x [0, ..., s_n - 1]  --->  Vec
    # on a grid with dimensions of sizes s_1, ..., s_n. The input is assumed to be
    # given as a tensor of dimensions (s_1, ..., s_n, s_1, ..., s_n), so that,
    # at index [i_1, ..., i_n, j_1, ..., j_n] we have the rank of the structure
    # map M(i) -> M(j), where i = (i_1, ..., i_n) and j = (j_1, ..., j_n), and
    # i <= j, meaning that i_1 <= j_1, ..., i_n <= j_n.
    # NOTE :
    #   - About the input, we assume that, if not( i <= j ), then at index
    #     [i_1, ..., i_n, j_1, ..., j_n] we have a zero.
    #   - Similarly, the output at index [i_1, ..., i_n, j_1, ..., j_n] only
    #     makes sense when i <= j. For indices where not( i <= j ) the output
    #     may take arbitrary values and they should be ignored.
    n = rank_invariant.ndim // 2
    if threshold:
        # zero out the "end"
        for dimension in range(n):
            slicer = tuple(
                [slice(None) for _ in range(n)]
                + [slice(None) if i != dimension else -1 for i in range(n)]
            )
            rank_invariant[slicer] = 0
    to_flip = tuple(range(n, 2 * n))
    return np.flip(signed_betti(np.flip(rank_invariant, to_flip)), to_flip)


def integrate_measure(
    pts,
    weights,
    filtration_grid: Optional[Iterable[np.ndarray]] = None,
    grid_strategy: str = "regular",
    resolution: int | list[int] = 100,
    return_grid=False,
    plot=False,
    **get_fitration_kwargs,
):
    """
    Integrate a point measure on a grid.
    Measure is a sum of diracs, based on points ``pts`` and weights ``weights``.
    For instance, if the signed measure comes from the hilbert signed measure,
    this integration will return the hilbert function on this grid.

    Parameters
    ----------
    pts
        Array of points with shape ``(num_pts, D)``.
    weights
        Array of weights with shape ``(num_pts,)``.
    filtration_grid
        Optional list of one-dimensional arrays.
    resolution
        Integer or list of integers.
    return_grid
        return the grid of the measure
    ``**get_fitration_kwargs``
        Arguments used to compute the grid if it is not given.
    """
    api = api_from_tensors(pts, weights)
    if (
        api.has_grad(pts)
        or api.has_grad(weights)
        or (
            filtration_grid is not None
            and any(api.has_grad(f) for f in filtration_grid)
        )
    ):
        _mp_logs.warn_autodiff(
            "`integrate_measure` converts its inputs to NumPy and loses autodiff information."
        )

    if filtration_grid is None:
        pts_numpy = api.asnumpy(pts)
        filtration_grid = mpg.compute_grid(
            pts_numpy.T,
            strategy=grid_strategy,
            resolution=resolution,
            **get_fitration_kwargs,
        )
    filtration_grid = tuple(
        api_from_tensor(f).asnumpy(f, contiguous=True) for f in filtration_grid
    )
    if api.size(pts) == 0:
        weights_dtype = api.asnumpy(weights).dtype
        out = np.zeros(tuple(len(axis) for axis in filtration_grid), dtype=weights_dtype)
        return (out, filtration_grid) if return_grid else out
    pts = api.asnumpy(pts, contiguous=True)
    weights = api.asnumpy(weights, contiguous=True)
    out = _mg_nb.integrate_measure(pts, weights, filtration_grid)
    if plot:
        from multipers.plots import plot_surface

        plot_surface(filtration_grid, out, discrete_surface=True)
    if return_grid:
        return out, filtration_grid
    return out


## for benchmark purposes
def integrate_measure_python(pts, weights, filtrations):
    weights = np.asarray(weights)
    resolution = tuple([len(f) for f in filtrations])
    out = np.zeros(shape=resolution, dtype=weights.dtype)
    num_pts = pts.shape[0]
    num_parameters = pts.shape[1]
    for i in range(num_pts):  # this is slow.
        indices = (
            filtrations[parameter] >= pts[i][parameter]
            for parameter in range(num_parameters)
        )
        out[np.ix_(*indices)] += weights[i]
    return out


def sparsify(x):
    """
    Given an arbitrary dimensional numpy array, returns (coordinates,data).
    --
    cost : scipy sparse + num_points*num_parameters^2 divisions
    """
    from scipy import sparse

    num_parameters = x.ndim
    sx = sparse.coo_array(x.ravel())
    idx = sx.col
    data = sx.data
    coords = np.empty((data.shape[0], num_parameters), dtype=np.int64)
    for parameter in range(num_parameters - 1, -1, -1):
        idx, coord_of_parameter = np.divmod(idx, x.shape[parameter])
        coords[:, parameter] = coord_of_parameter
    return coords, data


def clean_signed_measure_old(pts, weights, dtype=np.float32):
    """
    Sum the diracs at the same locations. i.e.,
    returns the minimal sized measure to represent the input.
    Mostly useful for, e.g., euler_characteristic from simplical complexes.
    """
    out = {}
    num_diracs, num_parameters = pts.shape[:2]
    for i in range(num_diracs):
        key = tuple(pts[i])  # size cannot be known at compiletime
        out[key] = out.get(key, 0) + weights[i]
    num_keys = len(out)
    new_pts = np.fromiter(
        out.keys(), dtype=np.dtype((dtype, num_parameters)), count=num_keys
    )
    new_weights = np.fromiter(out.values(), dtype=np.int32, count=num_keys)
    idx = np.nonzero(new_weights)
    new_pts = new_pts[idx]
    new_weights = new_weights[idx]
    return (new_pts, new_weights)


def clean_signed_measure(pts, w, dtype=np.int32):
    api = api_from_tensor(pts)
    w_api = api_from_tensor(w)
    _, idx, inv = np.unique(
        api.asnumpy(pts), return_index=True, return_inverse=True, axis=0
    )
    w_numpy = w_api.asnumpy(w)
    new_w = np.bincount(inv, weights=w_numpy).astype(w_numpy.dtype, copy=False)
    new_w = w_api.astensor(new_w, contiguous=True)
    pts, w = pts[idx], new_w
    idx = w != 0
    return pts[idx], w[idx]


def clean_sms(sms):
    """
    Sum the diracs at the same locations. i.e.,
    returns the minimal sized measure to represent the input.
    Mostly useful for, e.g., euler_characteristic from simplical complexes.
    """
    num_sms = len(sms)
    out = [None] * num_sms
    for i in range(num_sms):
        pts, weights = sms[i]
        out[i] = clean_signed_measure(pts, weights)
    return tuple(out)


def zero_out_sm(pts, weights, mass_default):
    r"""
    Zeros out the modules outside of \f$ \{ x\in \mathbb R^n \mid x < \mathrm{mass_default}\}\f$.

    Diracs at or past ``mass_default`` in some coordinate have no mass in this
    half-open window and are dropped before the corners are added.
    """
    api = api_from_tensor(pts)
    w_api = api_from_tensor(weights)
    pts = api.astensor(pts, contiguous=True)
    weights = w_api.astensor(weights, contiguous=True)
    cutoff = api.astensor(mass_default, device=api.device(pts))

    inside = True
    for i in range(len(cutoff)):
        inside = inside & (pts[:, i] < cutoff[i])
    weights = weights[w_api.astensor(to_numpy(inside), device=w_api.device(weights))]
    return _zero_out_inside_sm(pts[inside], weights, cutoff)


def _zero_out_inside_sm(pts, weights, cutoff):
    """Adds the window corners of diracs already strictly below ``cutoff``, one
    scalar per coordinate."""
    api = api_from_tensor(pts)
    w_api = api_from_tensor(weights)
    # Each row of `faces` flags the coordinates moved to the cutoff.
    faces = np.indices((2,) * len(cutoff)).reshape(len(cutoff), -1).T
    corners = api.astensor(faces == 0, device=api.device(pts))
    corner_signs = w_api.astensor(
        1 - 2 * (faces.sum(axis=1) % 2),
        dtype=weights.dtype,
        device=w_api.device(weights),
    )

    new_pts = api.stack(
        [
            api.where(corners[:, None, i], pts[None, :, i], cutoff[i])
            for i in range(len(cutoff))
        ],
        axis=-1,
    )
    new_pts = api.reshape(new_pts, (-1, len(cutoff)))
    new_masses = w_api.reshape(corner_signs[:, None] * weights[None, :], (-1,))

    return clean_signed_measure(new_pts, new_masses)


def zero_out_sms(sms, mass_default):
    r"""
    Zeros out the modules outside of \f$ \{ x\in \mathbb R^n \mid x < \mathrm{mass_default}\}\f$.
    """
    return tuple(zero_out_sm(pts, weights, mass_default) for pts, weights in sms)


def add_sms(sms):
    if len(sms) == 0:
        return (np.empty((0, 2)), np.empty())
    api = api_from_tensor(sms[0][0])
    pts = [sm[0][:] for sm in sms]
    pts = api.cat(pts)

    weights = [sm[1][:] for sm in sms]
    api = api_from_tensor(weights[0])
    weights = api.cat(weights)

    return (pts, weights)


def barcode_from_rank_sm(
    sm: tuple[np.ndarray, np.ndarray],
    basepoint: np.ndarray,
    direction: Optional[np.ndarray] = None,
    full=False,
):
    """
    Given a rank signed measure `sm` and a line with basepoint `basepoint` (1darray) and
    direction `direction` (1darray), projects the rank signed measure on the given line,
    and returns the associated estimated barcode.
    If full is True, the barcode is given as coordinates in R^{`num_parameters`} instead
    of coordinates w.r.t. the line.

    Parameters
    ----------
    sm : tuple[numpy.ndarray, numpy.ndarray]
        Rank signed measure ``(points, weights)``. Points have birth coordinates
        followed by death coordinates.
    basepoint : numpy.ndarray
        Basepoint of the affine line used for slicing.
    direction : numpy.ndarray, optional
        Direction of the affine line. Positive coordinates are used to project
        birth and death endpoints.
    full : bool, default=False
        If true, return endpoints in ambient multiparameter coordinates instead
        of line coordinates.

    Output
    ------
    numpy.ndarray
        Estimated barcode on the selected line. Shape is ``(n, 2)`` when
        ``full=False`` and ``(n, 2, num_parameters)`` when ``full=True``.
    """
    x, w = sm
    api = (
        api_from_tensors(x, basepoint)
        if direction is None
        else api_from_tensors(x, basepoint, direction)
    )
    basepoint = api.astensor(basepoint, contiguous=True)
    num_parameters = basepoint.shape[0]
    x = api.astensor(x, contiguous=True)
    assert x.shape[1] // 2 == num_parameters, (
        f"Incoherent number of parameters. sm:{x.shape[1] // 2} vs {num_parameters}"
    )
    x, y = x[:, :num_parameters], x[:, num_parameters:]
    if direction is not None:
        direction = api.astensor(direction, contiguous=True)
        ok_idx = direction > 0
        if ok_idx.sum() == 0:
            raise ValueError(f"Got invalid direction {direction}")
        zero_idx = None if np.all(api.asnumpy(ok_idx)) else direction == 0
    else:
        direction = api.astensor([1], dtype=basepoint.dtype, contiguous=True)
        ok_idx = slice(None)
        zero_idx = None
    xa = api.maxvalues(
        (x[:, ok_idx] - basepoint[ok_idx]) / direction[ok_idx], axis=1, keepdims=1
    )
    ya = api.minvalues(
        (y[:, ok_idx] - basepoint[ok_idx]) / direction[ok_idx], axis=1, keepdims=1
    )
    if zero_idx is not None:
        xb = api.where(x[:, zero_idx] <= basepoint[zero_idx], -np.inf, np.inf)
        yb = api.where(y[:, zero_idx] <= basepoint[zero_idx], -np.inf, np.inf)
        xs = api.maxvalues(api.cat([xa, xb], axis=1), axis=1, keepdims=1)
        ys = api.minvalues(api.cat([ya, yb], axis=1), axis=1, keepdims=1)
    else:
        xs = xa
        ys = ya
    out = api.cat([xs, ys], axis=1)

    out_np = api.asnumpy(out, dtype=np.float64, contiguous=True)
    w_api = api_from_tensor(w)
    w_np = w_api.asnumpy(w, dtype=np.int64, contiguous=True)
    _, first_idx, inv = np.unique(
        out_np, return_index=True, return_inverse=True, axis=0
    )
    order = np.argsort(first_idx, kind="stable")
    first_idx = np.ascontiguousarray(first_idx[order], dtype=np.int64)
    agg_w = np.bincount(inv, weights=w_np).astype(np.int64, copy=False)[order]
    keep = np.nonzero((out_np[first_idx, 0] < out_np[first_idx, 1]) & (agg_w > 0))[0]
    if len(keep) == 0:
        out = api.empty((0, 2), dtype=out.dtype, device=api.device(out))
    else:
        keep = np.ascontiguousarray(keep, dtype=np.int64)
        out = out[first_idx[keep]]
        repeat_idx = np.ascontiguousarray(
            np.repeat(np.arange(len(keep), dtype=np.int64), agg_w[keep])
        )
        out = out[repeat_idx]
    if full:
        out = basepoint[None, None] + out[..., None] * direction[None, None]
    return out


def estimate_rank_from_rank_sm(sm: tuple, a, b) -> np.int64:
    """
    Given a rank signed measure (sm) and two points (a) and (b),
    estimates the rank between these two points.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if not (a <= b).all():
        return 0
    x, w = sm
    num_parameters = x.shape[1] // 2
    assert a.shape[0] == b.shape[0] == num_parameters, (
        f"Incoherent number of parameters. sm:{num_parameters} vs {a.shape[0]} and {b.shape[0]}"
    )
    idx = (
        (x[:, :num_parameters] <= a[None]).all(1)
        * (x[:, num_parameters:] > b[None]).all(1)
    ).ravel()
    return w[idx].sum()


def rectangle_to_hook_minimal_signed_barcode(
    pts,
    w,
):
    if pts.shape[1] != 4:
        raise NotImplementedError(
            "Only works for 2-parameter persistence modules for the moment."
        )
    api = api_from_tensor(pts)
    pts = api.astensor(pts)
    w = np.asarray(w)
    ## [a,b], [a, a0b1], [a,b0a1], proj, V,H

    projectives_idx = (pts[:, 3] == np.inf) * (pts[:, 2] == np.inf)
    pts_proj = pts[projectives_idx]
    w_proj = w[projectives_idx]
    pts = pts[~projectives_idx]
    w = w[~projectives_idx]
    # print("projectives:", pts_proj)

    vert_blocks_idx = pts[:, 3] == np.inf
    pts_V = pts[vert_blocks_idx]
    w_V = w[vert_blocks_idx]
    pts_V[:, 3] = pts_V[:, 1]
    pts = pts[~vert_blocks_idx]
    w = w[~vert_blocks_idx]
    # print("vertical:", pts_V)

    h_idx = pts[:, 2] == np.inf
    pts_H = pts[h_idx]
    w_H = w[h_idx]
    pts_H[:, 2] = pts_H[:, 0]
    pts = pts[~h_idx]
    w = w[~h_idx]
    # print("horizontal:", pts_H)

    new_w = np.concatenate([-w, w, w, w_proj, w_V, w_H])

    pts_b0a1 = api.tensor(pts)
    pts_b0a1[:, 3] = pts[:, 1]
    pts_a0b1 = api.tensor(pts)
    pts_a0b1[:, 2] = pts[:, 0]

    new_pts = api.cat([pts, pts_b0a1, pts_a0b1, pts_proj, pts_V, pts_H], axis=0)
    # pts,w = new_pts,new_w
    pts, w = clean_signed_measure(new_pts, new_w)

    # Everything infinite is handled separately anyway
    # inf0 = pts[:,2] == np.inf
    # inf1 = pts[:,3] == np.inf
    # pts[inf0,3] = pts[inf0,1]
    # pts[inf1,2] = pts[inf1,0]
    # pts,w = clean_signed_measure(pts,w)

    return pts, w
