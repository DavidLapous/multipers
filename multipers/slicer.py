from __future__ import annotations

import os
from functools import partial
from typing import Any, Optional
from warnings import warn

import numpy as np

import multipers
import multipers.logs as _mp_logs
from multipers import _slicer_nanobind as _nb
from multipers.array_api import (
    _looks_like_jax,
    _looks_like_torch,
    api_from_tensor,
    api_from_tensors,
    to_numpy,
)
import multipers.array_api.numpy as npapi
from multipers.grids import (
    _grid_normalization_box,
    _normalization_box,
    _inf_value,
    _normalize_grid,
    compute_grid,
    evaluate_in_grid,
    sanitize_grid,
    _push_pts_to_lines,
)


Slicer_type = _nb.Slicer
_from_packed = _nb._from_packed
_from_squeezed_packed = _nb._from_squeezed_packed
available_columns = set(_nb.available_columns)
available_dtype = {np.dtype(dtype).type for dtype in _nb.available_dtype}
available_pers_backend = set(_nb.available_pers_backend)
available_filtration_container = set(_nb.available_filtration_container)
_valid_dtype = Any
_valid_pers_backend = str
_column_type = str
_filtration_container_type = str


def _has_filtration_grid(self) -> bool:
    return (
        self.filtration_grid is not None
        and len(self.filtration_grid) > 0
        and len(self.filtration_grid[0]) > 0
    )


def _info(self):
    print(self._info_string())


def _repr(self):
    return (
        f"slicer[backend={self.pers_backend},dtype={np.dtype(self.dtype).name},"
        f"num_param={self.num_parameters},vineyard={self.is_vine},kcritical={self.is_kcritical},"
        f"is_squeezed={self.is_squeezed},is_pres={self.is_pres},is_minpres={self.is_minpres},"
        f"is_minres={self.is_minres},max_dim={self.dimension}]"
    )


def _astype(
    self,
    vineyard=None,
    kcritical=None,
    dtype=None,
    col=None,
    pers_backend=None,
    filtration_container=None,
):
    vineyard = self.is_vine if vineyard is None else vineyard
    kcritical = self.is_kcritical if kcritical is None else kcritical
    dtype = self.dtype if dtype is None else dtype
    col = self.col_type if col is None else col
    pers_backend = self.pers_backend if pers_backend is None else pers_backend
    filtration_container = (
        self.filtration_container
        if filtration_container is None
        else filtration_container
    )
    new_slicer = get_matrix_slicer(
        vineyard, kcritical, dtype, col, pers_backend, filtration_container
    )
    if new_slicer.keywords == _nb._slicer_descriptor(self):
        return self
    return new_slicer(self)


def _get_filtrations(
    self, unsqueeze=False, raw=False, view=False, packed=False, copy=None
):
    if copy is not None:
        if view:
            raise ValueError(
                "Got both copy and view arguments. Please provide only one."
            )
        view = not bool(copy)
    if unsqueeze:
        view = False
    if packed and unsqueeze:
        raise NotImplementedError("packed=True is incompatible with unsqueeze=True.")
    if packed and view:
        raise ValueError("packed=True does not support view=True.")
    if packed and not self.is_kcritical:
        raise ValueError(
            "packed=True is only available for k-critical filtrations. Use view=False for one-critical detached output."
        )
    if unsqueeze and not self.is_squeezed:
        raise ValueError(f"Already unsqueezed. Got {unsqueeze=}")

    if not unsqueeze:
        return self._get_filtrations_impl(raw=raw, view=view, packed=packed)
    grid = self.filtration_grid
    indexed = self._grade_encoding == "indexed"
    if not self.is_kcritical:
        return _grid_values(self._get_filtrations_impl(), grid, indexed)
    indptr, codes = self._get_filtrations_impl(packed=True)
    values = _grid_values(codes, grid, indexed)
    return [values[start:stop] for start, stop in zip(indptr[:-1], indptr[1:])]


def _grid_values(codes, grid, indexed=False, *, inf_overflow=True):
    """Grid values of squeezed codes, axis by axis. Codes past their axis (its length, the dtype maximum or +inf)
    are +inf and negative codes (the dtype minimum or -inf) are -inf; indexed storage reserves -1 and -2 for them."""
    codes = np.asarray(codes).reshape(len(codes), len(grid))  # an empty slicer has no parameters
    sizes = np.asarray([len(g) for g in grid])
    above = codes >= sizes
    below = codes < 0
    if indexed:
        above |= codes == -2
        below = codes == -1
    indices = np.where(above, 0 if inf_overflow else sizes - 1, codes)
    indices[below] = 0
    out = evaluate_in_grid(indices.astype(np.int32), grid)
    api = api_from_tensor(out)
    inf = _inf_value(out)
    if inf_overflow:
        out = api.set_at(out, np.nonzero(above), inf)
    # -inf, or the minimum of an integer grid dtype (its maximum stands for +inf).
    lower = -inf if api.is_float(out) else api.backend.iinfo(out.dtype).min
    return api.set_at(out, np.nonzero(below), lower)


def _compute_persistence(
    self, one_filtration=None, ignore_infinite_filtration_values=True, verbose=False
):
    if one_filtration is not None:
        if verbose:
            print(
                f"Computing persistence on custom filtration: shape={np.shape(one_filtration)}"
            )
        one_filtration = to_numpy(one_filtration)
        if one_filtration.ndim == 0 or one_filtration.ndim > 2:
            raise ValueError(
                f"Expected a filtration shape of the form ((num_1_param), num_generators). Got {one_filtration.shape=}"
            )
        squeeze = False
        if one_filtration.ndim == 1:
            one_filtration = one_filtration[None]
            squeeze = True
        out = self._compute_persistence_on_slices(
            one_filtration,
            ignore_infinite_filtration_values=ignore_infinite_filtration_values,
        )
        return out[0] if squeeze else out
    self.initialize_persistence_computation(ignore_infinite_filtration_values)
    return self.get_barcode()


def _filtration_bounds(self, finite=False):
    values = np.asarray(self.get_filtrations_values(), dtype=self.dtype)
    if values.size == 0:
        return np.empty((2, 0), dtype=self.dtype)
    if finite:
        values = np.where(np.isfinite(values), values, np.nan)
        return np.asarray(
            [np.nanmin(values, axis=0), np.nanmax(values, axis=0)], dtype=self.dtype
        )
    return np.asarray([values.min(axis=0), values.max(axis=0)], dtype=self.dtype)


def _get_filtration_grid(self, grid_strategy="exact", **infer_grid_kwargs):
    return compute_grid(
        self.get_filtrations_values().T, strategy=grid_strategy, **infer_grid_kwargs
    )


def _normalize_filtrations(self, box=None):
    if self.is_squeezed:
        box = (
            _grid_normalization_box(self.filtration_grid)
            if box is None
            else _normalization_box(box, self.num_parameters)
        )
        self.filtration_grid = _normalize_grid(self.filtration_grid, box)
        return self

    box = None if box is None else _normalization_box(box, self.num_parameters)
    return self._normalize_filtrations_raw(box)


def _bp_dir_to_2d(basepoints, directions, api):
    basepoints = api.astensor(basepoints)
    if basepoints.ndim == 1:
        basepoints = basepoints.reshape(1, -1)

    if basepoints.ndim != 2:
        raise ValueError(
            f"Expected a basepoint shape of the form (num_parameters,). Got {basepoints.shape=}"
        )
    if directions is not None:
        directions = api.astensor(directions)
        if directions.ndim == 1:
            directions = directions[None]
        if directions.ndim != 2:
            raise ValueError(
                f"Expected a direction shape of the form (num_parameters,). Got {directions.shape=}"
            )
        if directions.shape[1] != basepoints.shape[1]:
            raise ValueError("Directions and basepoints must have the same width.")
        if len(directions) == 1 and len(basepoints) != 1:
            directions = api.repeat_interleave(directions, len(basepoints), 0)
        elif len(directions) != len(basepoints):
            raise ValueError("Provide one direction or one per basepoint.")

    return basepoints, directions


def _grid_axes(grid, *, dtype_only=False):
    """Contiguous CPU views for native grid operations, preserving each axis dtype.
    With `dtype_only`, zero-length axes carry each dtype without moving the grid's payload."""
    if grid is None:
        return None
    axes = []
    for axis in grid:
        if not hasattr(axis, "dtype"):
            axis = _constructor_to_cpu(axis)  # Materialize one-shot iterables.
        api = api_from_tensor(axis)
        if dtype_only and api.is_tensor(axis):
            axis = axis[:0]
        # ascontiguousarray would promote a scalar to a valid-looking one-element axis.
        axis = api.asnumpy(axis, contiguous=getattr(axis, "ndim", 1) != 0)
        axes.append(axis[:0] if dtype_only else axis)
    return axes


def _push_to_line(self, basepoint, direction=None):
    return self._push_to_line_impl(basepoint, direction, _grid_axes(self._projection_grid))


def _get_barcode(self):
    return self._get_barcode_raw(_grid_axes(self._projection_grid, dtype_only=True))


def _current_bc(self, keep_inf=True, full=False, basepoint=None, direction=None):
    bcs = tuple(np.asarray(stuff, dtype=self.dtype) for stuff in self.get_barcode())
    if not keep_inf:
        inf_value = self._inf_value
        bcs = tuple(
            np.asarray(
                [a for a in stuff if a[1] < inf_value],
                dtype=np.dtype((self.dtype, 2)),
            )
            for stuff in bcs
        )
    if full:
        bcs = _bc_to_full(bcs, basepoint, direction)
    return bcs


def _pers_on_line(
    self,
    basepoint,
    direction=None,
    keep_inf=True,
    full=False,
    ignore_infinite_filtration_values=True,
):
    self.push_to_line(basepoint, direction)
    self.initialize_persistence_computation(ignore_infinite_filtration_values)
    return _current_bc(
        self,
        keep_inf=keep_inf,
        full=full,
        basepoint=basepoint,
        direction=direction,
    )


def _barcode_coordinates_to_values(
    self, barcode, line_values, line_coordinates, api, keep_inf
):
    coord_values = api.set_at(
        api.zeros(
            line_values.shape, dtype=line_values.dtype, device=api.device(line_values)
        ),
        line_coordinates,
        line_values,
    )
    inf_coord = self._inf_value
    out = []
    for dim_barcode in barcode:
        raw_coords = np.asarray(dim_barcode)
        # Native floating slicers return +inf even for an integer-ranked slice.
        # Map its sentinel before casting; -1 is outside the nonnegative ranks.
        with np.errstate(invalid="raise"):
            coords = np.where(raw_coords == inf_coord, -1, raw_coords).astype(np.int64)
        current = evaluate_in_grid(
            coords,
            (coord_values, coord_values),
            input_inf_value=-1,
            output_inf_value=api.inf,
            api=api,
        )
        if not keep_inf:
            current = current[current[:, 1] < api.inf]
        out.append(current)
    return tuple(out)


def _persistence_on_ranked_slices(self, coords, values, api, ignore_infinite):
    slices = coords
    if ignore_infinite:
        # Keep the original ranks for decoding. The sentinel belongs to the input rank dtype.
        slices = np.where(
            api.asnumpy(values) == np.inf, api.inf_value(coords), api.asnumpy(coords)
        )
    return self.compute_persistence(
        slices, ignore_infinite_filtration_values=ignore_infinite
    )


def _coordinate_persistence_on_lines(
    self,
    filtration_points,
    basepoints,
    directions,
    api,
    keep_inf,
    full,
    ignore_infinite_filtration_values,
):
    dims = np.asarray(self.get_dimensions(), dtype=np.int32)
    dim_values = np.arange(dims[0], dims[-1] + 1, dtype=dims.dtype)
    starts = np.searchsorted(dims, dim_values, side="left")
    ends = np.searchsorted(dims, dim_values, side="right")
    fil_blocks = []
    coord_blocks = []
    next_rank = 0
    for start, end in zip(starts, ends):
        fil_block, coord_block = _push_pts_to_lines(
            filtration_points[start:end],
            basepoints,
            directions,
            api=api,
            return_coordinate=True,
        )
        fil_blocks.append(fil_block)
        coord_blocks.append(coord_block + next_rank)
        next_rank += end - start

    fil = api.cat(fil_blocks, axis=1)
    coords = api.cat(coord_blocks, axis=1)
    coord_barcodes = _persistence_on_ranked_slices(
        self, coords, fil, api, ignore_infinite_filtration_values
    )
    out = tuple(
        _barcode_coordinates_to_values(
            self, barcode, line_values, line_coordinates, api, keep_inf
        )
        for barcode, line_values, line_coordinates in zip(coord_barcodes, fil, coords)
    )
    if full:
        out = _bc_to_full(out, basepoints, directions, api=api)
    return out


def _coordinate_persistence_on_kcritical_lines(
    self,
    filtration_points,
    filtration_indptr,
    basepoints,
    directions,
    api,
    keep_inf,
    full,
    ignore_infinite_filtration_values,
):
    projected = _push_pts_to_lines(filtration_points, basepoints, directions, api=api)
    fil = api.segment_min(projected.T, filtration_indptr).T
    order = np.argsort(api.asnumpy(fil, contiguous=True), axis=1, kind="stable")
    coords = np.empty_like(order)
    coords[np.arange(order.shape[0])[:, None], order] = np.arange(
        order.shape[1], dtype=order.dtype
    )
    coords = api.to_device(api.astensor(coords, dtype=api.int64), api.device(fil))
    coord_barcodes = _persistence_on_ranked_slices(
        self, coords, fil, api, ignore_infinite_filtration_values
    )
    out = tuple(
        _barcode_coordinates_to_values(
            self, barcode, line_values, line_coordinates, api, keep_inf
        )
        for barcode, line_values, line_coordinates in zip(coord_barcodes, fil, coords)
    )
    if full:
        out = _bc_to_full(out, basepoints, directions, api=api)
    return out


def _persistence_on_lines(
    self,
    basepoints,
    directions=None,
    keep_inf=True,
    full=False,
    ignore_infinite_filtration_values=True,
    api=None,
    *,
    _single_input=False,
):
    if self.is_squeezed:
        if api is None:
            api = api_from_tensors(basepoints, *self.filtration_grid)
        basepoints, directions = _bp_dir_to_2d(basepoints, directions, api)

        if self.is_kcritical:
            filtration_indptr, points = self.get_filtrations(packed=True)
            if np.any(filtration_indptr[1:] == filtration_indptr[:-1]):
                raise ValueError("Multicritical generators must have a critical grade.")
            fil = _grid_values(
                points,
                self.filtration_grid,
                self._grade_encoding == "indexed",
            )
            return _coordinate_persistence_on_kcritical_lines(
                self,
                fil,
                filtration_indptr,
                basepoints,
                directions,
                api,
                keep_inf,
                full,
                ignore_infinite_filtration_values,
            )
        fil = _grid_values(
            self.get_filtrations(),
            self.filtration_grid,
            self._grade_encoding == "indexed",
        )
        return _coordinate_persistence_on_lines(
            self,
            fil,
            basepoints,
            directions,
            api,
            keep_inf,
            full,
            ignore_infinite_filtration_values,
        )

    if npapi.is_float(self.dtype) and not self.is_kcritical:
        if api is None:
            api = api_from_tensors(basepoints)
        basepoints, directions = _bp_dir_to_2d(basepoints, directions, api)
        if api.has_grad(basepoints) or (
            directions is not None and api.has_grad(directions)
        ):
            _mp_logs.warn_autodiff(
                "Ignored gradient from input. Use a squeezed slicer for autodiff."
            )

        out = self.compute_persistence(
            _push_pts_to_lines(
                api.astensor(np.asarray(self.get_filtrations(), dtype=self.dtype)),
                basepoints,
                directions,
                api=api,
            ),
            ignore_infinite_filtration_values=ignore_infinite_filtration_values,
        )
        if not keep_inf:
            inf_value = self._inf_value
            out = tuple(
                tuple(stuff[stuff[:, 1] < inf_value] for stuff in barcode)
                for barcode in out
            )
        if full:
            out = _bc_to_full(out, basepoints, directions)
        return out

    if api is None:
        api = api_from_tensors(basepoints)
    basepoints, directions = _bp_dir_to_2d(basepoints, directions, api)
    if api.has_grad(basepoints) or (
        directions is not None and api.has_grad(directions)
    ):
        _mp_logs.warn_autodiff(
            "Ignored gradient from input. Use a squeezed slicer for autodiff."
            if _single_input
            else "Ignored gradient from input. Use `persistence_on_line` for autodiff (supports multilines)."
        )

    if npapi.is_int(self.dtype) and not self.is_squeezed:
        raise ValueError(
            "Unsqueeze tensor, or provide a filtration grid. Cannot slice lines with integers."
        )

    basepoints = api.asnumpy(basepoints)
    directions = None if directions is None else api.asnumpy(directions)

    out = []
    for i, bp in enumerate(basepoints):
        direction = None if directions is None else directions[i]
        if i == 0 or not self.is_vine:
            out.append(
                _pers_on_line(
                    self,
                    bp,
                    direction,
                    keep_inf=keep_inf,
                    full=full,
                    ignore_infinite_filtration_values=ignore_infinite_filtration_values,
                )
            )
        else:
            self.push_to_line(bp, direction)
            self.update_persistence_computation(ignore_infinite_filtration_values)
            out.append(
                _current_bc(
                    self,
                    keep_inf=keep_inf,
                    full=full,
                    basepoint=bp,
                    direction=direction,
                )
            )
    return tuple(out)


def _persistence_on_line(
    self,
    basepoint,
    direction=None,
    keep_inf=True,
    full=False,
    ignore_infinite_filtration_values=True,
    api=None,
):
    out = _persistence_on_lines(
        self,
        basepoint,
        direction,
        keep_inf=keep_inf,
        full=full,
        ignore_infinite_filtration_values=ignore_infinite_filtration_values,
        api=api,
        _single_input=True,
    )
    if api is None:
        api = api_from_tensors(basepoint)
    basepoint = api.astensor(basepoint)
    if self.is_squeezed:
        return out if basepoint.ndim != 1 else out[0]
    if basepoint.ndim != 1:
        raise ValueError(
            f"Expected a basepoint shape of the form (num_parameters,). Got {basepoint.shape=}"
        )
    if direction is not None:
        direction = api.astensor(direction)
        if direction.ndim != 1:
            raise ValueError(
                f"Expected a direction shape of the form (num_parameters,). Got {direction.shape=}"
            )
    return out[0]


# def _getstate(self):
#     return (
#         self._serialize_state(),
#         self.filtration_grid,
#         getattr(self, "_generator_basis", None),
#         self.minpres_degree,
#         self.is_minres,
#         self.pres_degree,
#     )


def _looks_like_serialized_state(state) -> bool:
    try:
        arr = np.asarray(state)
    except ValueError:
        return False
    return arr.ndim == 1 and arr.dtype == np.uint8


# def _setstate(self, dump):
#     explicit_is_minres = None
#     pres_degree = -1
#     if isinstance(dump, tuple) and len(dump) == 6 and _looks_like_serialized_state(dump[0]):
#         serialized, filtration_grid, generator_basis, minpres_degree, explicit_is_minres, pres_degree = dump
#         serialized_is_minres = bool(self._deserialize_state(serialized))
#     elif isinstance(dump, tuple) and len(dump) == 5 and _looks_like_serialized_state(dump[0]):
#         serialized, filtration_grid, generator_basis, minpres_degree, explicit_is_minres = dump
#         serialized_is_minres = bool(self._deserialize_state(serialized))
#     elif isinstance(dump, tuple) and len(dump) == 4:
#         serialized, filtration_grid, generator_basis, minpres_degree = dump
#         serialized_is_minres = bool(self._deserialize_state(serialized))
#     elif isinstance(dump, tuple) and len(dump) == 3:
#         serialized, filtration_grid, minpres_degree = dump
#         generator_basis = None
#         serialized_is_minres = bool(self._deserialize_state(serialized))
#     else:
#         generator_basis = None
#         boundaries, dimensions, filtrations, filtration_grid, minpres_degree = dump
#         self._copy_from_any(type(self)(boundaries, dimensions, filtrations))
#         serialized_is_minres = False
#     if explicit_is_minres is not None:
#         serialized_is_minres = serialized_is_minres or bool(explicit_is_minres)
#     if pres_degree < 0 and minpres_degree >= 0:
#         pres_degree = minpres_degree
#     self._mark_pres(pres_degree)
#     self._mark_minpres(minpres_degree, is_minres=serialized_is_minres)
#     self.filtration_grid = filtration_grid
#     self._generator_basis = generator_basis


def _bc_to_full(bcs, basepoint, direction=None, *, api=npapi):
    basepoint = api.astensor(basepoint)
    if basepoint.ndim > 1:
        directions = [None] * len(basepoint) if direction is None else direction
        return tuple(
            _bc_to_full(current, bp, dir_, api=api)
            for current, bp, dir_ in zip(bcs, basepoint, directions)
        )

    direction = api.astensor(1 if direction is None else direction, device=api.device(basepoint))
    moves = direction != 0
    out = []
    for bc in bcs:
        times = bc[..., None]
        infinite = (times == api.inf) | (times == -api.inf)
        offsets = api.where(moves & ~infinite, times, 0) * direction
        endpoints = offsets + basepoint
        # Restore infinite endpoints after arithmetic so they contribute no gradients.
        out.append(api.where(moves & infinite, api.where(direction < 0, -times, times), endpoints))
    return tuple(out)


def _is_minimal_presentation(slicer):
    filtrations = np.asarray(slicer.get_filtrations())
    if filtrations.ndim != 2:
        return False
    indptr, boundary = slicer.get_boundaries(packed=True)
    lengths = np.diff(indptr).astype(np.int64, copy=False)
    if boundary.size == 0:
        return True
    sources = np.repeat(np.arange(len(slicer)), lengths)
    return not np.any(np.all(filtrations[sources] == filtrations[boundary], axis=1))


def _grid_squeeze(
    self,
    filtration_grid=None,
    strategy="exact",
    resolution=None,
    coordinates=True,
    inplace=False,
    grid_strategy=None,
    threshold_min=None,
    threshold_max=None,
):
    """Coarsen the grades onto a grid, storing grid indices or snapped values.

    A squeezed Slicer stores, for each grade and parameter, an integer index
    into ``filtration_grid`` (one 1D axis per parameter). The grade it
    represents is the axis value at that index, which :meth:`unsqueeze`
    decodes. A grade inside the range of an axis moves to its nearest axis
    value, and a tie moves up: on the axis ``[0, 2]``, ``0.25`` goes to ``0``
    and ``1`` goes to ``2``. A grade above the last axis value gets the index
    ``len(axis)``, which decodes to ``+inf`` by default.

    :param filtration_grid: One increasing 1D array (or array-API tensor) per
        parameter. If ``None``, it is computed by
        :func:`multipers.grids.compute_grid` with ``strategy``, ``resolution``,
        ``threshold_min`` and ``threshold_max``.
    :param strategy: Strategy passed to :func:`multipers.grids.compute_grid`.
    :param resolution: Resolution passed to :func:`multipers.grids.compute_grid`.
    :param coordinates: If true (the default), store grid indices and attach the
        grid, so the result is squeezed. If false, replace each grade by the
        axis value it snaps to and attach no grid.
    :param inplace: If true, modify and return the receiver.
    :param grid_strategy: Deprecated alias of ``strategy``.
    :param threshold_min: Lower bounds passed to :func:`multipers.grids.compute_grid`.
    :param threshold_max: Upper bounds passed to :func:`multipers.grids.compute_grid`.
    :returns: The squeezed or snapped Slicer, as described below.

    Which Slicer is modified and returned:

    - Unsqueezed receiver with ``coordinates=True``: a new squeezed copy. The
      receiver is unchanged unless ``inplace=True``.
    - Unsqueezed receiver with ``coordinates=False``: the receiver itself,
      snapped in place, even when ``inplace=False``.
    - Squeezed receiver: :meth:`unsqueeze` first decodes it into a temporary
      Slicer, which is then squeezed with the same ``coordinates`` and
      ``inplace`` options. The receiver is never modified; with
      ``inplace=True`` or ``coordinates=False``, the returned Slicer is that
      temporary one. Without ``filtration_grid``, the new grid is computed
      from the stored grid axes. The temporary Slicer holds the represented
      grades, so an earlier coarsening is not undone.

    Minimal-presentation marks are kept when the result is still minimal;
    otherwise only the presentation degree is kept.

    .. rubric:: Example

    .. code-block:: python

        import numpy as np
        import multipers as mp

        ctor = mp.Slicer(return_type_only=True)
        s = ctor([[], [], [0, 1]], [0, 0, 1], [[0.0, 0.0], [0.0, 0.0], [1.5, 1.5]])
        axes = (np.array([0.0, 2.0]), np.array([0.0, 2.0]))

        squeezed = s.grid_squeeze(axes)  # a copy storing grid indices
        assert squeezed.get_filtrations()[-1].tolist() == [1, 1]
        assert squeezed.unsqueeze().get_filtrations()[-1].tolist() == [2.0, 2.0]
        assert s.get_filtrations()[-1].tolist() == [1.5, 1.5]

        assert s.grid_squeeze(axes, coordinates=False) is s  # snaps s itself
        assert s.get_filtrations()[-1].tolist() == [2.0, 2.0]
    """
    if grid_strategy is not None:
        warn(
            "`grid_strategy` is deprecated, use `strategy` instead.", DeprecationWarning
        )
        strategy = grid_strategy

    if self.is_squeezed:
        _mp_logs.warn_copy("Squeezing an already squeezed slicer.")
        temp = self.unsqueeze()
        if filtration_grid is None:
            filtration_grid = compute_grid(
                self.filtration_grid,
                strategy=strategy,
                resolution=resolution,
                threshold_min=threshold_min,
                threshold_max=threshold_max,
            )
        return temp.grid_squeeze(
            filtration_grid, coordinates=coordinates, inplace=inplace
        )

    pres_degree = self.pres_degree
    minpres_degree = self.minpres_degree
    is_minres = self.is_minres
    if (
        filtration_grid is None
        and strategy == "exact"
        and resolution is None
        and threshold_min is None
        and threshold_max is None
        and coordinates
    ):
        # One native pass computes the exact grid and coordinates, and publishes both.
        out = self._grid_squeeze_exact_raw(inplace)
    else:
        if filtration_grid is None:
            filtration_grid = compute_grid(
                self.get_filtrations_values().T,
                strategy=strategy,
                resolution=resolution,
                threshold_min=threshold_min,
                threshold_max=threshold_max,
            )
        api = api_from_tensor(filtration_grid[0]) if len(filtration_grid) else None
        if inplace or not coordinates:
            self.coarsen_on_grid_inplace(filtration_grid, coordinates)
            if minpres_degree >= 0 and _is_minimal_presentation(self):
                self._mark_minpres(minpres_degree, is_minres=is_minres)
            else:
                self._mark_pres(pres_degree)
            if coordinates:
                self.filtration_grid = sanitize_grid(filtration_grid, api=api)
            return self
        out = self.coarsen_on_grid_copy(filtration_grid)
        if coordinates:
            out.filtration_grid = sanitize_grid(filtration_grid, api=api)
    if minpres_degree >= 0 and _is_minimal_presentation(out):
        out._mark_minpres(minpres_degree, is_minres=is_minres)
    else:
        out._mark_pres(pres_degree)
    return out


def _clean_filtration_grid(self):
    if not self.is_squeezed:
        raise ValueError("No grid to clean.")
    return self._clean_filtration_grid_raw()


def _minpres(
    self,
    degree=-1,
    degrees=None,
    backend=None,
    force=True,
    auto_clean=True,
    full_resolution=True,
    use_chunk=True,
    use_clearing=True,
    keep_generators=False,
):
    if degrees is None:
        degrees = []
    from multipers.ops import minimal_presentation

    return minimal_presentation(
        self,
        degree=degree,
        degrees=degrees,
        backend=backend,
        force=force,
        auto_clean=auto_clean,
        full_resolution=full_resolution,
        use_chunk=use_chunk,
        use_clearing=use_clearing,
        keep_generators=keep_generators,
    )


def _to_scc(
    self,
    path: os.PathLike,
    degree=-1,
    rivet_compatible=False,
    ignore_last_generators=False,
    strip_comments=False,
    reverse=False,
    unsqueeze=True,
):
    if degree == -1 and not rivet_compatible:
        degree = 1
    if self.is_squeezed and unsqueeze:
        kwargs = dict(
            path=path,
            degree=degree,
            rivet_compatible=rivet_compatible,
            ignore_last_generators=ignore_last_generators,
            strip_comments=strip_comments,
            reverse=reverse,
            unsqueeze=False,
        )
        self.unsqueeze().to_scc(**kwargs)
        return
    self._to_scc_raw(
        os.fspath(path),
        degree,
        rivet_compatible,
        ignore_last_generators,
        strip_comments,
        reverse,
    )


def _unsqueeze(self, grid=None, inf_overflow=True):
    """Decode a squeezed Slicer into a new Slicer whose grades are grid values.

    Each stored index is replaced by the value at that index on the
    corresponding axis of ``grid``. The result holds the represented grades,
    not the grades before squeezing: a grade moved by coarsening stays moved,
    so an edge at ``1.5`` squeezed onto the axes ``[0, 2]`` decodes to ``2.0``.

    :param grid: One 1D array per parameter. Defaults to the stored
        ``filtration_grid``; another grid decodes the same indices on its axes.
        A Slicer without a stored grid needs an explicit one.
    :param inf_overflow: If true (the default), indices past the end of an axis,
        including the upper sentinels, decode to ``+inf``; if false, they decode
        to the last axis value. Lower sentinels always decode to ``-inf`` (the
        minimum value for an integer grid).
    :returns: A new unsqueezed Slicer with the same backend, vineyard mode,
        criticality, column and filtration container. Its dtype is the dtype of
        the first grid axis when this build enables it, else ``float64`` for a
        floating axis and checked ``int32`` for an integer axis. Presentation
        marks and a retained generator basis are copied.

    .. rubric:: Example

    .. code-block:: python

        import numpy as np
        import multipers as mp

        ctor = mp.Slicer(return_type_only=True)
        s = ctor([[], [], [0, 1]], [0, 0, 1], [[0.0, 0.0], [0.0, 0.0], [1.5, 1.5]])
        squeezed = s.grid_squeeze((np.array([0.0, 2.0]), np.array([0.0, 2.0])))
        decoded = squeezed.unsqueeze()
        assert not decoded.is_squeezed
        assert decoded.get_filtrations()[-1].tolist() == [2.0, 2.0]
    """
    grid = self.filtration_grid if grid is None else grid
    grid = sanitize_grid(grid, numpyfy=True)
    indexed = self._grade_encoding == "indexed"
    if self.is_kcritical:
        indptr, codes = self.get_filtrations(packed=True)
        values = _grid_values(codes, grid, indexed, inf_overflow=inf_overflow)
        new_filtrations = np.split(values, indptr[1:-1])
    else:
        new_filtrations = _grid_values(
            self.get_filtrations(), grid, indexed, inf_overflow=inf_overflow
        )

    real_dtype = grid[0].dtype.type
    if not np.dtype(real_dtype) in {np.dtype(dtype) for dtype in available_dtype}:
        # float64 and int32 are always enabled. The checked native constructor converts the evaluated grades into
        # them, and rejects values it cannot represent exactly.
        real_dtype = np.float64 if np.issubdtype(real_dtype, np.floating) else np.int32

    new_slicer = get_matrix_slicer(
        self.is_vine,
        self.is_kcritical,
        real_dtype,
        self.col_type,
        self.pers_backend,
        self.filtration_container,
    )(
        self.get_boundaries(),
        self.get_dimensions(),
        new_filtrations,
    )
    new_slicer._generator_basis = self._generator_basis
    new_slicer._mark_pres(self.pres_degree)
    new_slicer._mark_minpres(self.minpres_degree, is_minres=self.is_minres)
    return new_slicer


def to_simplextree(s: Slicer_type, max_dim: int = -1):
    """Copy the validated simplicial prefix to a simplex tree.

    The prefix retained by ``max_dim`` must have nonnegative, nondecreasing
    dimensions, unique simplices, empty vertex boundaries, and complete
    distinct facet boundaries referencing earlier generators. Invalid
    retained inputs raise ``ValueError``; higher dimensions are not validated.
    Source dtype, filtration container, criticality, and grade values are
    preserved without repairing nonmonotone grades.
    """
    from multipers.simplex_tree_multi import SimplexTreeMulti

    return SimplexTreeMulti(
        s,
        num_parameters=s.num_parameters,
        dtype=s.dtype,
        kcritical=s.is_kcritical,
        ftype=s.filtration_container,
        max_dim=max_dim,
    )


def _is_slicer(input) -> bool:
    return isinstance(input, Slicer_type)


def is_slicer(input, allow_minpres=True) -> bool:
    if _is_slicer(input):
        return True
    if allow_minpres and (isinstance(input, list) or isinstance(input, tuple)):
        return len(input) > 0 and all(_is_slicer(s) and s.is_minpres for s in input)
    return False


def _signed_measure_from_slicer(slicer: Slicer_type, shift: int = 0):
    if slicer.is_kcritical:
        raise NotImplementedError("Not implemented for k-critical filtrations yet.")
    dims = np.asarray(slicer.get_dimensions(), dtype=np.int32)
    weights = 1 - 2 * (((dims & 1) ^ (shift & 1)) & 1)
    return [
        (
            np.asarray(slicer.get_filtrations(view=False)),
            weights.astype(np.int32, copy=False),
        )
    ]


def _signed_measure_from_scc(minimal_presentation):
    if len(minimal_presentation) == 0:
        return [(np.empty((0, 0)), np.empty((0,), dtype=np.float64))]
    pts_per_block = [block[0] for block in minimal_presentation]
    block_sizes = [len(block_pts) for block_pts in pts_per_block]
    pts = np.concatenate(pts_per_block)
    weights = np.empty(sum(block_sizes), dtype=np.float64)
    offset = 0
    for i, block_size in enumerate(block_sizes):
        weights[offset : offset + block_size] = 1.0 if (i & 1) == 0 else -1.0
        offset += block_size
    return [(pts, weights)]


def get_matrix_slicer(
    is_vineyard, is_k_critical, dtype, col, pers_backend, filtration_container
):
    # The native lookup normalizes dtype, applies the Matrix and Clement default column to col=None and ignores col
    # for Graph and GudhiCohomology.
    try:
        config = _nb._slicer_config(
            is_vineyard,
            is_k_critical,
            dtype,
            col,
            str(pers_backend),
            str(filtration_container),
        )
        return partial(Slicer_type, **config)
    except ValueError as exc:
        raise ValueError(
            f"Unimplemented combo for {pers_backend} : {is_vineyard=}, {is_k_critical=}, {dtype=}, {col=}, {filtration_container=}"
        ) from exc


from multipers._slicer_algorithms import _hilbert_signed_measure, _rank_from_slicer  # noqa: E402


def _constructor_to_cpu(value):
    if np.isscalar(value):
        return value
    is_sequence = isinstance(value, (list, tuple))
    if not is_sequence:
        if npapi.is_tensor(value) or _looks_like_torch(value) or _looks_like_jax(value):
            api = api_from_tensor(value, strict=True)
            return api.to_device(value, "cpu")

    prepared = None if is_sequence else []
    # Keep each original child alive through normalization and the next lookup.
    for index, child in enumerate(value):
        cpu_child = _constructor_to_cpu(child)
        if prepared is None and cpu_child is not child:
            prepared = (
                list(value[:index]) if isinstance(value, tuple) else value[:index]
            )
        if prepared is not None:
            prepared.append(cpu_child)
    if prepared is None:
        return value
    return tuple(prepared) if isinstance(value, tuple) else prepared


def _install_python_api():
    def with_cpu_inputs(native_init):
        numerical_names = (
            "generator_maps",
            "generator_dimensions",
            "filtration_values",
        )

        def __init__(self, *args, **kwargs):
            numerical_args = len(args) > 1 and not isinstance(
                args[0], (str, os.PathLike)
            )
            if numerical_args or any(name in kwargs for name in numerical_names):
                args = tuple(_constructor_to_cpu(value) for value in args)
                kwargs = {
                    name: _constructor_to_cpu(value)
                    if name in numerical_names
                    else value
                    for name, value in kwargs.items()
                }
            native_init(self, *args, **kwargs)

        return __init__

    def with_cpu_grid(native_coarsen):
        def coarsen_on_grid(self, grid, /, *args, **kwargs):
            grid = _grid_axes(grid)
            if len(grid) < self.num_parameters:
                raise ValueError("Grid has fewer axes than filtration parameters.")
            return native_coarsen(self, grid, *args, **kwargs)

        return coarsen_on_grid

    cls = Slicer_type
    cls.__init__ = with_cpu_inputs(cls.__init__)
    cls.coarsen_on_grid_inplace = with_cpu_grid(cls.coarsen_on_grid_inplace)
    if hasattr(cls, "coarsen_on_grid_copy"):
        cls.coarsen_on_grid_copy = with_cpu_grid(cls.coarsen_on_grid_copy)
    cls.__repr__ = _repr
    cls.astype = _astype
    cls.get_filtrations = _get_filtrations
    cls.compute_persistence = _compute_persistence
    cls.persistence_on_line = _persistence_on_line
    cls.persistence_on_lines = _persistence_on_lines
    cls.filtration_bounds = _filtration_bounds
    cls.get_filtration_grid = _get_filtration_grid
    cls.normalize_filtrations = _normalize_filtrations
    cls.grid_squeeze = _grid_squeeze
    cls._clean_filtration_grid = _clean_filtration_grid
    cls.minpres = _minpres
    cls.to_scc = _to_scc
    cls.unsqueeze = _unsqueeze
    cls.is_squeezed = property(_has_filtration_grid)
    cls.info = property(_info)
    cls.make_filtration_non_decreasing = cls._make_filtration_non_decreasing_raw
    cls._simplify_filtration = cls._simplify_filtration_raw
    cls.push_to_line = cls._push_to_line_raw = _push_to_line
    cls.get_barcode = _get_barcode


_install_python_api()

__all__ = [
    "Slicer_type",
    "available_columns",
    "available_dtype",
    "available_pers_backend",
    "available_filtration_container",
    "to_simplextree",
    "_is_slicer",
    "is_slicer",
    "_signed_measure_from_slicer",
    "_signed_measure_from_scc",
    "get_matrix_slicer",
    "_hilbert_signed_measure",
    "_rank_from_slicer",
]
