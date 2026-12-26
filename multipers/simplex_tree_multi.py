from __future__ import annotations

from copy import deepcopy
from functools import reduce
from operator import or_
from typing import Any, Iterable, Literal, Optional, Sequence
from warnings import warn

import gudhi as gd
import numpy as np
from gudhi.simplex_tree import SimplexTree as _GudhiSimplexTree
from tqdm import tqdm

from multipers import _simplex_tree_multi_nanobind as _nb
from multipers.array_api import api_from_tensor
from multipers.grids import Lstrategies, compute_grid, sanitize_grid
from multipers.point_measure import sparsify
import multipers.logs as _mp_logs


_available_strategies = Lstrategies

available_simplextrees = tuple(_nb.available_simplextrees)
for _cls in available_simplextrees:
    globals()[_cls.__name__] = _cls

available_dtype = {cls().dtype for cls in available_simplextrees}
SimplexTreeMulti_type = reduce(or_, available_simplextrees) if available_simplextrees else Any


def _t_minus_inf(dtype):
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.floating):
        return dtype.type(-np.inf)
    return np.iinfo(dtype).min


def _reconstruct_gudhi_simplextree(state):
    np_state = _gudhi_state_array(state)
    simplex_tree = _GudhiSimplexTree.__new__(_GudhiSimplexTree)
    simplex_tree.__setstate__(np_state)
    return simplex_tree


def _gudhi_state_array(state):
    if isinstance(state, (bytes, bytearray, memoryview)):
        return np.frombuffer(state, dtype=np.int8)
    return np.ascontiguousarray(state, dtype=np.int8).reshape(-1)


def _normalize_filtration_value(self, filtration, *, copy=False):
    if not self.is_kcritical:
        arr = np.asarray(filtration, dtype=self.dtype)
        return np.array(arr, copy=True) if copy else arr
    rows = [np.asarray(row, dtype=self.dtype) for row in filtration]
    rows = [row for row in rows if not np.isinf(row).all()]
    if self.filtration_container != "Flat":
        rows.sort(key=lambda row: tuple(row.tolist()))
    return [np.array(row, copy=True) for row in rows] if copy else rows


def _get_class(dtype, kcritical=False, ftype="Contiguous"):
    try:
        return _nb._get_simplextree_class(np.dtype(dtype).type, kcritical, str(ftype))
    except TypeError as exc:
        raise TypeError(
            f"No SimplexTreeMulti implementation for dtype={np.dtype(dtype)}, kcritical={kcritical}, ftype={ftype}."
        ) from exc


def is_simplextree_multi(input) -> bool:
    if input is None:
        return False
    return _nb.is_simplextree_multi(input)


def SimplexTreeMulti(
    input=None,
    num_parameters: int = -1,
    dtype: type = np.float64,
    kcritical: bool = False,
    ftype="Contiguous",
    default_values=None,
    max_dim: int = -1,
    return_type_only: bool = False,
    **kwargs,
) -> SimplexTreeMulti_type:
    """Construct a multiparameter simplex tree.

    For a Slicer input, the prefix retained by ``max_dim`` must form a complete
    simplicial complex with unique simplices in nonnegative, nondecreasing
    dimension order. Vertices must have empty boundaries; each nonvertex must
    list all distinct codimension-one faces as earlier indices. This is a
    precondition: only the checks needed for a safe traversal of this prefix
    are run (dimension order, a nonempty boundary for nonvertices, faces that
    precede their cell), and they raise ``ValueError``. Other nonsimplicial
    inputs are not detected.
    Grade values are copied after target-type conversion without repairing
    nonmonotone filtrations; target storage may expose implicit empty slots.
    """
    cls = _get_class(dtype, kcritical, ftype)
    if return_type_only:
        return cls

    if input is None:
        return cls(2 if num_parameters <= 0 else num_parameters)

    if is_simplextree_multi(input):
        return cls(
            input,
            (
                -1
                if (num_parameters <= 0 or num_parameters == input.num_parameters)
                else num_parameters
            ),
        )

    from multipers.slicer import is_slicer

    if is_slicer(input, allow_minpres=False):
        out = cls(
            input,
            max_dim=max_dim,
            num_parameters=(
                -1
                if (num_parameters <= 0 or num_parameters == input.num_parameters)
                else num_parameters
            ),
        )
        if out.num_parameters == input.num_parameters:
            out.filtration_grid = input.filtration_grid
        return out

    if isinstance(input, gd.SimplexTree):
        if num_parameters <= 0:
            num_parameters = 1
        if default_values is None:
            default_values = np.asarray([_t_minus_inf(dtype)] * num_parameters, dtype=dtype)
            default_values[0] = dtype(0)
        else:
            default_values = np.asarray(default_values, dtype=dtype)
            if default_values.ndim == 0:
                default_values = np.asarray([default_values], dtype=dtype)
            if len(default_values) > num_parameters:
                default_values = default_values[:num_parameters]
            elif len(default_values) < num_parameters:
                padding = np.full(
                    num_parameters - len(default_values),
                    _t_minus_inf(dtype),
                    dtype=dtype,
                )
                default_values = np.concatenate((padding, default_values))

        out = cls()
        out._from_gudhi_state(input.__getstate__(), 0, num_parameters, default_values)
        return out

    raise TypeError(
        "`input` requires to be of type `SimplexTree`, `SimplexTreeMulti`, `Slicer`, or `None`."
    )


def _setstate(self, state):
    # Accepts the current (grid, bytes) state and the pre-#68 (uint8 bytes, grid) / bare-bytes states.
    if not (isinstance(state, tuple) and len(state) == 2):
        state = (None, state)
    self._deserialize_state(state)


def _reconstruct_from_pickle(cls, state):
    obj = cls()
    obj._deserialize_state(state)
    return obj


def _reduce(self):
    return (_reconstruct_from_pickle, (type(self), self.__getstate__()))


def _reduce_ex(self, protocol):
    return _reduce(self)


def _repr(self):
    return f"SimplexTreeMulti[dtype={np.dtype(self.dtype).name},num_param={self.num_parameters},kcritical={self.is_kcritical},is_squeezed={self.is_squeezed},max_dim={self.dimension}]"


def _len(self):
    return self.num_simplices


def _copy(self):
    return type(self)(self)


def _deepcopy(self, memo=None):
    return self.copy()


def _filtration(self, simplex):
    return self[simplex]


def _getitem(self, simplex):
    s = np.asarray(simplex, dtype=np.intc)
    if s.ndim != 1:
        raise ValueError("simplex has to be a 1D array.")
    return _normalize_filtration_value(self, self._get_filtration(s), copy=False)


def _astype(self, dtype=None, kcritical=None, ftype=None, filtration_container=None):
    dtype = self.dtype if dtype is None else dtype
    kcritical = self.is_kcritical if kcritical is None else kcritical
    if filtration_container is not None and ftype is not None:
        if str(filtration_container).lower() != str(ftype).lower():
            raise ValueError("Got conflicting `ftype` and `filtration_container` arguments.")
    if filtration_container is not None:
        ftype = filtration_container
    ftype = self.filtration_container if ftype is None else ftype

    cls = _get_class(dtype, kcritical, ftype)
    if cls is type(self):
        return self

    return cls(self)


def _insert_simplex(self, simplex, filtration=None):
    s = np.asarray(simplex, dtype=np.intc)
    if s.ndim != 1:
        raise ValueError("simplex has to be a 1D array.")
    return _insert_raw[type(self)](self, s, filtration)


def _insert_batch(self, vertex_array, filtrations=None):
    simplices = np.asarray(vertex_array, dtype=np.intc)
    if simplices.ndim != 2:
        raise ValueError("vertex_array has to be a 2D array.")
    vertices = np.unique(simplices)
    return _insert_batch_raw[type(self)](self, vertices, simplices, filtrations)


def _assign_filtration(self, simplex, filtration):
    filtration = np.asarray(filtration, dtype=self.dtype)
    if self.is_kcritical and filtration.ndim == 1:
        filtration = filtration[None, :]
    self._assign_filtration(np.asarray(simplex, dtype=np.intc), filtration)
    return self


def _assign_filtration_batch(self, vertex_array, filtrations=None):
    simplices = np.asarray(vertex_array, dtype=np.intc)
    if simplices.ndim != 2:
        raise ValueError("vertex_array has to be a 2D array.")
    return self._assign_filtration_batch(simplices, filtrations)


def _flagify(self, dim=2):
    minus_inf = np.asarray([_t_minus_inf(self.dtype)] * self.num_parameters, dtype=self.dtype)
    for simplex, filtration in list(self.get_simplices()):
        if len(simplex) - 1 >= dim:
            self._assign_filtration(simplex, minus_inf)
    self.make_filtration_non_decreasing()
    return self


def _num_vertices_prop(self):
    return _num_vertices_raw[type(self)](self)


def _num_simplices_prop(self):
    return _num_simplices_raw[type(self)](self)


def _dimension_prop(self):
    return _dimension_raw[type(self)](self)


def _contains(self, simplex):
    if len(simplex) == 0:
        return False
    if isinstance(simplex[0], Iterable):
        s, f = simplex
        if not _find_simplex_raw[type(self)](self, np.asarray(s, dtype=np.int32)):
            return False
        return np.all(np.asarray(f) >= np.asarray(self[s]))
    return _find_simplex_raw[type(self)](self, np.asarray(simplex, dtype=np.int32))


def _remove_maximal_simplex(self, simplex):
    _remove_maximal_simplex_raw[type(self)](self, np.asarray(simplex, dtype=np.int32))
    return self


def _prune_above_dimension(self, dimension):
    return _prune_above_dimension_raw[type(self)](self, int(dimension))


def _expansion(self, max_dim):
    _expansion_raw[type(self)](self, int(max_dim))
    return self


def _make_filtration_non_decreasing(self):
    return _make_filtration_non_decreasing_raw[type(self)](self)


def _get_simplices_of_dimension(self, dim):
    return _get_simplices_of_dimension_raw[type(self)](self, dim)


def _to_scc_file(
    self,
    path,
    degree=-1,
    rivet_compatible=False,
    ignore_last_generators=False,
    strip_comments=False,
    reverse=False,
):
    from multipers._slicer_meta import Slicer as _Slicer

    slicer = _Slicer(
        self,
        dtype=self.dtype,
        kcritical=self.is_kcritical,
        filtration_container=self.filtration_container,
    )
    slicer.to_scc(
        path=path,
        degree=degree,
        rivet_compatible=rivet_compatible,
        ignore_last_generators=ignore_last_generators,
        strip_comments=strip_comments,
        reverse=reverse,
        unsqueeze=False,
    )


def _get_filtration_values(self, degrees=(-1,), inf_to_nan=False, return_raw=False):
    degrees = np.asarray(degrees, dtype=np.intc)
    degrees = np.unique(degrees)
    out = _get_filtration_values_raw[type(self)](self, degrees)
    filtrations_values = [np.asarray(filtration) for filtration in out]
    if inf_to_nan and filtrations_values and np.dtype(filtrations_values[0].dtype).kind == "f":
        for filtration in filtrations_values:
            filtration[filtration == np.inf] = np.nan
            filtration[filtration == -np.inf] = np.nan
    return filtrations_values


def _clean_filtration_grid(self, api=None):
    if not self.is_squeezed:
        raise ValueError("No grid to clean.")
    return self._clean_filtration_grid_raw()


def _simplify_filtration(self):
    return self._simplify_filtration_raw()


def _get_filtration_grid(
    self,
    resolution=None,
    degrees=None,
    drop_quantiles=0,
    grid_strategy="exact",
    threshold_min=None,
    threshold_max=None,
):
    degrees = (-1,) if degrees is None else degrees
    degrees = np.asarray(degrees, dtype=np.intc)
    degrees = np.unique(degrees)
    filtrations_values = np.concatenate(
        self._get_filtration_values(degrees, inf_to_nan=True), axis=1
    )
    filtrations_values = [np.unique(filtration) for filtration in filtrations_values]
    filtrations_values = [
        filtration[:-1] if len(filtration) and np.isnan(filtration[-1]) else filtration
        for filtration in filtrations_values
    ]
    return compute_grid(
        filtrations_values,
        resolution=resolution,
        strategy=grid_strategy,
        drop_quantiles=drop_quantiles,
        threshold_min=threshold_min,
        threshold_max=threshold_max,
    )


def _grid_squeeze(
    self,
    filtration_grid=None,
    coordinate_values=True,
    strategy="exact",
    resolution=None,
    coordinates=False,
    grid_strategy=None,
    inplace=False,
    threshold_min=None,
    threshold_max=None,
    **filtration_grid_kwargs,
):
    if grid_strategy is not None:
        warn("`grid_strategy` is deprecated, use `strategy` instead.", DeprecationWarning)
        strategy = grid_strategy
    if self.is_squeezed:
        _mp_logs.warn_copy("Squeezing an already squeezed slicer.")
        temp = self.unsqueeze()
        subgrid = compute_grid(
            self.filtration_grid,
            strategy=strategy,
            resolution=resolution,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
        )
        return temp.grid_squeeze(
            sanitize_grid(subgrid, numpyfy=True),
            coordinates=coordinates,
            inplace=inplace,
        )
    if filtration_grid is None:
        filtration_grid = self.get_filtration_grid(
            grid_strategy=strategy,
            resolution=resolution,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
            **filtration_grid_kwargs,
        )
    else:
        filtration_grid = sanitize_grid(filtration_grid)
        if len(filtration_grid) != self.num_parameters:
            raise ValueError(
                f"Invalid grid to squeeze onto. Got {len(filtration_grid)=} != {self.num_parameters=}."
            )
    api = api_from_tensor(filtration_grid[0])
    c_filtration_grid = tuple(api.asnumpy(f).astype(np.float64) for f in filtration_grid)
    if coordinate_values and inplace:
        self.filtration_grid = filtration_grid
    if inplace or not coordinate_values:
        _squeeze_inplace_raw[type(self)](self, c_filtration_grid, coordinate_values)
        return self
    out = self.copy()
    _squeeze_inplace_raw[type(out)](out, c_filtration_grid, True)
    out.filtration_grid = filtration_grid
    return out


def _unsqueeze(self, grid=None):
    grid = self.filtration_grid if grid is None else grid
    cgrid = sanitize_grid(grid, numpyfy=True)
    new_st = _unsqueeze_to_raw[type(self)](self, cgrid)
    return new_st


def _is_squeezed(self):
    return (
        self.num_vertices > 0
        and self.filtration_grid is not None
        and len(self.filtration_grid) > 0
        and len(self.filtration_grid[0]) > 0
    )


def _filtration_bounds(self, degrees=None, q=0, split_dimension=False):
    try:
        a, b = q
    except Exception:
        a, b = q, q
    degrees = range(self.dimension + 1) if degrees is None else degrees
    degrees = np.asarray(degrees, dtype=np.intc)
    degrees = np.unique(degrees)
    filtrations_values = self._get_filtration_values(degrees, inf_to_nan=True)
    boxes = np.array(
        [np.nanquantile(filtration, [a, 1 - b], axis=1) for filtration in filtrations_values],
        dtype=float,
    )
    if split_dimension:
        return boxes
    return np.asarray([np.nanmin(boxes, axis=(0, 1)), np.nanmax(boxes, axis=(0, 1))])


def _normalize_filtrations(self, box=None):
    from multipers.grids import (
        _grid_normalization_box,
        _normalization_box,
        _normalize_grid,
    )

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


def _fill_lowerstar(self, F, parameter):
    _fill_lowerstar_raw[type(self)](self, np.asarray(F, dtype=self.dtype), parameter)
    return self


def _fill_distance_matrix(self, distance_matrix, parameter, node_value=0):
    assert parameter < self.num_parameters
    _fill_distance_matrix_raw[type(self)](
        self, np.asarray(distance_matrix, dtype=self.dtype), parameter, node_value
    )
    return self


def _project_on_line(self, parameter=0, basepoint=None, direction=None):
    assert parameter < self.num_parameters
    if basepoint is None:
        basepoint = np.array([np.inf] * self.num_parameters)
        basepoint[parameter] = 0
    if direction is None:
        direction = np.array([0] * self.num_parameters)
        direction[parameter] = 1
    serialized = _to_std_state_raw[type(self)](
        self,
        np.asarray(basepoint, dtype=np.double),
        np.asarray(direction, dtype=np.double),
        int(parameter),
    )
    return _reconstruct_gudhi_simplextree(serialized)


def _linear_projections(self, linear_forms: np.ndarray):
    """Project onto each linear form; returns one 1-parameter gudhi ``SimplexTree`` per form."""
    linear_forms = np.asarray(linear_forms, dtype=np.float64)
    if linear_forms.size == 0:
        return []
    assert linear_forms.shape[1] == self.num_parameters
    return [
        _reconstruct_gudhi_simplextree(
            _to_std_linear_projection_state_raw[type(self)](self, np.ascontiguousarray(linear_form))
        )
        for linear_form in linear_forms
    ]


def _eq(self, other):
    return _eq_raw[type(self)](self, other)


def _euler_characteristic(self, dtype=None):
    dtype = self.dtype if dtype is None else dtype
    out = {}
    for simplex, filtration in self.get_simplices():
        key = tuple(np.asarray(filtration).reshape(-1))
        dim = (len(simplex) - 1) % 2
        out[key] = out.get(key, 0) + (-1) ** dim
    new_pts = np.fromiter(
        out.keys(), dtype=np.dtype((dtype, self.num_parameters)), count=len(out)
    )
    new_weights = np.fromiter(out.values(), dtype=np.int32, count=len(out))
    idx = np.nonzero(new_weights)
    return new_pts[idx], new_weights[idx]


def _pts_to_indices(self, pts, simplices_dimensions):
    pts = np.asarray(pts, dtype=self.dtype)
    found_indices, not_found_indices = _pts_to_indices_raw[type(self)](
        self, pts, np.asarray(simplices_dimensions, dtype=np.int32)
    )
    found_indices = np.asarray(found_indices, dtype=np.int32)
    not_found_indices = np.asarray(not_found_indices, dtype=np.int32)
    if found_indices.size == 0:
        found_indices = np.empty((0, self.num_parameters), dtype=np.int32)
    if not_found_indices.size == 0:
        not_found_indices = np.empty((0, 2), dtype=np.int32)
    return found_indices, not_found_indices


def _get_edge_list(self):
    return _get_edge_list_raw[type(self)](self)


def _collapse_edges(
    self,
    num=1,
    max_dimension=0,
    progress=False,
    strong=True,
    full=False,
    ignore_warning=False,
    auto_clean=True,
):
    """Remove filtration-dominated edges in place, and return ``self``.

    The flag complexes of the graphs before and after have the same persistent
    homology at every finite grade, for any number of parameters and of critical
    grades. Simplices of dimension > 1 are ignored, and replaced by the flag
    expansion of the remaining graph up to ``max_dimension`` (the current
    dimension if <= 0). The vertices and the remaining edges keep their
    filtration values as they are stored.

    At most ``num`` passes over the edges are done. ``strong`` passes only
    remove the edges dominated by the same vertex at every grade, which is
    faster. ``full`` allows 100 passes, and continues with ordinary ones once a
    strong pass removes nothing. ``num=-1`` means 100 passes, and ``num=-2``
    means ``full``. Unused grid values are removed if ``auto_clean``.

    Vertices have to be alive whenever one of their edges is. An edge whose
    critical grades all have a ``+inf`` coordinate (the maximal value of an
    integer dtype) is never alive, and is always removed.

    If the tree is squeezed, its coordinates are ordinary grades. This includes
    the index of an infinite grid value, and ``len(axis)``, which
    :meth:`grid_squeeze` gives to every value, finite or not, that is greater
    than the whole axis. Such an edge is only removed if it is dominated.

    The filtration values are read in place, without the GIL. The tree must not
    be modified by another thread during the call.

    References
    ----------
    Alonso, Á. J., Kerber, M., and Pritam, S. (2023). Filtration-Domination in
    Bifiltered Graphs. ALENEX, pp. 27–38.
    https://doi.org/10.1137/1.9781611977561.ch3
    The native implementation extends their approach to arbitrary numbers of
    parameters and critical grades.
    """
    if num == 0 and not full:
        return self
    if num == -1:
        num = 100
        full = False
    elif num == -2 or full:
        num = 100
        full = True
    if self.dimension > 1 and not ignore_warning:
        warn("This method ignores simplices of dimension > 1 !")
    max_dimension = self.dimension if max_dimension <= 0 else max_dimension
    with tqdm(total=num, desc="Removing edges", disable=not progress) as bar:
        self._collapse_edges_raw(
            num,
            bool(strong),
            bool(full),
            max_dimension,
            bar.update if progress else None,
        )
    if self.is_squeezed and auto_clean:
        self._clean_filtration_grid()
    return self


_num_vertices_raw = {}
_num_simplices_raw = {}
_dimension_raw = {}
_find_simplex_raw = {}
_remove_maximal_simplex_raw = {}
_prune_above_dimension_raw = {}
_expansion_raw = {}
_make_filtration_non_decreasing_raw = {}
_get_simplices_of_dimension_raw = {}
_get_filtration_values_raw = {}
_squeeze_inplace_raw = {}
_unsqueeze_to_raw = {}
_fill_lowerstar_raw = {}
_fill_distance_matrix_raw = {}
_to_std_state_raw = {}
_to_std_linear_projection_state_raw = {}
_eq_raw = {}
_pts_to_indices_raw = {}
_get_edge_list_raw = {}
_insert_batch_raw = {}
_insert_raw = {}


def _install_python_api():
    for cls in available_simplextrees:
        _num_vertices_raw[cls] = cls.num_vertices
        _num_simplices_raw[cls] = cls.num_simplices
        _dimension_raw[cls] = cls.dimension
        _find_simplex_raw[cls] = cls.find_simplex
        _remove_maximal_simplex_raw[cls] = cls.remove_maximal_simplex
        _prune_above_dimension_raw[cls] = cls.prune_above_dimension
        _expansion_raw[cls] = cls.expansion
        _make_filtration_non_decreasing_raw[cls] = cls.make_filtration_non_decreasing
        _get_simplices_of_dimension_raw[cls] = cls.get_simplices_of_dimension
        _get_filtration_values_raw[cls] = cls._get_filtration_values
        _squeeze_inplace_raw[cls] = cls._squeeze_inplace
        _unsqueeze_to_raw[cls] = cls._unsqueeze_to
        _fill_lowerstar_raw[cls] = cls._fill_lowerstar
        _fill_distance_matrix_raw[cls] = cls._fill_distance_matrix
        _to_std_state_raw[cls] = cls._get_to_std_state
        _to_std_linear_projection_state_raw[cls] = cls._get_to_std_linear_projection_state
        _eq_raw[cls] = cls.__eq__
        _pts_to_indices_raw[cls] = cls.pts_to_indices
        _get_edge_list_raw[cls] = cls.get_edge_list
        _insert_batch_raw[cls] = cls._insert_batch
        _insert_raw[cls] = cls._insert

        cls.__repr__ = _repr
        cls.__setstate__ = _setstate
        cls.__reduce__ = _reduce
        cls.__reduce_ex__ = _reduce_ex
        cls.__len__ = _len
        cls.__deepcopy__ = _deepcopy
        cls.copy = _copy
        cls.filtration = _filtration
        cls.__getitem__ = _getitem
        cls.astype = _astype
        cls.insert = _insert_simplex
        cls.assign_filtration = _assign_filtration
        cls.assign_filtration_batch = _assign_filtration_batch
        cls.insert_batch = _insert_batch
        cls.flagify = _flagify
        cls.__contains__ = _contains
        cls.remove_maximal_simplex = _remove_maximal_simplex
        cls.prune_above_dimension = _prune_above_dimension
        cls.expansion = _expansion
        cls.make_filtration_non_decreasing = _make_filtration_non_decreasing
        cls.get_simplices_of_dimension = _get_simplices_of_dimension
        cls.to_scc = _to_scc_file
        cls._get_filtration_values = _get_filtration_values
        cls._clean_filtration_grid = _clean_filtration_grid
        cls._simplify_filtration = _simplify_filtration
        cls.get_filtration_grid = _get_filtration_grid
        cls.grid_squeeze = _grid_squeeze
        cls.unsqueeze = _unsqueeze
        cls.filtration_bounds = _filtration_bounds
        cls.normalize_filtrations = _normalize_filtrations
        cls.fill_lowerstar = _fill_lowerstar
        cls.fill_distance_matrix = _fill_distance_matrix
        cls.project_on_line = _project_on_line
        cls.linear_projections = _linear_projections
        cls.__eq__ = _eq
        cls.euler_characteristic = _euler_characteristic
        cls.pts_to_indices = _pts_to_indices
        cls.get_edge_list = _get_edge_list
        cls.collapse_edges = _collapse_edges
        cls.num_vertices = property(_num_vertices_prop)
        cls.num_simplices = property(_num_simplices_prop)
        cls.dimension = property(_dimension_prop)
        cls.is_squeezed = property(_is_squeezed)


_install_python_api()

from multipers._simplextree_algorithms import _euler_signed_measure  # noqa: E402

__all__ = [
    *(cls.__name__ for cls in available_simplextrees),
    "available_simplextrees",
    "available_dtype",
    "SimplexTreeMulti_type",
    "SimplexTreeMulti",
    "is_simplextree_multi",
    "_available_strategies",
    "_euler_signed_measure",
]
