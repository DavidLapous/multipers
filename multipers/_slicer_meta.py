import os
from typing import Optional

import numpy as np

import multipers.slicer as mps
from multipers.simplex_tree_multi import is_simplextree_multi
from multipers.slicer import (
    _column_type,
    _filtration_container_type,
    _valid_dtype,
    _valid_pers_backend,
    is_slicer,
)


def _default_pers_backend(vineyard: bool) -> str:
    return "Matrix" if vineyard else "GudhiCohomology"


def Slicer(
    st=None,
    vineyard: Optional[bool] = None,
    reduce: bool = False,
    reduce_backend: Optional[str] = None,
    dtype: Optional[_valid_dtype] = None,
    kcritical: Optional[bool] = None,
    column_type: Optional[_column_type] = None,
    backend: Optional[_valid_pers_backend] = None,
    filtration_container: Optional[str] = None,
    max_dim: Optional[int] = None,
    return_type_only: bool = False,
    _shift_dimension: int = 0,
) -> mps.Slicer_type:
    """
    Given a simplextree, slicer, or SCC file path,
    returns a structure that can compute persistence on line (or more)
    slices, eventually vineyard update, etc.

    This can be used to compute interval-decomposable module approximations
    or signed measures, using, e.g.

    - ``multipers.module_approximation(this, *args)``
    - ``multipers.signed_measure(this, *args)``

    Parameters
    ----------
    st
        SimplexTreeMulti, slicer, or path to an SCC file.
    backend
        slicer backend, e.g, "matrix", "clement", "graph"
    column_type
        Matrix and Clement column type, e.g. "unordered_set" (the default) or "vector".
        Graph and GudhiCohomology have no column: they ignore it, including one
        inherited from a slicer input, and report ``col_type=None``.
    vineyard
        vineyard capable (may slow down computations if true)
    return_type_only
        return a configured constructor for the native Slicer.
        Its numeric array inputs are prepared on CPU through the array API before
        native conversion. Accelerator inputs are copied without moving or
        mutating the originals. Boundary maps still require integer sequences.
        Stored filtration grids retain their backend, device, and autodiff.
        Grid coarsening raises ``ValueError`` if there are fewer axes than parameters.

    Returns
    -------
    Slicer_type
        The corresponding slicer.

    Notes
    -----
    .. rubric:: Configured construction and scalar persistence

    The configured constructor accepts dense boundary lists, dimensions, and
    grades: ``(generator_maps, generator_dimensions, filtration_values)``.
    A k-critical configuration takes one grade matrix per generator.
    An empty native filtration container infers zero parameters; its Python grid
    or an explicit experimental-import parameter count supplies empty schema.

    ``initialize_persistence_computation(one_filtration=values)`` initializes
    one scalar slice, and ``update_persistence_computation(one_filtration=values)``
    replaces it after initialization. Both accept a keyword-only CPU array with
    one value per generator. Omitting it uses the slice selected by
    ``push_to_line``. Vineyard updates preserve barcode slots; non-vineyard
    updates rebuild persistence.

    Matrix-vineyard configurations provide ``get_representative_cycle(barcode_index)``
    and ``get_representative_cycle_ids(barcode_indices)``. Indices refer to the
    dimension-major flattened barcode and support Python negative indexing.
    Grouped requests preserve their order and duplicates and return owned,
    sorted stable cell-ID arrays. ``update=True`` refreshes only the requested
    representative caches. Retained generator bases are expanded over F2 by
    default; ``expand_generator_basis=False`` returns presentation-generator
    IDs. The singular API also accepts ``format="boundaries"`` instead of the
    default ``format="cell_ids"``. Basis-preserving grade changes are allowed,
    but generator reordering or other unsupported basis transforms raise
    ``ValueError``. Graph configurations do not support representative cycles.

    .. rubric:: Graph persistence

    Graph persistence requires a graph-shaped complex: generators of the lowest
    dimension ``d`` have empty boundaries, and every other generator has
    dimension ``d + 1`` and either an empty boundary or two distinct earlier
    generators of dimension ``d``. Other complexes raise ``ValueError`` when
    persistence is computed. Empty and cycle-closing relations give essential
    bars in degree ``d + 1``.
    """
    if reduce:
        from warnings import warn

        warn(
            "Deprecated argument `reduce`. just reduce it afterwards.",
            DeprecationWarning,
        )
    if max_dim is not None:
        raise DeprecationWarning("deprecated parameter.")
    if is_slicer(st, allow_minpres=False) or is_simplextree_multi(st):
        dtype = st.dtype if dtype is None else dtype
        is_kcritical = st.is_kcritical if kcritical is None else kcritical
        filtration_container = (
            st.filtration_container
            if filtration_container is None
            else filtration_container
        )
    else:
        dtype = np.float64 if dtype is None else dtype
        is_kcritical = False if kcritical is None else kcritical
        filtration_container = (
            "contiguous" if filtration_container is None else filtration_container
        )
    if is_slicer(st, allow_minpres=False):
        requested_vineyard = st.is_vine if vineyard is None else vineyard
        vineyard = requested_vineyard
        column_type = st.col_type if column_type is None else column_type
        if backend is None:
            backend = (
                st.pers_backend
                if requested_vineyard == st.is_vine
                else _default_pers_backend(requested_vineyard)
            )
    else:
        vineyard = False if vineyard is None else vineyard
        backend = _default_pers_backend(vineyard) if backend is None else backend

    _Slicer = mps.get_matrix_slicer(
        is_vineyard=vineyard,
        is_k_critical=is_kcritical,
        dtype=dtype,
        col=column_type,
        pers_backend=backend,
        filtration_container=filtration_container,
    )
    if return_type_only:
        return _Slicer

    if st is None:
        return _Slicer()
    elif mps.is_slicer(st):
        slicer = _Slicer(st)
    elif isinstance(st, str) or isinstance(st, os.PathLike):
        slicer = _Slicer(os.fspath(st), _shift_dimension)
    elif is_simplextree_multi(st):
        slicer = _Slicer(st)
    elif isinstance(backend, str) and backend.lower() == "graph":
        raise ValueError(
            """
Graph is simplicial, incompatible with minpres.
You can try using `multipers.slicer.to_simplextree`."""
        )
    else:
        raise TypeError(
            "Slicer construction from Python SCC/block iterables has been removed. "
            "Construct from a SimplexTreeMulti, an existing slicer, an SCC file path, "
            "or explicit (generator_maps, generator_dimensions, filtration_values) data."
        )
    if reduce:
        from multipers.ops import minimal_presentation

        slicer = minimal_presentation(
            slicer,
            backend=reduce_backend,
            slicer_backend=backend,
            vineyard=vineyard,
        )
    return slicer
