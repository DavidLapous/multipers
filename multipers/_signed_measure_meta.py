from collections.abc import Iterable, Sequence
from typing import Optional, Union

import numpy as np
import time

from multipers.array_api import api_from_tensors, to_numpy
from multipers.grids import compute_grid, evaluate_in_grid, sms_in_grid
from multipers.point_measure import _zero_out_inside_sm, clean_sms
from multipers.simplex_tree_multi import (
    SimplexTreeMulti_type,
    _available_strategies,
    is_simplextree_multi,
)
from multipers.slicer import (
    Slicer_type,
    _grid_axes,
    _hilbert_signed_measure,
    _rank_from_slicer,
    _signed_measure_from_slicer,
    is_slicer,
)


def _same_grid_axis(left, right):
    if left is right:
        return True
    return np.array_equal(to_numpy(left), to_numpy(right))


def signed_measure(
    filtered_complex: Union[SimplexTreeMulti_type, Slicer_type],
    degree: Optional[int] = None,
    degrees: Sequence[int | None] = [],
    mass_default=None,
    grid_strategy: _available_strategies = "exact",
    invariant: Optional[str] = None,
    plot: bool = False,
    verbose: bool = False,
    n_jobs: int = -1,
    expand_collapse: bool = False,
    backend: Optional[str] = None,  # deprecated
    grid: Optional[Iterable] = None,
    coordinate_measure: bool = False,
    num_collapses: int = 0,  # TODO : deprecate
    clean: Optional[bool] = None,
    vineyard: bool = False,
    grid_conversion: Optional[Iterable] = None,
    ignore_infinite_filtration_values: bool = True,
    mobius: str = "auto",
    **infer_grid_kwargs,
) -> list[tuple[np.ndarray, np.ndarray]]:
    r"""
    Compute the Hilbert, Euler characteristic or rank signed measures of a filtered complex.

    The complex is evaluated on a grid, and the result has one
    ``(points, weights)`` pair per requested degree: a signed sum of Dirac
    masses whose points are grades and whose weights are integers.

    Parameters
    ----------
    filtered_complex
        A ``SimplexTreeMulti`` or a Slicer.
    degree, degrees
        Homological degrees to compute; ``degree`` is appended to ``degrees``.
        ``None`` (also the default when ``degrees`` is empty) selects the Euler
        characteristic, which is computed alone. If ``filtered_complex`` is a
        minimal-presentation Slicer and ``invariant`` is given, the degree
        defaults to its ``minpres_degree``, and another degree raises
        ``ValueError``.
    mass_default
        Either None, or 'auto' or 'inf', or array-like of floats.
        Where to put the default mass to get a zero-mass measure.
        For the Hilbert and Euler measures, this corresponds to zero-out the
        filtered complex outside of :math:`\{ x\in \mathbb R^n \mid x < m\}`,
        where :math:`m` is ``mass_default``: a grade at or past :math:`m` in
        some coordinate has no effect. With ``coordinate_measure``, the cutoff
        on each axis is the index of the first grid value at or past :math:`m`.
    invariant
        ``"hilbert"`` (or ``"hilbert_function"``), ``"rank"`` (or
        ``"rank_invariant"``, ``"rectangle"``), ``"hook"`` (the rank measure
        converted to a hook decomposition), or ``"euler"`` (or
        ``"euler_characteristic"``). If ``None``, Hilbert is used for integer
        degrees and Euler for ``None``.
    plot : bool
        plots the computed measures if true.
    n_jobs : int
        number of jobs. Defaults to #cpu.
    verbose : bool
        prints c++ logs.
    expand_collapse
        when computing Hilbert from a simplextree, expand the
        copied complex up to max(degrees) + 1 before conversion to a slicer.
    backend
        Deprecated: any value other than ``None`` raises ``ValueError``.
        Reduce the complex first, e.g. with
        :func:`multipers.ops.minimal_presentation`.
    grid
        Grid on which the measure is computed, one 1D axis per parameter. If
        ``filtered_complex`` is not squeezed, it is first coarsened onto this
        grid with its ``grid_squeeze`` method; a Slicer moves each grade to its
        nearest grid value. For an already squeezed Slicer, a grid that
        differs from the stored one is a replacement:
        the represented grades (stored indices decoded on the stored grid) are
        restricted to it, as if the module were evaluated at the new grid
        points. If the grid is a list of differentiable tensors (e.g. PyTorch),
        the output measure is differentiable with respect to it.
    grid_strategy
        If not squeezed yet, and no grid is given,
        the strategy to coarsen the grid; see ``strategy`` in :func:`multipers.grids.compute_grid`.
    coordinate_measure : bool
        If false (the default), points are decoded grades, i.e. grid values.
        If true, points are the integer grid indices of those grades.
    num_collapses : int
        Deprecated: any positive value raises ``ValueError``. Collapse a
        ``SimplexTreeMulti`` before calling this function.
    clean
        if True, reduces the measure. It is not necessary in general.
        Defaults to true for the Euler characteristic, false otherwise.
    vineyard
        Currently unused.
    grid_conversion
        Deprecated: any value other than ``None`` raises
        ``DeprecationWarning``. Use ``grid`` instead.
    ignore_infinite_filtration_values
        Backend optimization.
    mobius
        "auto", "sparse" or "dense" for rank and Hilbert signed
        measures. "auto" keeps sparse rank and chooses sparse Hilbert only when
        the grid shape predicts fewer slice computations. "sparse" applies
        Möbius inversion online and avoids materializing the dense tensor when
        supported. "dense" uses the previous dense path.
    ``**infer_grid_kwargs``
        Forwarded to :func:`multipers.grids.compute_grid` when the grid of an
        unsqueezed complex is inferred.

    Returns
    -------
    Sequence of ``(points, weights)`` pairs
        One pair per requested degree, in order; the container may be a list
        or a tuple. ``points`` has one row per Dirac mass and
        ``num_parameters`` columns, or ``2 * num_parameters`` columns (birth
        grade, then death grade) for the rank and rectangle measures.

    Notes
    -----
    There are several backends for each of these computations.
    The backend for computations used can be displayed with ``verbose=True``, use it!

    - Euler: is always computed by summing the weights of the simplices
    - Hilbert: is computed by computing persistence on slices, and a Möbius inversion,
      unless the detected input is a minimal free resolution (i.e., ``filtered_complex.is_minres``),
      which in that case, doesn't need any computation.

      - If the input is a simplextree, it is converted to a slicer first.
      - If the input is a slicer then

        - If the input is vineyard-capable, then slices are computed via vineyards updates.
          It is slower in general, but faster if single threaded.
          In particular, it is usually faster to use this backend if you want to compute the
          signed measure of multiple datasets in a parallel context.
        - Otherwise, slices are computed in parallel.
          It is usually faster to use this backend if not in a parallel context.

    - Rank: Same as Hilbert.

    References
    ----------
    Loiseaux, Carrière, Botnan, Oudot, and Scoccola, "Stable Vectorization of
    Multiparameter Persistent Homology using Signed Barcodes as Measures",
    Advances in Neural Information Processing Systems, 2023.

    Scoccola, Setlur, Loiseaux, Carrière, and Oudot, "Differentiability and
    Optimization of Multiparameter Persistent Homology", Proceedings of the
    41st International Conference on Machine Learning, PMLR 235:43986-44011,
    2024.

    Examples
    --------
    The degree-0 Hilbert measure of two vertices born at ``(0, 0)`` and joined
    by an edge at ``(2, 2)``:

    .. code-block:: python

        import multipers as mp

        ctor = mp.Slicer(return_type_only=True)
        s = ctor([[], [], [0, 1]], [0, 0, 1], [[0.0, 0.0], [0.0, 0.0], [2.0, 2.0]])
        ((points, weights),) = mp.signed_measure(s, degree=0)
        assert points.tolist() == [[0.0, 0.0], [2.0, 2.0]]
        assert weights.tolist() == [2, -1]
    """
    if backend is not None:
        raise ValueError(
            "backend is deprecated. reduce the complex before this function."
        )
    if mobius not in {"auto", "sparse", "dense"}:
        raise ValueError(
            f"Invalid mobius={mobius!r}. Expected 'auto', 'sparse', or 'dense'."
        )
    if num_collapses > 0:
        raise ValueError(
            "num_collapses is deprecated. reduce the complex before this function."
        )
    ## TODO : add timings in verbose
    if grid_conversion is not None:
        grid = tuple(f for f in grid_conversion)
        raise DeprecationWarning(
            """
                Parameter `grid_conversion` is deprecated. Use `grid` instead. 
                Most of the time there is no conversion anymore.
                """
        )

    degrees = [] if degrees is None else list(degrees)
    if (
        degree is None
        and len(degrees) == 0
        and is_slicer(filtered_complex)
        and filtered_complex.is_minpres
        and invariant is not None
    ):
        degree = filtered_complex.minpres_degree
    if degree is not None or len(degrees) == 0:
        degrees.append(degree)
    if (
        is_slicer(filtered_complex)
        and filtered_complex.is_minpres
        and invariant is not None
        and None not in degrees
        and not np.array_equal(
            np.asarray(degrees, dtype=int).reshape(-1),
            np.asarray([filtered_complex.minpres_degree], dtype=int),
        )
    ):
        raise ValueError(
            "Cannot change degree of an already minimal-presentation slicer."
        )
    if None in degrees:
        if len(degrees) != 1:
            raise ValueError(
                f"Can only compute one invariant at the time. Got {degrees=}, {invariant=}."
            )
        if invariant is not None and ("hilbert" in invariant or "rank" in invariant):
            raise ValueError(
                f"Hilbert and Rank cannot compute `None` degree. got {degrees=}, {invariant=}."
            )
        invariant = "euler"
    if clean is None:
        clean = True if None in degrees else False

    valid_invariants = {
        "hilbert",
        "rank_invariant",
        "euler",
        "rank",
        "euler_characteristic",
        "hilbert_function",
        "rectangle",
        "hook",
    }
    if invariant is not None and invariant not in valid_invariants:
        raise ValueError(
            f"Invalid invariant {invariant!r}. Expected one of {sorted(valid_invariants)}."
        )

    num_parameters = filtered_complex.num_parameters
    retained_grid = filtered_complex.filtration_grid
    is_squeezed = filtered_complex.is_squeezed
    if num_parameters == 0 and retained_grid is not None:
        num_parameters = len(retained_grid)
    if plot and num_parameters != 2:
        raise ValueError(f"Can only plot 2d measures. Got {num_parameters=}.")

    if grid is None:
        if retained_grid is not None and len(filtered_complex) == 0:
            grid = retained_grid
        elif not is_squeezed:
            grid = compute_grid(
                filtered_complex, strategy=grid_strategy, **infer_grid_kwargs
            )
        else:
            grid = retained_grid
    else:
        grid = tuple(grid)
        if num_parameters == 0 and len(filtered_complex) == 0:
            # An empty `Slicer()` has no parameters; the explicit grid gives the measure width.
            num_parameters = len(grid)

    if num_parameters != len(grid):
        raise ValueError(
            "Number of parameter do not coincide. "
            f"Got (grid) {len(grid)} and (filtered complex) {num_parameters}."
        )

    empty_grid = any(len(axis) == 0 for axis in grid)
    empty_measure = len(filtered_complex) == 0 or empty_grid

    if mass_default is None:
        pass
    elif isinstance(mass_default, str):
        if mass_default == "auto" and empty_measure:
            # A zero measure has no mass boundary and needs no grid extrema.
            mass_default = None
        elif mass_default == "auto":
            api = api_from_tensors(*grid)
            mass_default = api.asnumpy(
                api.stack([1.1 * api.max(f) - 0.1 * api.min(f) for f in grid])
            )
        elif mass_default == "inf":
            mass_default = np.array([np.inf] * num_parameters)
        else:
            raise NotImplementedError
    else:
        mass_default = np.asarray(mass_default)
        if mass_default.ndim != 1 or mass_default.shape[0] != num_parameters:
            raise ValueError(
                "`mass_default` must be a 1D array with one value per parameter. "
                f"Got shape {mass_default.shape} for {num_parameters} parameters."
            )

    if empty_measure:
        rank_measure = invariant is not None and (
            "rank" in invariant or "hook" in invariant or "rectangle" in invariant
        )
        width = num_parameters * (2 if rank_measure else 1)
        sms = [
            (
                np.empty((0, width), dtype=filtered_complex.dtype),
                np.empty(0, dtype=np.int32 if empty_grid else int),
            )
            for _ in degrees
        ]
        if len(grid) and not coordinate_measure:
            decode_grid = tuple(grid) * (2 if rank_measure else 1)
            sms = tuple(
                (
                    evaluate_in_grid(np.asarray(points, dtype=np.int64), decode_grid),
                    weights,
                )
                for points, weights in sms
            )
        return sms

    slicer_input = is_slicer(filtered_complex, allow_minpres=False)
    if not is_squeezed or (
        grid is not retained_grid
        and slicer_input
        and not all(_same_grid_axis(a, b) for a, b in zip(retained_grid, grid))
    ):
        if verbose:
            print("Coarsening complex...", end="", flush=True)
            t0 = time.time()
        if is_squeezed and slicer_input:
            filtered_complex_ = filtered_complex._restrict_to_grid(
                _grid_axes(grid), _grid_axes(retained_grid)
            )
            # The native restriction already validated the axes.
            filtered_complex_._filtration_grid = grid
        else:
            filtered_complex_ = filtered_complex.grid_squeeze(grid)

        if verbose:
            print(f"Done. ({time.time() - t0:.3f}s)")
    else:
        filtered_complex_ = filtered_complex.copy()

    # assert filtered_complex_.is_squeezed
    if None not in degrees:
        if is_slicer(filtered_complex_) and filtered_complex_.is_minres:
            pass
        else:
            max_degree = np.max(degrees) + 1
            if verbose:
                print(f"Pruning simplicies up to {max_degree}...", end="", flush=True)
                t0 = time.time()
            if filtered_complex_.dimension > max_degree:
                filtered_complex_.prune_above_dimension(max_degree)
            if verbose:
                print(f"Done. ({time.time() - t0:.3f}s)")

    fix_mass_default = mass_default is not None
    generator_atoms = False  # The measure reads the Slicer generators in index space.
    if is_slicer(filtered_complex_):
        if verbose:
            print("Input is a slicer.")
        if backend is not None and not filtered_complex_.is_minpres:
            raise ValueError("giving a backend to this function is deprecated")
        else:  # No backend
            if invariant is not None and (
                "rank" in invariant or "hook" in invariant or "rectangle" in invariant
            ):
                degrees = np.asarray(degrees, dtype=int)
                if verbose:
                    print("Computing rank...", end="", flush=True)
                    t0 = time.time()
                sms = _rank_from_slicer(
                    filtered_complex_,
                    degrees=degrees,
                    n_jobs=n_jobs,
                    zero_pad=fix_mass_default,
                    # grid_shape=tuple(len(g) for g in grid),
                    ignore_inf=ignore_infinite_filtration_values,
                    verbose=verbose,
                    mobius=mobius,
                )
                fix_mass_default = False
                if verbose:
                    print(f"Done. ({time.time() - t0:.3f}s)")
            elif filtered_complex_.is_minres:
                if verbose:
                    print(
                        "Minimal-resolution slicer. Retrieving measure from it...",
                        end="",
                        flush=True,
                    )
                    t0 = time.time()
                sms = [
                    _signed_measure_from_slicer(
                        filtered_complex_,
                        shift=(
                            filtered_complex_.minpres_degree & 1 if d is None else d & 1
                        ),
                    )[0]
                    for d in degrees
                ]
                generator_atoms = True
                if verbose:
                    print(f"Done. ({time.time() - t0:.3f}s)")
            elif (invariant is None or "euler" in invariant) and (
                len(degrees) == 1 and degrees[0] is None
            ):
                if verbose:
                    print("Retrieving measure from slicer...", end="", flush=True)
                    t0 = time.time()
                sms = _signed_measure_from_slicer(
                    filtered_complex_,
                    shift=0,  # no minpres
                )
                generator_atoms = True
                if verbose:
                    print(f"Done. ({time.time() - t0:.3f}s)")
            else:
                if verbose:
                    print("Computing Hilbert function...", end="", flush=True)
                    t0 = time.time()
                sms = _hilbert_signed_measure(
                    filtered_complex_,
                    degrees=degrees,
                    zero_pad=False,
                    n_jobs=n_jobs,
                    verbose=verbose,
                    ignore_inf=ignore_infinite_filtration_values,
                    mobius=mobius,
                )
                fix_mass_default = mass_default is not None
                if verbose:
                    print(f"Done. ({time.time() - t0:.3f}s)")

    elif is_simplextree_multi(filtered_complex_):
        if verbose:
            print("Input is a simplextree.")
        ## we still have a simplextree here
        if invariant in ["rank_invariant", "rank", "hook", "rectangle"]:
            if verbose:
                print("Computing rank invariant...", end="", flush=True)
                t0 = time.time()

            if coordinate_measure:
                raise NotImplementedError("coordinate_measure is not implemented")
            from multipers import Slicer

            slicer = Slicer(filtered_complex_, dtype=filtered_complex_.dtype)
            sms = _rank_from_slicer(
                slicer,
                degrees=np.asarray(degrees, dtype=int),
                n_jobs=n_jobs,
                zero_pad=fix_mass_default,
                ignore_inf=ignore_infinite_filtration_values,
                verbose=verbose,
                mobius=mobius,
            )
            fix_mass_default = False
            if verbose:
                print(f"Done. ({time.time() - t0:.3f}s)")
        elif len(degrees) == 1 and degrees[0] is None:
            if verbose:
                print("Computing Euler Characteristic...", end="", flush=True)
                t0 = time.time()
            if invariant is not None and invariant not in [
                "euler",
                "euler_characteristic",
            ]:
                raise ValueError("Provide a degree to compute hilbert function.")
            # assert not coordinate_measure, "Not implemented"
            from multipers.simplex_tree_multi import _euler_signed_measure

            sms = [_euler_signed_measure(filtered_complex_, verbose=verbose)]
            if verbose:
                print(f"Done. ({time.time() - t0:.3f}s)")
        else:
            if verbose:
                print("Computing Hilbert Function...", end="", flush=True)
                t0 = time.time()
            if invariant is not None and invariant not in [
                "hilbert",
                "hilbert_function",
            ]:
                raise ValueError("Found homological degrees for euler computation.")

            if expand_collapse:
                filtered_complex_.expansion(int(np.max(degrees)) + 1)
            from multipers import Slicer

            sms = _hilbert_signed_measure(
                Slicer(filtered_complex_, dtype=filtered_complex_.dtype),
                degrees=degrees,
                zero_pad=False,
                verbose=verbose,
                n_jobs=n_jobs,
                ignore_inf=ignore_infinite_filtration_values,
                mobius=mobius,
            )
            fix_mass_default = mass_default is not None
            if verbose:
                print(f"Done. ({time.time() - t0:.3f}s)")
    else:
        raise ValueError("Filtered complex has to be a SimplexTree or a Slicer.")

    if generator_atoms:
        # Codes past an axis (+inf) leave the grid; codes below it (-inf) read at index 0.
        sizes = np.asarray([len(axis) for axis in grid])
        indexed = filtered_complex_._grade_encoding == "indexed"
        on_grid_sms = []
        for points, weights in sms:
            on_grid = points < sizes
            if indexed:
                on_grid &= points != -2
            on_grid = on_grid.all(axis=1)
            on_grid_sms.append((np.maximum(points[on_grid], 0), weights[on_grid]))
        sms = on_grid_sms

    if fix_mass_default:
        # Index i is inside the window exactly when grid[i] < mass_default: drop
        # the atoms at or past a face (codes past the grid included) first.
        cutoff = np.asarray(
            [np.searchsorted(to_numpy(f), m) for f, m in zip(grid, mass_default)]
        )
        inside = [np.all(pts < cutoff, axis=1) for pts, _ in sms]
        sms = [(pts[i], weights[i]) for (pts, weights), i in zip(sms, inside)]

    if grid is not None and not coordinate_measure:
        if verbose:
            print("Pushing back the measure to the grid...", end="", flush=True)
            t0 = time.time()
        sms = sms_in_grid(
            sms,
            grid=grid,
            # Only natively zero-padded measures have atoms at index len(axis).
            mass_default=None if fix_mass_default else mass_default,
            # num_parameters=num_parameters,
        )
        if verbose:
            print(f"Done. ({time.time() - t0:.3f}s)")

    if fix_mass_default:
        # TODO : some methods need to use this, this could be optimized
        if verbose:
            print("Seems that fixing mass default is necessary...", end="", flush=True)
            t0 = time.time()
        # Python scalars let the backend promote integer grades for a fractional cutoff.
        corner = (cutoff if coordinate_measure else mass_default).tolist()
        sms = tuple(_zero_out_inside_sm(pts, w, corner) for pts, w in sms)
        if verbose:
            print(f"Done. ({time.time() - t0:.3f}s)")

    if clean:
        if verbose:
            print("Cleaning measure...", end="", flush=True)
            t0 = time.time()
        sms = clean_sms(sms)
        if verbose:
            print(f"Done. ({time.time() - t0:.3f}s)")

    if invariant == "hook":
        if verbose:
            print(
                "Converting rank decomposition to hook decomposition...",
                end="",
                flush=True,
            )
            t0 = time.time()
        from multipers.point_measure import rectangle_to_hook_minimal_signed_barcode

        sms = [rectangle_to_hook_minimal_signed_barcode(pts, w) for pts, w in sms]
        if verbose:
            print(f"Done. ({time.time() - t0:.3f}s)")
    if plot:
        from multipers.plots import plot_signed_measures

        plot_signed_measures(sms, alpha=1 if invariant == "hook" else None)
    return sms
