from __future__ import annotations

from functools import reduce
from operator import or_
from typing import Any, Callable, Iterable, Optional, Sequence, Union

import numpy as np
from joblib import Parallel, delayed

import multipers.grids as mpg
import multipers.logs as _mp_logs
from . import _mma_nanobind as _mma
from . import _slicer_nanobind as _nb
from .simplex_tree_multi import SimplexTreeMulti_type, is_simplextree_multi
from .slicer import Slicer_type, is_slicer


available_pymodules = tuple(
    cls for name, cls in sorted(vars(_mma).items()) if name.startswith("PyModule_")
)
available_pysummands = tuple(
    cls for name, cls in sorted(vars(_mma).items()) if name.startswith("PySummand_")
)

for _cls in (*available_pymodules, *available_pysummands):
    globals()[_cls.__name__] = _cls

for _name, _value in vars(_mma).items():
    if _name.startswith("from_dump_"):
        globals()[_name] = _value

PyModule_type = reduce(or_, available_pymodules) if available_pymodules else Any
PySummand_type = reduce(or_, available_pysummands) if available_pysummands else Any

_MMA_CONSTRUCTORS = {np.dtype(cls().dtype): cls for cls in available_pymodules}

AVAILABLE_MMA_FLOAT_DTYPES = tuple(
    dtype for dtype in _MMA_CONSTRUCTORS if np.issubdtype(dtype, np.floating)
)


def _module_from_packed(
    births, deaths, birth_offsets, death_offsets, degrees, *, upper_open=False, box=None
):
    """Construct an owning native module from packed birth and death corners.

    ``births`` and ``deaths`` have shapes ``(B, p)`` and ``(D, p)`` with the
    same positive parameter count ``p``. Each one-dimensional offset array has
    length ``n + 1``, starts at zero, is nondecreasing, and ends at its corner
    array's row count. ``degrees`` is one-dimensional with length ``n`` and
    nonnegative int32-representable values. Every summand needs at least one
    birth and death corner and nonempty support; omit empty summands. Duplicate,
    dominated, and inactive corners are removed natively. An empty module uses
    ``n = 0`` and corner arrays of shape ``(0, p)`` to retain its parameter count.

    Corners must be real float32 or float64 arrays; float16 promotes to float64.
    Mixed float32/float64 inputs use float64. Integer, complex, and extended-
    precision corner arrays require an explicit caller conversion and are
    otherwise rejected. An unavailable native dtype raises instead of falling
    back to another dtype. Infinity is allowed in corners; NaN is rejected.

    A summand's support is the intersection of the union of closed positive
    birth cones with the union of negative death cones. Death cones are closed
    by default. ``upper_open=True`` instead requires strict inequality in
    *every* death coordinate, without epsilon or coordinate perturbations.
    Positive finite rescaling and finite translations preserve this mode.
    Distances and landscapes keep their existing numeric conventions: zero
    distance alone does not establish membership on an open boundary.
    Explicit-degree ``barcode2``/``barcodes2`` queries return one degree entry,
    even for large labels. All-degree queries retain dense degree indexing;
    select a degree when that axis would overflow the native dimension range.

    ``box``, when supplied, has shape ``(2, p)`` with finite, ordered endpoints.
    Otherwise a finite display box is inferred from the corners. This box is
    for plotting only and never clips support. Inputs are transported as
    C-contiguous arrays and must not be mutated during the synchronous native
    construction, which releases the GIL. The returned module owns its data;
    inputs may be mutated or released after construction returns.
    """
    births, deaths = np.asarray(births), np.asarray(deaths)
    if any(
        array.dtype.type not in (np.float16, np.float32, np.float64)
        for array in (births, deaths)
    ):
        raise TypeError(
            "Corners must contain real float32/float64-compatible coordinates."
        )
    if births.ndim != 2 or deaths.ndim != 2:
        raise ValueError("Birth and death arrays must be two-dimensional.")
    dtype = np.result_type(births.dtype, deaths.dtype)
    dtype = np.dtype(np.float32 if dtype == np.dtype(np.float32) else np.float64)
    cls = _MMA_CONSTRUCTORS.get(dtype)
    if cls is None:
        raise TypeError(f"Native modules for {dtype} are not enabled in this build.")

    offsets = []
    for values in (birth_offsets, death_offsets):
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError("Corner offsets must be one-dimensional.")
        if array.dtype.kind not in "iu":
            raise TypeError("Corner offsets must be integer arrays.")
        if array.size and (array.min() < 0 or array.max() > np.iinfo(np.uint64).max):
            raise ValueError("Corner offsets must be nonnegative uint64 values.")
        offsets.append(np.ascontiguousarray(array, dtype=np.uint64))

    degrees = np.asarray(degrees)
    if degrees.ndim != 1:
        raise ValueError("Degrees must be one-dimensional.")
    if degrees.size:
        if degrees.dtype.kind not in "iu":
            raise TypeError("Degrees must be an integer array.")
        if degrees.min() < 0 or degrees.max() > np.iinfo(np.int32).max:
            raise ValueError("Degrees must be nonnegative int32 values.")
    return cls._from_corners(
        np.ascontiguousarray(births, dtype=dtype),
        np.ascontiguousarray(deaths, dtype=dtype),
        *offsets,
        np.ascontiguousarray(
            degrees, dtype=np.int32 if degrees.dtype == np.dtype(np.int32) else np.int64
        ),
        bool(upper_open),
        None if box is None else np.ascontiguousarray(box, dtype=dtype),
    )


def _line_coordinates(times, directions, basepoints):
    shape = np.broadcast_shapes(
        np.shape(times), np.shape(directions), np.shape(basepoints)
    )
    displacement = np.zeros(shape, dtype=np.result_type(times, directions, basepoints))
    np.multiply(times, directions, out=displacement, where=np.asarray(directions) != 0)
    return displacement + basepoints


def _module_bc_to_full(bcs, basepoint, direction=None):
    basepoint = np.asarray(basepoint)[None, None, :]
    direction = 1 if direction is None else np.asarray(direction)[None, None, :]
    return tuple(_line_coordinates(bc[:, :, None], direction, basepoint) for bc in bcs)


def _module_threshold_bc(bc):
    return tuple(
        np.fromiter(
            (a for a in stuff if a[0] < np.inf), dtype=np.dtype((bc[0].dtype, 2))
        )
        for stuff in bc
    )


def _module_raw_barcodes_to_full(raw_barcodes, basepoints, directions):
    basepoints = np.asarray(basepoints)
    directions = np.asarray(directions)
    line_indices_by_dim = {}
    out = []
    for bars, split_indices in raw_barcodes:
        bars = np.asarray(bars)
        split_indices = np.asarray(split_indices, dtype=np.uint64)
        if bars.ndim == 3:
            out.append(
                (
                    _line_coordinates(
                        bars[..., None],
                        directions[:, None, None, :],
                        basepoints[:, None, None, :],
                    ),
                    split_indices,
                )
            )
            continue

        key = (bars.shape[0], split_indices.tobytes())
        if key not in line_indices_by_dim:
            lines = np.arange(basepoints.shape[0])
            if len(lines):
                split_indices_int = split_indices.astype(np.intp, copy=False)
                counts = np.diff(np.concatenate(([0], split_indices_int, [bars.shape[0]])))
                lines = np.repeat(lines, counts)
            line_indices_by_dim[key] = lines
        line_indices = line_indices_by_dim[key]
        out.append(
            (
                _line_coordinates(
                    bars[:, :, None],
                    directions[line_indices, None, :],
                    basepoints[line_indices, None, :],
                ),
                split_indices,
            )
        )
    return tuple(out)


def _module_representation(
    self,
    degrees=None,
    bandwidth: float = 0.1,
    resolution: Sequence[int] | int = 50,
    kernel: str | Callable = "gaussian",
    signed: bool = False,
    normalize: bool = False,
    plot: bool = False,
    save: bool = False,
    dpi: int = 200,
    p: float = 2.0,
    box=None,
    flatten: bool = False,
    n_jobs: int = 0,
    grid=None,
):
    import matplotlib.pyplot as plt
    import multipers.plots

    if box is None:
        box = self.box
    num_parameters = self.num_parameters
    if degrees is None:
        degrees = np.arange(self.max_degree + 1)
    if np.isscalar(resolution):
        resolution = [int(resolution)] * num_parameters
    else:
        resolution = list(resolution)

    if grid is None:
        grid = [
            np.linspace(*np.asarray(box)[:, parameter], num=res)
            for parameter, res in zip(range(num_parameters), resolution)
        ]
    else:
        resolution = tuple(len(g) for g in grid)
    coordinates = mpg.todense(grid)

    if kernel == "linear":
        concatenated_images = self._compute_pixels(
            np.asarray(coordinates, dtype=self.dtype),
            np.asarray(degrees),
            np.asarray(box, dtype=self.dtype),
            bandwidth,
            p,
            normalize,
            n_jobs,
        )
    else:
        if kernel == "linear2":
            assert not signed, "This kernel is not compatible with signed."

            def todo(mod_degree):
                x = mod_degree.distance_to(coordinates, signed=signed, n_jobs=n_jobs)
                w = mod_degree.get_interleavings(box)[None] ** p
                x = np.abs(x)
                return (
                    np.where(x < bandwidth, (bandwidth - x) / bandwidth, 0) * w
                ).sum(1)

        elif kernel == "gaussian":

            def todo(mod_degree):
                x = mod_degree.distance_to(coordinates, signed=signed, n_jobs=n_jobs)
                w = mod_degree.get_interleavings(box)[None] ** p
                s = np.where(x >= 0, 1, -1) if signed else 1
                return (s * np.exp(-0.5 * ((x / bandwidth) ** 2)) * w).sum(1)

        elif kernel == "exponential":

            def todo(mod_degree):
                x = mod_degree.distance_to(coordinates, signed=signed, n_jobs=n_jobs)
                w = mod_degree.get_interleavings(box)[None] ** p
                s = np.where(x >= 0, 1, -1) if signed else 1
                return (s * np.exp(-(np.abs(x) / bandwidth)) * w).sum(1)

        else:
            assert callable(kernel), (
                "Kernel should be gaussian, linear, linear2, exponential or callable with signature "
                "(distance_matrix, summand_weights) -> representation."
            )

            def todo(mod_degree):
                x = mod_degree.distance_to(coordinates, signed=signed, n_jobs=n_jobs)
                w = mod_degree.get_interleavings(box)[None] ** p
                return kernel(x / bandwidth, w)

        concatenated_images = np.stack(
            Parallel(n_jobs=n_jobs if n_jobs else -1, backend="threading")(
                delayed(todo)(self.get_module_of_degree(degree)) for degree in degrees
            )
        )

    if normalize and concatenated_images.size:
        max_abs = np.max(np.abs(concatenated_images))
        if max_abs > 0:
            concatenated_images = concatenated_images / max_abs

    if flatten:
        image_vector = concatenated_images.reshape((len(degrees), -1))
        if plot:
            raise ValueError("Unflatten to plot.")
        return image_vector

    image_vector = concatenated_images.reshape((len(degrees), *resolution))
    if plot:
        assert num_parameters == 2, "Plot only available for 2-parameter modules"
        n_plots = len(image_vector)
        scale = 4
        if n_plots > 1:
            fig, axs = plt.subplots(1, n_plots, figsize=(n_plots * scale, scale))
        else:
            fig = plt.gcf()
            axs = [plt.gca()]
        for image, degree, idx in zip(image_vector, degrees, range(len(degrees))):
            ax = axs[idx]
            temp = multipers.plots.plot_surface(grid, image, ax=ax)
            plt.colorbar(temp, ax=ax)
            ax.set_title(rf"$H_{degree}$ $2$-persistence image")
        if save:
            plt.savefig(save, dpi=dpi)
    return image_vector


def _module_landscapes(
    self,
    degree: int,
    ks: list | np.ndarray = [0],
    box=None,
    resolution: list | np.ndarray = [100, 100],
    grid=None,
    n_jobs: int = 0,
    plot: bool = False,
):
    import matplotlib.pyplot as plt

    ks = np.asarray(ks, dtype=np.int32).reshape(-1)
    if grid is not None:
        out = np.asarray(
            self._compute_landscapes_grid(
                int(degree),
                ks,
                [np.asarray(g, dtype=self.dtype) for g in grid],
                int(n_jobs),
            )
        )
        return out

    if box is None:
        box = self.box
    try:
        int(resolution)
        resolution = [int(resolution)] * self.num_parameters
    except Exception:
        resolution = list(resolution)

    out = np.asarray(
        self._compute_landscapes_box(
            int(degree),
            ks,
            np.ascontiguousarray(box, dtype=self.dtype),
            np.ascontiguousarray(resolution, dtype=np.int32),
            int(n_jobs),
        )
    )
    if plot:
        to_plot = np.sum(out, axis=0)
        aspect = (box[1][0] - box[0][0]) / (box[1][1] - box[0][1])
        extent = [box[0][0], box[1][0], box[0][1], box[1][1]]
        plt.imshow(to_plot.T, origin="lower", extent=extent, aspect=aspect)
    return out


def _module_landscape(
    self,
    degree: int,
    k: int = 0,
    box=None,
    resolution: Sequence[int] | np.ndarray = (100, 100),
    plot: bool = False,
):
    return self.landscapes(
        degree=degree,
        ks=[k],
        box=box,
        resolution=resolution,
        plot=plot,
    )[0]


def _module_barcode2(
    self,
    basepoint,
    direction=None,
    degree: int = -1,
    *,
    threshold: bool = False,
    keep_inf: bool = True,
    full: bool = False,
):
    """Restrict to one line; an explicit degree returns one degree entry."""
    return _module_barcodes(
        self,
        degree=degree,
        basepoints=basepoint,
        directions=direction,
        threshold=threshold,
        keep_inf=keep_inf,
        full=full,
        squeeze=True,
    )


def _module_barcodes(
    self,
    degree: int = -1,
    basepoints=None,
    directions=None,
    direction=None,
    num: int = 100,
    box=None,
    threshold: bool = False,
    keep_inf: bool = True,
    full: bool = False,
    squeeze: bool = False,
):
    """Return fiber barcodes; only all-degree queries use dense degree indexing."""
    if box is None:
        box = self.box
    if basepoints is None:
        if len(box[0]) != 2:
            raise ValueError(
                "Basepoints have to be specified for filtration dimension >= 3."
            )
        height = box[1][1] - box[0][1]
        basepoints = np.linspace(
            [box[0][0] - height, box[0][1]],
            [box[1][0], box[0][1]],
            num=num,
        )
    basepoints = np.ascontiguousarray(basepoints, dtype=self.dtype)
    if basepoints.ndim == 1:
        basepoints = basepoints.reshape(1, -1)
    if threshold:
        keep_inf = False

    if direction is not None:
        if directions is not None:
            raise ValueError("Specify only one of `direction` and `directions`.")
        directions = direction

    backend_directions = directions
    if directions is None:
        backend_directions = np.ones_like(basepoints)
    else:
        backend_directions = np.ascontiguousarray(directions, dtype=self.dtype)
        if backend_directions.ndim == 1:
            backend_directions = backend_directions.reshape(1, -1)
        if backend_directions.shape[0] == 1 and basepoints.shape[0] != 1:
            backend_directions = np.broadcast_to(
                backend_directions, basepoints.shape
            ).copy()
        if backend_directions.shape != basepoints.shape:
            raise ValueError(
                "Basepoints and directions must have the same shape, or directions must be a single direction. "
                f"Got {basepoints.shape=} and {backend_directions.shape=}."
            )

    raw_barcodes = self._get_barcodes_from_lines(
        basepoints,
        backend_directions,
        int(degree),
        bool(keep_inf),
    )
    if full:
        raw_barcodes = _module_raw_barcodes_to_full(
            raw_barcodes, basepoints, backend_directions
        )
    out = []
    for bars, split_indices in raw_barcodes:
        bars = np.asarray(bars)
        if keep_inf:
            out.append(bars[0].reshape((-1,) + bars.shape[2:]) if squeeze else bars)
        elif squeeze:
            out.append(bars)
        elif len(basepoints) == 0:
            out.append(())
        else:
            out.append(tuple(np.split(bars, np.asarray(split_indices, dtype=np.intp))))
    return tuple(out)


def _module_plot(self, degree: int = -1, **kwargs):
    from multipers.plots import plot2d_PyModule
    import matplotlib.pyplot as plt

    box = kwargs.pop("box", self.box)
    if len(box[0]) != 2:
        print("Filtration size :", len(box[0]), " != 2")
        return None

    if degree < 0:
        dims = np.unique(self.get_dimensions())
        separated = kwargs.pop("separated", False)
        ndim = len(dims)
        scale = kwargs.pop("scale", 4)
        if separated:
            fig = None
            axes = None
        elif ndim > 1:
            fig, axes = plt.subplots(1, ndim, figsize=(ndim * scale, scale))
        else:
            fig = plt.gcf()
            axes = [plt.gca()]
        for dim_idx, dim in enumerate(dims):
            if not separated:
                plt.sca(axes[dim_idx])
            self.plot(dim, box=box, separated=separated, **kwargs)
        return None

    mod = self.get_module_of_degree(degree)
    birth_corners = []
    death_corners = []
    for summand in mod:
        birth_corners.append(summand.get_birth_list())
        death_corners.append((summand.get_death_list()))
    interleavings = mod.get_interleavings(np.asarray(box))
    plot2d_PyModule(
        birth_corners,
        death_corners,
        box=box,
        dimension=degree,
        interleavings=interleavings,
        **kwargs,
    )
    return None


is_mma = _mma.is_mma


def _install_python_api():
    for cls in available_pymodules:
        cls._bc_to_full = staticmethod(_module_bc_to_full)
        cls._threshold_bc = staticmethod(_module_threshold_bc)
        if np.issubdtype(np.dtype(cls().dtype), np.floating):
            cls.plot = _module_plot
            cls.landscape = _module_landscape
            cls.landscapes = _module_landscapes
            cls.barcodes = _module_barcodes
            cls.barcodes2 = _module_barcodes
            cls.representation = _module_representation
            cls.barcode2 = _module_barcode2


_install_python_api()


def module_approximation_from_slicer(
    slicer: Slicer_type,
    box: Optional[np.ndarray] = None,
    max_error=-1,
    complete: bool = True,
    threshold: bool = False,
    verbose: bool = False,
    direction: list[float] | np.ndarray = [],
    warnings: bool = True,
    unsqueeze_grid=None,
    n_jobs: int = -1,
) -> PyModule_type:
    if not slicer.is_vine:
        if warnings:
            _mp_logs.warn_copy(
                r"Got a non-vine slicer as an input. Use `vineyard=True` to remove this copy."
            )
        slicer = slicer.astype(vineyard=True, pers_backend="Matrix")

    direction_ = np.ascontiguousarray(direction, dtype=slicer.dtype)
    if box is None:
        box = slicer.filtration_bounds()

    dtype = np.dtype(slicer.dtype)
    if dtype not in AVAILABLE_MMA_FLOAT_DTYPES:
        supported = tuple(dt.name for dt in AVAILABLE_MMA_FLOAT_DTYPES)
        raise ValueError(
            f"Slicer must be float-like and enabled in options.py. Got {slicer.dtype}. Supported dtypes: {supported}."
        )

    approx_mod = _nb._compute_module_approximation_from_slicer(
        slicer,
        direction_,
        max_error,
        np.asarray(box, dtype=dtype),
        threshold,
        complete,
        verbose,
        n_jobs,
    )
    approx_mod.box = np.asarray(box, dtype=dtype)

    if unsqueeze_grid is not None:
        if verbose:
            print("Reevaluating module in filtration grid...", end="", flush=True)
        approx_mod.evaluate_in_grid(
            [np.ascontiguousarray(axis, dtype=dtype) for axis in unsqueeze_grid]
        )
        from multipers.grids import compute_bounding_box

        if len(approx_mod):
            approx_mod.box = compute_bounding_box(approx_mod)
        if verbose:
            print("Done.", flush=True)

    return approx_mod


def _normalized_coordinate_direction(grid) -> np.ndarray:
    direction = np.asarray([1.0 / len(axis) for axis in grid], dtype=np.float64)
    norm = np.linalg.norm(direction)
    if norm != 0.0:
        direction /= norm
    return direction


def _coordinate_slicer_for_mma(slicer: Slicer_type) -> Slicer_type:
    if slicer._grade_encoding != "indexed":
        return slicer.astype(dtype=np.float64)

    from multipers._slicer_meta import Slicer

    def numeric_coordinates(codes):
        codes = np.asarray(codes)
        values = np.asarray(codes, dtype=np.float64)
        values[codes == -1] = -np.inf
        values[codes == -2] = np.inf
        return values

    # Finite indices stay in coordinate space; the output alone uses the grid.
    coordinates = slicer.get_filtrations()
    coordinates = (
        tuple(numeric_coordinates(row) for row in coordinates)
        if slicer.is_kcritical
        else numeric_coordinates(coordinates)
    )
    constructor = Slicer(
        slicer,
        return_type_only=True,
        dtype=np.float64,
        filtration_container="Multi_critical" if slicer.is_kcritical else "Contiguous",
    )
    out = constructor(slicer.get_boundaries(), slicer.get_dimensions(), coordinates)
    out.filtration_grid = slicer.filtration_grid
    out._generator_basis = slicer._generator_basis
    if slicer.is_minpres:
        out._mark_minpres(slicer.minpres_degree, is_minres=slicer.is_minres)
    else:
        out._mark_pres(slicer.pres_degree)
    return out


def _prepare_module_approximation_box(
    box: np.ndarray,
    swap_box_coords: np.ndarray,
    ignore_warnings: bool,
):
    if box.ndim != 2:
        raise ValueError("Invalid box dimension. Expected ndim == 2.")

    box = np.array(box, dtype=np.float64, copy=True)
    scales = box[1] - box[0]
    max_scale = np.max(scales) if scales.size else 0.0
    if max_scale != 0.0:
        normalized_scales = scales / max_scale
    else:
        normalized_scales = scales
    if np.any(normalized_scales < 0.01):
        _mp_logs.warn_geometry(
            "Squewed filtration detected. Consider rescaling the filtration for interpretable results."
        )

    trivial_coords = box[1] == box[0]
    if np.any(trivial_coords):
        box[1, trivial_coords] += 1.0
        if not ignore_warnings:
            _mp_logs.warn_geometry("Got trivial box coordinates.")

    for idx in np.asarray(swap_box_coords, dtype=np.int32):
        box[:, idx] = box[::-1, idx]
    return box


def _infer_max_error_from_box(
    box: np.ndarray,
    direction: np.ndarray,
    max_error: float,
    nlines: int,
    ignore_warnings: bool,
) -> float:
    num_parameters = box.shape[1]
    if num_parameters < 2:
        raise ValueError("module_approximation requires at least 2 parameters.")
    widths = np.abs(box[1] - box[0])
    terms = np.prod(np.where(np.eye(num_parameters, dtype=bool), 1.0, widths), axis=1)
    if direction.size:
        terms = terms[direction != 0.0]
    prod = float(np.sum(terms))

    if max_error <= 0:
        max_error = float(prod / float(nlines)) ** (1.0 / float(num_parameters - 1))

    estimated_nlines = prod / (max_error ** float(num_parameters - 1))
    if not ignore_warnings and estimated_nlines >= 10000.0:
        raise ValueError(
            "Warning: the number of lines may be too high. Try to increase the precision parameter or set "
            "ignore_warnings=True."
        )
    return max_error


def _module_approximation_single_input(
    input,
    box,
    max_error,
    nlines,
    from_coordinates,
    complete,
    threshold,
    verbose,
    ignore_warnings,
    direction,
    swap_box_coords,
    n_jobs,
):
    from multipers._slicer_meta import Slicer

    if is_simplextree_multi(input):
        input = Slicer(input, backend="matrix", vineyard=True)
    if not is_slicer(input):
        raise ValueError("First argument must be a simplextree or a slicer !")

    direction = np.asarray(direction, dtype=np.float64)
    if np.any(direction < 0):
        raise ValueError("Got an invalid negative direction.")
    if np.any(direction == 0.0) and not ignore_warnings:
        _mp_logs.warn_geometry(
            "Got a degenerate direction. This function may fail if the first line is not generic."
        )

    if from_coordinates and not input.is_squeezed:
        if verbose:
            print("Preparing filtration (squeeze)... ", end="", flush=True)
        if not ignore_warnings:
            _mp_logs.warn_copy("Got a non-squeezed input with `from_coordinates=True`.")
        input = input.grid_squeeze()
        if verbose:
            print("Done.", flush=True)

    unsqueeze_grid = None
    if input.is_squeezed:
        if verbose:
            print("Preparing filtration (unsqueeze)... ", end="", flush=True)
        if from_coordinates:
            unsqueeze_grid = mpg.sanitize_grid(
                input.filtration_grid, numpyfy=True, add_inf=True
            )
            input = _coordinate_slicer_for_mma(input)
            if direction.size == 0:
                direction = _normalized_coordinate_direction(unsqueeze_grid)
            if verbose:
                print(
                    "Updated  `direction=...`, and `max_error=...` ", end="", flush=True
                )
        else:
            if not ignore_warnings:
                _mp_logs.warn_copy("Got a squeezed input.")
            input = input.unsqueeze()
        if verbose:
            print("Done.", flush=True)

    if np.size(box) == 0:
        if verbose:
            print("No box given. Using filtration bounds to infer it.", flush=True)
        box = input.filtration_bounds(finite=True)
        if verbose:
            print("Using inferred box.", flush=True)

    box = _prepare_module_approximation_box(
        np.asarray(box, dtype=np.float64), swap_box_coords, ignore_warnings
    )

    if direction.size and direction.size != box.shape[1]:
        raise ValueError("Invalid line direction size.")

    max_error = _infer_max_error_from_box(
        box, direction, max_error, nlines, ignore_warnings
    )

    return module_approximation_from_slicer(
        input,
        box=box,
        max_error=max_error,
        complete=complete,
        threshold=threshold,
        verbose=verbose,
        direction=direction,
        warnings=not ignore_warnings,
        unsqueeze_grid=unsqueeze_grid,
        n_jobs=n_jobs,
    )


def module_approximation(
    input: Union[SimplexTreeMulti_type, Slicer_type, tuple],
    box: Optional[np.ndarray] = None,
    max_error: float = -1,
    nlines: int = 557,
    from_coordinates: bool = False,
    complete: bool = True,
    threshold: bool = False,
    verbose: bool = False,
    ignore_warnings: bool = False,
    direction: Iterable[float] = (),
    swap_box_coords: Iterable[int] = (),
    *,
    n_jobs: int = -1,
) -> PyModule_type:
    """Approximate a multiparameter module by interval-decomposable modules.

    The approximation is built from a filtered complex, slicer, or tuple of
    minimal-presentation slicers. The returned module object can be vectorized
    or queried through the MMA Python bindings.

    Parameters
    ----------
    input : SimplexTreeMulti, Slicer, or tuple[Slicer, ...]
        Object to approximate. Tuple inputs must contain minimal presentations
        and are merged by homological degree.
    box : numpy.ndarray, optional
        Bounding box for the approximation. If omitted, one is inferred from the
        input.
    max_error : float, default=-1
        Approximation error target passed to the backend.
    nlines : int, default=557
        Number of lines used by the approximation backend.
    from_coordinates : bool, default=False
        Whether input data is already expressed in coordinates expected by the
        backend.
    complete : bool, default=True
        Whether to complete the approximation in the backend.
    threshold : bool, default=False
        Whether to threshold backend output.
    verbose : bool, default=False
        Whether to print backend progress information.
    ignore_warnings : bool, default=False
        Whether to suppress backend warnings.
    direction : iterable of float, optional
        Optional direction passed to the approximation backend.
    swap_box_coords : iterable of int, optional
        Coordinate swaps applied to the box before backend computation.
    n_jobs : int, default=-1
        Parallelism used for tuple inputs and backend computations.

    Output
    ------
    PyModule
        MMA module in the approximation coordinate dtype (physical after ordinary unsqueeze).

    References
    ----------
    Carrière, Blumberg, and Loiseaux, "Multi-parameter Module Approximation: an
    efficient and interpretable invariant for multi-parameter persistence
    modules with guarantees", Journal of Applied and Computational Topology,
    2025. DOI: 10.1007/s41468-025-00222-y.

    Loiseaux, Carrière, and Blumberg, "A Framework for Fast and Stable
    Representations of Multiparameter Persistent Homology Decompositions",
    Advances in Neural Information Processing Systems, 2023.
    """
    if isinstance(input, tuple) or isinstance(input, list):
        dtype = next((np.dtype(s.dtype) for s in input if hasattr(s, "dtype")), None)
    else:
        dtype = np.dtype(input.dtype) if hasattr(input, "dtype") else None
    constructor = _MMA_CONSTRUCTORS.get(dtype, None)

    if isinstance(input, tuple) or isinstance(input, list):
        if not all(is_slicer(s) and (s.is_minpres or len(s) == 0) for s in input):
            raise ValueError(
                "Modules cannot be merged unless they are minimal presentations."
            )
        if len(input) == 0:
            return (
                constructor() if constructor is not None else available_pymodules[0]()
            )
        # Tuple inputs already parallelize over modules; avoid joblib x TBB oversubscription.
        inner_n_jobs = n_jobs if len(input) == 1 else 1
        modules = tuple(
            Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(module_approximation)(
                    input=slicer,
                    box=box,
                    max_error=max_error,
                    nlines=nlines,
                    from_coordinates=from_coordinates,
                    complete=complete,
                    threshold=threshold,
                    verbose=verbose,
                    ignore_warnings=ignore_warnings,
                    direction=direction,
                    swap_box_coords=swap_box_coords,
                    n_jobs=inner_n_jobs,
                )
                for slicer in input
            )
        )
        non_empty_modules = tuple(m for m in modules if len(m))
        if len(non_empty_modules) == 0:
            return (
                constructor() if constructor is not None else available_pymodules[0]()
            )
        box = np.array(
            [
                np.min([m.box[0] for m in non_empty_modules], axis=0),
                np.max([m.box[1] for m in non_empty_modules], axis=0),
            ]
        )
        # Squeezed inputs are approximated after a physical unsqueeze: merge into
        # the approximation's module type, not the input storage dtype.
        mod = type(non_empty_modules[0])()
        mod.box = box
        for slicer, m in zip(input, modules):
            if len(m):
                mod.merge(m, slicer.minpres_degree)
        return mod

    if len(input) == 0:
        if verbose:
            print("Empty input, returning the trivial module.")
        return constructor() if constructor is not None else available_pymodules[0]()

    direction = np.asarray(direction, dtype=np.float64)
    swap_box_coords = np.asarray(tuple(swap_box_coords), dtype=np.int32)
    if box is None:
        box = np.empty((0, 0), dtype=np.float64)
    else:
        box = np.asarray(box, dtype=np.float64)

    return _module_approximation_single_input(
        input=input,
        box=box,
        max_error=max_error,
        nlines=nlines,
        from_coordinates=from_coordinates,
        complete=complete,
        threshold=threshold,
        verbose=verbose,
        ignore_warnings=ignore_warnings,
        direction=direction,
        swap_box_coords=swap_box_coords,
        n_jobs=n_jobs,
    )


__all__ = [
    *(cls.__name__ for cls in available_pymodules),
    *(cls.__name__ for cls in available_pysummands),
    *(name for name in vars(_mma) if name.startswith("from_dump_")),
    "available_pymodules",
    "PyModule_type",
    "PySummand_type",
    "is_mma",
    "module_approximation",
    "module_approximation_from_slicer",
]
