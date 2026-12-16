"""Generic indexed packed Slicer controls."""

import numpy as np
import pytest

import multipers as mp
from multipers.slicer import _from_squeezed_packed

def columns(offsets, indices):
    return [[int(f) for f in indices[offsets[c]:offsets[c + 1]]] for c in range(len(offsets) - 1)]


def test_indexed_from_packed_identity_grid_and_f2_copy():
    # Vertices 0-3, edges 4 = {0, 1}, 5 = {1, 2}, 6 = {0, 2}, 7 = {2, 3} and the triangle 8 = {4, 5, 6}, whose CSR
    # column holds edge 4 three times and the foreign edge 7 twice.
    offsets = np.array([0, 0, 0, 0, 0, 2, 4, 6, 8, 15], dtype=np.uint64)
    faces = np.array([0, 1, 1, 2, 0, 2, 2, 3, 4, 4, 4, 5, 6, 7, 7], dtype=np.uint32)
    dims = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int32)
    codes = np.array([[0, 0], [0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [2, 0], [1, 1], [2, 1]], dtype=np.int32)
    axes = np.array([3, 2], dtype=np.uint64)
    inputs = (offsets, faces, dims, codes, axes)
    before = [a.copy() for a in inputs]
    s = _from_squeezed_packed(*inputs)
    assert all(np.array_equal(a, b) for a, b in zip(inputs, before))
    assert s._grade_encoding == "indexed" and np.dtype(s.dtype) == np.int32 and s.num_parameters == 2
    grid = s.filtration_grid
    assert type(grid) is tuple and s.is_squeezed
    for axis, n in zip(grid, axes):
        assert axis.dtype == np.int32 and not axis.flags.writeable and np.array_equal(axis, np.arange(n))
    assert np.array_equal(s.get_filtrations(), codes)
    assert columns(*s.get_boundaries(packed=True)) == [[], [], [], [], [0, 1], [1, 2], [0, 2], [2, 3], [4, 5, 6]]
    # From -1, below every code, along the diagonal: line values are 1 + max(code).
    bars = [sorted(map(tuple, np.asarray(b).reshape(-1, 2).tolist())) for b in s.persistence_on_line([-1, -1], [1, 1])]
    assert bars[0] == [(1.0, 2.0), (1.0, np.inf), (2.0, 2.0), (2.0, 2.0)]
    assert bars[1] == [(3.0, 3.0)]
    with pytest.raises(ValueError, match="one column per axis"):
        _from_squeezed_packed(offsets, faces, dims, codes, axes[:1])


def test_indexed_stateful_push_to_line_matches_physical_int32():
    s = _from_squeezed_packed(
        np.array([0, 0, 0, 0, 0, 2, 4, 6, 8, 11], dtype=np.uint64),
        np.array([0, 1, 1, 2, 0, 2, 2, 3, 4, 5, 6], dtype=np.uint32),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int32),
        np.array([[0, 0], [0, 0], [1, 0], [0, 1], [1, 0], [1, 1], [2, 0], [1, 1], [2, 1]], np.int32),
        np.array([3, 2], dtype=np.uint64),
    )
    # The physical int32 Slicer the previous wrapper built: same F2 columns and codes, identity int32 grid.
    physical = mp.Slicer(return_type_only=True, vineyard=False, kcritical=False, dtype=np.int32, backend="matrix",
                         filtration_container="contiguous")(
        columns(*s.get_boundaries(packed=True)), s.get_dimensions(), s.get_filtrations())
    physical.filtration_grid = tuple(np.arange(len(a), dtype=np.int32) for a in s.filtration_grid)
    assert physical._grade_encoding == "physical" and s._grade_encoding == "indexed"
    # Finite bases, some inside the code range, with default, axis-aligned and fractional directions: the line keeps
    # the real base and direction ([1.5, 1] is not truncated to [1, 1]).
    state = s.copy()
    for base in ([-1, -1], [-1, 1], [1, -1], [0.75, 1.25]):
        for direction in (None, [1, 0], [0, 1], [1, 2], [1.5, 1]):
            expected = physical.copy().push_to_line(base, direction).compute_persistence()
            for pushed in (s.copy().push_to_line(base, direction), state.push_to_line(base, direction)):
                bars = pushed.compute_persistence()
                assert len(bars) == len(expected) and all(map(np.array_equal, bars, expected)), (base, direction)
    # Sub-unit direction from (-1, -1): line values max(4 (x + 1), 2 (y + 1)) are 4 for (0, 0) and (0, 1), 8 for
    # (1, 0) and (1, 1), 12 for (2, 0) and (2, 1).
    for slicer in (physical, s):
        bars = slicer.copy().push_to_line([-1, -1], [0.25, 0.5]).compute_persistence()
        bars = [sorted(map(tuple, np.asarray(b).reshape(-1, 2).tolist())) for b in bars]
        assert bars[0] == [(4.0, 8.0), (4.0, 8.0), (4.0, np.inf), (8.0, 8.0)], slicer._grade_encoding
        assert bars[1] == [(12.0, 12.0)], slicer._grade_encoding
