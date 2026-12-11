import numpy as np
import pytest

import multipers as mp
import multipers._mpfree_interface as _mpfree_interface
from multipers.ml.filtered_complex import FilteredComplexPreprocess

mpfree_flag = _mpfree_interface.available()
needs_mpfree = pytest.mark.skipif(not mpfree_flag, reason="mpfree backend unavailable")
needs_ops = pytest.mark.skipif(not hasattr(mp, "ops"), reason="multipers.ops unavailable on this platform")
# Every build enables this row; the input slicers start on the default GudhiCohomology row.
ROW = {"pers_backend": "Matrix", "column_type": "UNORDERED_SET"}


def _cycle():
    # Bifiltered boundary of a triangle: three components in H0, one cycle in H1.
    st = mp.SimplexTreeMulti(num_parameters=2)
    for simplex, grade in (
        ([0], [0, 1]),
        ([1], [1, 0]),
        ([2], [0, 0]),
        ([0, 1], [1, 1]),
        ([1, 2], [2, 0]),
        ([0, 2], [0, 2]),
    ):
        st.insert(simplex, grade)
    return st


@needs_ops
@pytest.mark.parametrize("as_slicer", [True, False])
@pytest.mark.parametrize("degrees", [(0,), pytest.param((1, 0), marks=needs_mpfree)])
def test_reduce_degrees_matches_explicit_minimal_presentations(as_slicer, degrees):
    st = _cycle()
    if as_slicer:
        source = mp.Slicer(st)
        cast = source.astype(pers_backend=ROW["pers_backend"], col=ROW["column_type"])
        assert cast is not source
    else:
        source = st
        cast = mp.Slicer(st, backend=ROW["pers_backend"], column_type=ROW["column_type"])
    expected = mp.ops.minimal_presentation(cast, degrees=degrees)

    (out,) = FilteredComplexPreprocess(reduce_degrees=degrees, **ROW).fit_transform([source])

    assert isinstance(out, tuple) and len(out) == len(degrees)
    for degree, got, ref in zip(degrees, out, expected):
        assert len(ref) > 0
        assert got.is_minpres and got.minpres_degree == ref.minpres_degree == degree
        assert got.is_minres == ref.is_minres
        np.testing.assert_array_equal(got.get_dimensions(), ref.get_dimensions())
        np.testing.assert_array_equal(np.asarray(got.get_filtrations()), np.asarray(ref.get_filtrations()))
        assert [b.tolist() for b in got.get_boundaries()] == [b.tolist() for b in ref.get_boundaries()]


@pytest.mark.parametrize("output_type", [None, "slicer"])
def test_without_reduce_degrees_slicers_pass_through(output_type):
    s = mp.Slicer(_cycle())
    (out,) = FilteredComplexPreprocess(output_type=output_type).fit_transform([s])
    assert out is s
