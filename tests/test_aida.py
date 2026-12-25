import numpy as np
import multipers as mp
import multipers._aida_interface as _aida_interface
import multipers._mpfree_interface as _mpfree_interface
import multipers.ops as mpo
from joblib import Parallel, delayed
from multipers.point_measure import add_sms
from multipers.tests import random_st
from multipers.tests import assert_sm
import pytest

mpfree_flag = _mpfree_interface.available()
pytestmark = pytest.mark.skipif(
    not _aida_interface.available(), reason="AIDA backend unavailable."
)


@pytest.mark.parametrize(
    "grades",
    [
        [[1, 0], [0, 1]],
        [[0, 1], [1, 0]],
        [[0, 0], [0, 0]],
    ],
    ids=["colex", "lex", "equal"],
)
def test_free_decomposition_without_sorting_preserves_generator_grades(grades):
    s = mp.Slicer(return_type_only=True)(
        [[] for _ in grades],
        np.zeros(len(grades), dtype=np.int32),
        np.asarray(grades, dtype=np.float64).reshape(-1, 2),
    )
    s.minpres_degree = 0
    summands = mpo.aida(s, sort=False)
    actual_grades = []
    for summand in summands:
        assert np.asarray(summand.get_dimensions()).tolist() == [0]
        assert [list(boundary) for boundary in summand.get_boundaries()] == [[]]
        actual_grades.extend(map(tuple, summand.get_filtrations()))
    assert sorted(actual_grades) == sorted(map(tuple, grades))



def test_indecomposable():
    B = [[], [], [0, 1]]
    D = [7, 7, 8]
    F = [[0, 1], [1, 0], [2, 2]]

    # an indecomposable
    s = mp.Slicer(return_type_only=True)(B, D, F)
    s.minpres_degree = 7
    s = s.to_colexical()
    s2 = mpo.aida(s)
    assert len(s2) == 1
    s2 = s2[0].to_colexical()
    assert s == s2


@pytest.mark.skipif(
    not mpfree_flag,
    reason="Skipped test because the mpfree backend is unavailable.",
)
def test_equality():
    st = random_st()
    degree = 1
    s = mp.Slicer(st).minpres(degree)
    (sm1,) = mp.signed_measure(s, degree=degree, invariant="hilbert")
    s_ = mpo.aida(s)
    sms = Parallel(n_jobs=-1, backend="threading")(
        delayed(
            lambda x: mp.signed_measure(
                x.minpres(degree), degree=degree, invariant="hilbert"
            )[0]
        )(x)
        for x in s_
    )
    sm2 = add_sms(sms)
    assert_sm(sm1, sm2, exact=False, max_error=1e-10, reg=0)
