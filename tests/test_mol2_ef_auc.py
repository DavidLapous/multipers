"""Regression tests for the cutoff averaging in ``multipers.data.MOL2.EF_AUC``.

With ``N`` test columns, EF_AUC averages one score per cutoff ``i = 1, ..., N``.
"""

import numpy as np
import pytest

pytest.importorskip("MDAnalysis")

from multipers.data.MOL2 import EF_AUC, EF_from_distance_matrix, theorical_max_EF  # noqa: E402

LABELS = np.array([True, False, False])
# Tie-free rows: argsort ranks the labels as [T, F, F] and [F, T, F].
ROW_A = [0.0, 1.0, 2.0]
ROW_B = [1.0, 0.0, 2.0]


@pytest.mark.parametrize(
    "distances",
    [np.array(ROW_B), np.array([ROW_B])],
    ids=["vector", "one_row_matrix"],
)
def test_ef_auc_single_anchor_includes_last_cutoff(distances):
    # Scores at cutoffs 1, 2, 3: 0, 1, 1.
    assert EF_AUC(distances, LABELS) == pytest.approx(2 / 3)


def test_ef_auc_two_independent_anchors():
    # Mean scores at cutoffs 1, 2, 3: 1/2, 1, 1.
    assert EF_AUC(np.array([ROW_A, ROW_B]), LABELS) == pytest.approx(5 / 6)


@pytest.mark.parametrize("rows", [[ROW_B], [ROW_A, ROW_B]], ids=["B", "A_B"])
def test_ef_auc_invariant_under_equal_row_duplication(rows):
    distances = np.array(rows)
    duplicated = np.vstack([distances, distances])
    assert EF_AUC(duplicated, LABELS) == pytest.approx(EF_AUC(distances, LABELS))


def test_ef_auc_anchored_prefixes():
    distances = np.array([[0., 1., 2., 3.], [1., 0., 3., 2.]])
    labels = np.array([True, True, False, False])
    assert EF_AUC(distances, labels, anchors_in_test=1) == pytest.approx(3 / 4)


def test_theoretical_max_matches_best_ef():
    labels = np.array([False, True, True, False, False, False])
    distances = np.array([[3., 0., 1., 2., 4., 5.]])
    expected = EF_from_distance_matrix(distances, labels, alpha=.5, anchors_in_test=False)
    assert theorical_max_EF(distances, labels, alpha=.5) == pytest.approx(expected)
