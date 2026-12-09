import numpy as np
import pytest

from multipers.array_api import numpy as npapi
from multipers.filtrations.density import KDE


@pytest.mark.parametrize("bandwidth", [1.0, 0.5])
def test_integer_gaussian_kde_keeps_fractional_queries(bandwidth):
    x = np.array([[0], [2]])
    y = np.array([[0.5]])
    expected = np.exp(-0.5 * ((x[:, 0] - 0.5) / bandwidth) ** 2)
    expected /= np.sqrt(2 * np.pi) * bandwidth
    kde = KDE(implementation="dense", bandwidth=bandwidth, api=npapi).fit(x)
    for override in (None, x):
        np.testing.assert_allclose(kde.score_samples(y, X=override), [expected.mean()])
        kernel = kde.score_samples(y, X=override, return_kernel=True)
        np.testing.assert_allclose(np.asarray(kernel).ravel(), expected)

    floating = x.astype(np.float32)
    assert kde.fit(floating).X is floating
