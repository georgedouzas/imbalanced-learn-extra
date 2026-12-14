"""Test the relevance and the binning of continuous targets."""

import numpy as np
import pytest
from imblearn.over_sampling import RandomOverSampler
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.utils._param_validation import InvalidParameterError

from imblearn_extra.regression import BoxPlotRelevance, RegressionOverSampler

Y = np.concatenate([[-30.0, -20.0], np.linspace(-5, 5, 21), [20.0, 30.0]])
Y_WITHOUT_OUTLIERS = np.linspace(-5, 5, 21)
MEDIAN = 0.0
ADJACENT = 5.0
HALFWAY = 2.5
OUTLIER = 20.0
X = Y.reshape(-1, 1)
LOWER_RARE, UPPER_RARE = [0, 1], [23, 24]
N_NORMAL = 21


def outlier_relevance(y):
    """Return relevance 1 for the outliers and 0 for the other values."""
    return (np.abs(y) >= OUTLIER).astype(float)


def test_relevance_both_extremes():
    """Test that the median has relevance 0 and the values beyond the adjacent values relevance 1."""
    relevance = BoxPlotRelevance('both').fit_transform(Y)
    assert relevance[Y == MEDIAN] == 0
    assert np.all(relevance[np.abs(Y) >= ADJACENT] == 1)
    assert np.all((relevance >= 0) & (relevance <= 1))


@pytest.mark.parametrize(('extremes', 'other_side'), [('upper', Y < MEDIAN), ('lower', Y > MEDIAN)])
def test_relevance_one_extreme(extremes, other_side):
    """Test that the values on the other side of the median have relevance 0."""
    relevance = BoxPlotRelevance(extremes).fit_transform(Y)
    assert np.all(relevance[other_side] == 0)
    assert relevance[~other_side].max() == 1


def test_relevance_hermite_step():
    """Test that the relevance is a cubic Hermite step with zero slopes from the median to the adjacent value."""
    relevance = BoxPlotRelevance('upper').fit_transform(Y)
    assert relevance[Y == HALFWAY] == pytest.approx(0.5)


def test_relevance_without_outliers():
    """Test that a side of the median without values beyond its adjacent value is not extreme."""
    relevance = BoxPlotRelevance('both').fit(Y_WITHOUT_OUTLIERS)
    assert relevance.lower_ is None
    assert relevance.upper_ is None
    assert np.all(relevance.transform(Y_WITHOUT_OUTLIERS) == 0)


@pytest.mark.parametrize(
    ('extremes', 'lower', 'upper'),
    [('both', -ADJACENT, ADJACENT), ('upper', None, ADJACENT), ('lower', -ADJACENT, None)],
)
def test_fitted_control_points(extremes, lower, upper):
    """Test that fit learns the median and the adjacent values of the extremes in use."""
    relevance = BoxPlotRelevance(extremes).fit(Y)
    assert relevance.median_ == MEDIAN
    assert relevance.lower_ == lower
    assert relevance.upper_ == upper


def test_transform_uses_fitted_control_points():
    """Test that a subset without outliers gets the relevance its values have in the fitted target."""
    relevance = BoxPlotRelevance().fit(Y)
    is_subset = np.abs(Y) <= ADJACENT
    assert np.array_equal(relevance.transform(Y[is_subset]), relevance.transform(Y)[is_subset])
    assert relevance.transform(Y[is_subset]).max() == 1


def test_unfitted_and_cloned():
    """Test that transform requires a fit and that a clone keeps the parameters only."""
    relevance = BoxPlotRelevance('upper')
    with pytest.raises(NotFittedError):
        relevance.transform(Y)
    cloned = clone(relevance.fit(Y))
    assert cloned.get_params() == {'extremes': 'upper'}
    assert not hasattr(cloned, 'median_')


def test_invalid_extremes():
    """Test that an unknown extreme is rejected."""
    with pytest.raises(InvalidParameterError):
        BoxPlotRelevance('middle').fit(Y)


def test_bins_by_increasing_target():
    """Test that the normal samples form bin 0 and each region of rare values a bin, by increasing target."""
    sampler = RegressionOverSampler(RandomOverSampler(random_state=0), relevance=outlier_relevance)
    sampler.fit_resample(X, Y)
    assert sampler.bins_.tolist() == [[-5, 5], [-30, -20], [20, 30]]
    assert sampler.sampling_strategy_ == {1: N_NORMAL - 2, 2: N_NORMAL - 2}
    drawn = sampler.oversampler_.sample_indices_[Y.size :]
    assert set(drawn) == {*LOWER_RARE, *UPPER_RARE}
    assert np.isin(drawn, LOWER_RARE).sum() == N_NORMAL - 2
