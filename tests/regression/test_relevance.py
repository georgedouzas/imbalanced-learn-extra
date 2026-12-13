"""Test the relevance and the binning of continuous targets."""

import numpy as np
import pytest

from imblearn_extra.regression._relevance import box_plot_relevance, make_bins

Y = np.concatenate([[-30.0, -20.0], np.linspace(-5, 5, 21), [20.0, 30.0]])
MEDIAN = 0.0
ADJACENT = 5.0
HALFWAY = 2.5
OUTLIER = 20.0


def test_relevance_both_extremes():
    """Test that the median has relevance 0 and the values beyond the adjacent values relevance 1."""
    relevance = box_plot_relevance(Y, 'both')
    assert relevance[Y == MEDIAN] == 0
    assert np.all(relevance[np.abs(Y) >= ADJACENT] == 1)
    assert np.all((relevance >= 0) & (relevance <= 1))


@pytest.mark.parametrize(('extremes', 'other_side'), [('upper', Y < MEDIAN), ('lower', Y > MEDIAN)])
def test_relevance_one_extreme(extremes, other_side):
    """Test that the values on the other side of the median have relevance 0."""
    relevance = box_plot_relevance(Y, extremes)
    assert np.all(relevance[other_side] == 0)
    assert relevance[~other_side].max() == 1


def test_relevance_hermite_step():
    """Test that the relevance is a cubic Hermite step with zero slopes from the median to the adjacent value."""
    relevance = box_plot_relevance(Y, 'upper')
    assert relevance[Y == HALFWAY] == pytest.approx(0.5)


def test_relevance_without_outliers():
    """Test that a side of the median without values beyond its adjacent value gets relevance 0."""
    relevance = box_plot_relevance(np.linspace(-5, 5, 21), 'both')
    assert np.all(relevance == 0)


def test_bins_by_increasing_target():
    """Test that the normal samples form bin 0 and each region of rare values a bin, by increasing target."""
    bins, ranges = make_bins(Y, np.abs(Y) >= OUTLIER)
    assert bins.tolist() == [1, 1] + [0] * 21 + [2, 2]
    assert ranges.tolist() == [[-5, 5], [-30, -20], [20, 30]]
