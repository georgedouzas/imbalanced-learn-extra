"""Compute the relevance of continuous target values and cut the target into rare and normal bins."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import ClassVar, Self

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_array, column_or_1d
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import check_is_fitted

from .._types import FloatArray, IntArray, TargetLike


def _side_relevance(y: FloatArray, median: float, adjacent: float) -> FloatArray:
    """Return the relevance on one side of the median, a cubic Hermite step with zero slopes from 0 to 1."""
    if adjacent == median:
        return (y != median).astype(float)
    t = np.clip((y - median) / (adjacent - median), 0, 1)
    return t**2 * (3 - 2 * t)


class BoxPlotRelevance(BaseEstimator):
    """Compute the relevance of continuous target values with the automatic box-plot method of Ribeiro (2011).

    The relevance is 0 at the median and 1 at and beyond the adjacent values of the box plot, the most extreme values
    within 1.5 interquartile ranges of the quartiles. Between them, it follows a piecewise cubic Hermite interpolation
    with zero slopes at the control points. As in the `phi.control` function of the UBL R package, a side of the median
    is extreme only when the fitted target has values beyond its adjacent value, so a side without outliers gets
    relevance 0.

    The control points are learned by `fit` and used by `transform`, so a relevance fitted on the whole target gives
    every subset of it, such as a cross-validation fold, the relevance it has in the whole target. Wrap it in
    scikit-learn's `FrozenEstimator` to pass it fitted to
    [`RegressionOverSampler`][imblearn_extra.regression.RegressionOverSampler].

    Args:
        extremes:
            The extremes to make relevant, `'both'`, `'upper'`, or `'lower'`. Values on the other side of the median
            get relevance 0.

    Attributes:
        median_ (float):
            The median of the fitted target.

        lower_ (float | None):
            The lower adjacent value of the fitted target, or `None` when the lower side is not extreme.

        upper_ (float | None):
            The upper adjacent value of the fitted target, or `None` when the upper side is not extreme.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.regression import BoxPlotRelevance
        >>> y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 30.0])
        >>> relevance = BoxPlotRelevance(extremes='upper').fit(y)
        >>> relevance.median_, relevance.lower_, relevance.upper_
        (4.5, None, 8.0)
        >>> relevance.transform(np.array([4.5, 6.25, 8.0, 30.0]))
        array([0. , 0.5, 1. , 1. ])
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'extremes': [StrOptions({'both', 'upper', 'lower'})],
    }

    def __init__(self: Self, extremes: str = 'both') -> None:
        self.extremes = extremes

    def fit(self: Self, y: TargetLike) -> Self:
        """Learn the median and the adjacent values of the extremes of the target.

        Args:
            y:
                The target values.

        Returns:
            The fitted relevance.
        """
        self._validate_params()
        target: FloatArray = column_or_1d(check_array(y, ensure_2d=False, input_name='y'), dtype=float)
        q1, median, q3 = np.percentile(target, [25, 50, 75])
        iqr = q3 - q1
        lower = target[target >= q1 - 1.5 * iqr].min()
        upper = target[target <= q3 + 1.5 * iqr].max()
        self.median_ = float(median)
        self.lower_ = float(lower) if self.extremes in ('both', 'lower') and lower > target.min() else None
        self.upper_ = float(upper) if self.extremes in ('both', 'upper') and upper < target.max() else None
        return self

    def transform(self: Self, y: TargetLike) -> FloatArray:
        """Return the relevance of each target value with the fitted control points.

        Args:
            y:
                The target values.

        Returns:
            The relevance of each value, in [0, 1].
        """
        check_is_fitted(self)
        target: FloatArray = column_or_1d(check_array(y, ensure_2d=False, input_name='y'), dtype=float)
        relevance = np.zeros_like(target)
        if self.upper_ is not None:
            is_upper = target > self.median_
            relevance[is_upper] = _side_relevance(target[is_upper], self.median_, self.upper_)
        if self.lower_ is not None:
            is_lower = target < self.median_
            relevance[is_lower] = _side_relevance(target[is_lower], self.median_, self.lower_)
        return relevance

    def fit_transform(self: Self, y: TargetLike) -> FloatArray:
        """Learn the control points of the target and return the relevance of each of its values.

        Args:
            y:
                The target values.

        Returns:
            The relevance of each value, in [0, 1].
        """
        return self.fit(y).transform(y)


def make_bins(y: FloatArray, is_rare: np.ndarray) -> tuple[IntArray, FloatArray]:
    """Label each sample with its bin and return the target range of each bin.

    The normal samples form bin 0. Rare values that are consecutive when the target is sorted form one rare bin, and
    the rare bins are labeled 1, 2, and so on by increasing target.

    Args:
        y:
            The target values.

        is_rare:
            Whether each sample is rare.

    Returns:
        The bin of each sample, and the minimum and maximum target of each bin, one row per bin label.
    """
    values = np.unique(y)
    rare_values = np.isin(values, y[is_rare]) & ~np.isin(values, y[~is_rare])
    starts = rare_values & ~np.concatenate([[False], rare_values[:-1]])
    value_bins = np.where(rare_values, np.cumsum(starts), 0)
    bins = value_bins[np.searchsorted(values, y)]
    ranges = np.array([[y[bins == label].min(), y[bins == label].max()] for label in range(value_bins.max() + 1)])
    return bins, ranges
