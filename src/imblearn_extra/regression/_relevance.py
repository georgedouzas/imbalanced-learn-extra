"""Compute the relevance of continuous target values and cut the target into rare and normal bins."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np

from .._types import FloatArray, IntArray


def _side_relevance(y: FloatArray, median: float, adjacent: float) -> FloatArray:
    """Return the relevance on one side of the median, a cubic Hermite step with zero slopes from 0 to 1."""
    if adjacent == median:
        return (y != median).astype(float)
    t = np.clip((y - median) / (adjacent - median), 0, 1)
    return t**2 * (3 - 2 * t)


def box_plot_relevance(y: FloatArray, extremes: str = 'both') -> FloatArray:
    """Return the relevance of each target value with the automatic box-plot method of Ribeiro (2011).

    The relevance is 0 at the median and 1 at and beyond the adjacent values of the box plot, the most extreme values
    within 1.5 interquartile ranges of the quartiles. Between them, it follows a piecewise cubic Hermite interpolation
    with zero slopes at the control points. As in the `phi.control` function of the UBL R package, a side of the median
    is extreme only when it has values beyond its adjacent value, so a side without outliers gets relevance 0.

    Args:
        y:
            The target values.

        extremes:
            The extremes to make relevant, `'both'`, `'upper'`, or `'lower'`. Values on the other side of the median
            get relevance 0.

    Returns:
        The relevance of each value, in [0, 1].
    """
    q1, median, q3 = np.percentile(y, [25, 50, 75])
    iqr = q3 - q1
    lower = y[y >= q1 - 1.5 * iqr].min()
    upper = y[y <= q3 + 1.5 * iqr].max()
    relevance = np.zeros_like(y, dtype=float)
    if extremes in ('both', 'upper') and upper < y.max():
        is_upper = y > median
        relevance[is_upper] = _side_relevance(y[is_upper], median, upper)
    if extremes in ('both', 'lower') and lower > y.min():
        is_lower = y < median
        relevance[is_lower] = _side_relevance(y[is_lower], median, lower)
    return relevance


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
