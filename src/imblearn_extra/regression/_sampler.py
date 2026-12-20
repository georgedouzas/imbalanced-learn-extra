"""Compute the relevance of a continuous target, and convert any oversampler into a regression oversampler."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from numbers import Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsRegressor
from sklearn.utils import _safe_indexing
from sklearn.utils._param_validation import HasMethods, Interval, StrOptions
from sklearn.utils.validation import check_is_fitted

from .._types import FeatureLike, FloatArray, IntArray, RandomStateLike, RelevanceCallable, SamplingStrategyLike
from ._base import BaseRegressionOverSampler, BaseRelevance


def _side_relevance(y: FloatArray, median: float, adjacent: float) -> FloatArray:
    """Return the relevance on one side of the median, a cubic Hermite step with zero slopes from 0 to 1."""
    if adjacent == median:
        return (y != median).astype(float)
    t = np.clip((y - median) / (adjacent - median), 0, 1)
    return t**2 * (3 - 2 * t)


def _make_bins(y: FloatArray, is_rare: np.ndarray) -> tuple[IntArray, FloatArray]:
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


def _parent_targets(y: FloatArray, parents: IntArray, distances: FloatArray) -> FloatArray:
    """Return the average of the parent targets weighted by the inverse distance of each parent."""
    first, second = y[parents[:, 0]], y[parents[:, 1]]
    total = distances.sum(axis=1)
    weighted = (distances[:, 1] * first + distances[:, 0] * second) / np.where(total > 0, total, 1)
    return np.where(total > 0, weighted, (first + second) / 2)


class BoxPlotRelevance(BaseRelevance):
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

    def _fit(self: Self, y: FloatArray) -> None:
        """Learn the median and the adjacent values of the extremes of the target."""
        q1, median, q3 = np.percentile(y, [25, 50, 75])
        iqr = q3 - q1
        lower = y[y >= q1 - 1.5 * iqr].min()
        upper = y[y <= q3 + 1.5 * iqr].max()
        self.median_ = float(median)
        self.lower_ = float(lower) if self.extremes in ('both', 'lower') and lower > y.min() else None
        self.upper_ = float(upper) if self.extremes in ('both', 'upper') and upper < y.max() else None

    def _transform(self: Self, y: FloatArray) -> FloatArray:
        """Return the relevance of each target value with the fitted control points."""
        relevance = np.zeros_like(y)
        if self.upper_ is not None:
            is_upper = y > self.median_
            relevance[is_upper] = _side_relevance(y[is_upper], self.median_, self.upper_)
        if self.lower_ is not None:
            is_lower = y < self.median_
            relevance[is_lower] = _side_relevance(y[is_lower], self.median_, self.lower_)
        return relevance


class RegressionOverSampler(BaseRegressionOverSampler):
    """Convert any oversampler into a regression oversampler.

    For a continuous target, the sampler computes the relevance of each target value, marks as rare the samples with
    relevance at least `relevance_threshold`, and cuts the target into bins: bin 0 holds the normal samples, and each
    region of consecutive rare values forms a rare bin, labeled 1, 2, and so on by increasing target. A clone of the
    oversampler resamples the bins as classes, and each synthetic sample gets a continuous target. When the fitted
    oversampler records the two samples each synthetic sample comes from, in `parents_` and `parent_distances_` as
    [`GeometricSMOTE`][imblearn_extra.classification.smote.GeometricSMOTE] does, the target is the average of
    their targets weighted by inverse distance. Otherwise, a clone of `regressor` fitted on the real samples of the bin
    predicts it, clipped to the target range of the bin.

    A one-dimensional target of float dtype with more than two distinct values is continuous, even when its values are
    whole numbers. Any other target holds class labels, which are passed to the oversampler unchanged, with
    `sampling_strategy` set on its clone when it is not `None`.

    The input is passed to the oversampler without conversion, so any data type the oversampler accepts can be
    resampled, provided the regressor accepts it too.

    Args:
        oversampler:
            An imbalanced-learn oversampler with a `sampling_strategy` parameter.

        sampling_strategy:
            The sampling strategy. For class labels, `None` keeps the sampling strategy of the oversampler. For a
            continuous target, the normal bin is the majority class.

            - When `None`, `'auto'`, or `'not majority'`, every rare bin is brought to the size of the normal bin.
            - When `float`, every rare bin is brought to this fraction of the size of the normal bin.
            - When `str`, `dict`, or callable, it has the meaning of imbalanced-learn's sampling strategy, with the bin
            labels as classes.

        relevance:
            The relevance of the target values, in [0, 1]. An estimator with `fit` and `transform`, such as
            [`BoxPlotRelevance`][imblearn_extra.regression.BoxPlotRelevance], is cloned and fitted on the target the
            sampler receives, so wrap a fitted one in scikit-learn's `FrozenEstimator` to keep the rare values of the
            target it was fitted on, for example across cross-validation folds. A function takes the target values
            and returns their relevance. When `None`, `BoxPlotRelevance(extremes)` is used.

        extremes:
            The extremes of the default relevance, `'both'`, `'upper'`, or `'lower'`.

        relevance_threshold:
            The minimum relevance of a rare sample.

        regressor:
            A scikit-learn regressor that predicts the targets of synthetic samples when the oversampler records no
            parents. When `None`, `KNeighborsRegressor(n_neighbors=2, weights='distance')` is used.

        random_state:
            Control the randomization of the algorithm. It seeds the clone of the oversampler when its own
            `random_state` is `None`.

    Attributes:
        oversampler_ (imblearn.over_sampling.base.BaseOverSampler):
            The fitted clone of the oversampler.

        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per bin, or per class for class labels.

        relevance_ (numpy.ndarray):
            The relevance of each target value. Set for continuous targets only.

        bins_ (numpy.ndarray):
            The minimum and maximum target of each bin, one row per bin label. Set for continuous targets only.

        regressors_ (dict[int, sklearn.base.BaseEstimator]):
            The fitted clones of the regressor per rare bin, empty when the oversampler records parents. Set for
            continuous targets only.

    Examples:
        >>> import numpy as np
        >>> from imblearn.over_sampling import SMOTE
        >>> from imblearn_extra.regression import RegressionOverSampler
        >>> rng = np.random.RandomState(0)
        >>> X = rng.normal(size=(200, 2))
        >>> y = np.exp(X[:, 0] + rng.normal(size=200))
        >>> sampler = RegressionOverSampler(SMOTE(), extremes='upper', random_state=0)
        >>> X_res, y_res = sampler.fit_resample(X, y)
        >>> sampler.sampling_strategy_
        {1: 140}
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseRegressionOverSampler._parameter_constraints,
        'relevance': [HasMethods(['fit', 'transform']), callable, None],
        'extremes': [StrOptions({'both', 'upper', 'lower'})],
        'relevance_threshold': [Interval(Real, 0, 1, closed='right')],
        'regressor': [HasMethods(['fit', 'predict']), None],
    }

    def __init__(
        self: Self,
        oversampler: BaseOverSampler,
        sampling_strategy: SamplingStrategyLike | None = None,
        relevance: BaseEstimator | RelevanceCallable | None = None,
        extremes: str = 'both',
        relevance_threshold: float = 0.8,
        regressor: BaseEstimator | None = None,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(oversampler=oversampler, sampling_strategy=sampling_strategy, random_state=random_state)
        self.relevance = relevance
        self.extremes = extremes
        self.relevance_threshold = relevance_threshold
        self.regressor = regressor

    def _relevance(self: Self, y: FloatArray) -> FloatArray:
        """Return the relevance of each target value and check it lies in [0, 1]."""
        if self.relevance is None or hasattr(self.relevance, 'transform'):
            estimator = BoxPlotRelevance(self.extremes) if self.relevance is None else clone(self.relevance)
            try:
                check_is_fitted(estimator)
            except NotFittedError:
                estimator.fit(y)
            relevance = np.asarray(estimator.transform(y), dtype=float)
        else:
            relevance = np.asarray(self.relevance(y), dtype=float)
        if relevance.shape != y.shape or not np.all((relevance >= 0) & (relevance <= 1)):
            error_msg = 'The relevance function must return one value in [0, 1] per target value.'
            raise ValueError(error_msg)
        return relevance

    def _discretize(self: Self, y: FloatArray) -> IntArray:
        """Return the bin of each target value, one rare bin per region of consecutive relevant values."""
        self.relevance_ = self._relevance(y)
        is_rare = self.relevance_ >= self.relevance_threshold
        if not is_rare.any() or is_rare.all():
            error_msg = (
                'No target value is rare. Lower `relevance_threshold`.'
                if not is_rare.any()
                else 'Every target value is rare. Raise `relevance_threshold`.'
            )
            raise ValueError(error_msg)
        bins, self.bins_ = _make_bins(y, is_rare)
        return bins

    def _synthetic_targets(
        self: Self,
        X: FeatureLike,
        y: FloatArray,
        bins: IntArray,
        X_new: FeatureLike,
        bins_new: IntArray,
    ) -> FloatArray:
        """Return the targets of the synthetic samples, from their parents or predicted per bin."""
        self.regressors_: dict[int, BaseEstimator] = {}
        parents = getattr(self.oversampler_, 'parents_', None)
        distances = getattr(self.oversampler_, 'parent_distances_', None)
        if parents is not None and distances is not None and len(parents) == bins_new.size:
            return _parent_targets(y, parents, distances)
        y_new = np.empty(bins_new.size)
        regressor = KNeighborsRegressor(n_neighbors=2, weights='distance') if self.regressor is None else self.regressor
        for label in np.unique(bins_new):
            low, high = self.bins_[label]
            is_new = np.flatnonzero(bins_new == label)
            if low == high:
                y_new[is_new] = low
                continue
            in_bin = np.flatnonzero(bins == label)
            self.regressors_[int(label)] = clone(regressor).fit(_safe_indexing(X, in_bin), y[in_bin])
            predictions = self.regressors_[int(label)].predict(_safe_indexing(X_new, is_new))
            y_new[is_new] = np.clip(predictions, low, high)
        return y_new
