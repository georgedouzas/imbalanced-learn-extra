"""Convert any oversampler into a regression oversampler."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from numbers import Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_sampling_strategy
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsRegressor
from sklearn.utils import Tags, _safe_indexing, check_consistent_length, check_random_state, get_tags
from sklearn.utils._param_validation import HasMethods, Interval, StrOptions
from sklearn.utils.validation import _num_samples, check_array, check_is_fitted

from .._types import Array, FeatureLike, FloatArray, IntArray, RandomStateLike, Relevance, TargetLike
from ..utils import seed_unseeded
from ._relevance import BoxPlotRelevance, make_bins

MAX_LABEL_VALUES = 2


def _parent_targets(y: FloatArray, parents: IntArray, distances: FloatArray) -> FloatArray:
    """Return the average of the parent targets weighted by the inverse distance of each parent."""
    first, second = y[parents[:, 0]], y[parents[:, 1]]
    total = distances.sum(axis=1)
    weighted = (distances[:, 1] * first + distances[:, 0] * second) / np.where(total > 0, total, 1)
    return np.where(total > 0, weighted, (first + second) / 2)


class RegressionOverSampler(BaseOverSampler):
    """Convert any oversampler into a regression oversampler.

    For a continuous target, the sampler computes the relevance of each target value, marks as rare the samples with
    relevance at least `relevance_threshold`, and cuts the target into bins: bin 0 holds the normal samples, and each
    region of consecutive rare values forms a rare bin, labeled 1, 2, and so on by increasing target. A clone of the
    oversampler resamples the bins as classes, and each synthetic sample gets a continuous target. When the fitted
    oversampler records the two samples each synthetic sample comes from, in `parents_` and `parent_distances_` as
    [`GeometricSMOTE`][imblearn_extra.classification.tabular.smote.GeometricSMOTE] does, the target is the average of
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
        **BaseOverSampler._parameter_constraints,
        'sampling_strategy': [*BaseOverSampler._parameter_constraints['sampling_strategy'], None],
        'oversampler': [HasMethods(['fit_resample'])],
        'relevance': [HasMethods(['fit', 'transform']), callable, None],
        'extremes': [StrOptions({'both', 'upper', 'lower'})],
        'relevance_threshold': [Interval(Real, 0, 1, closed='right')],
        'regressor': [HasMethods(['fit', 'predict']), None],
    }

    def __init__(
        self: Self,
        oversampler: BaseOverSampler,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] | None = None,
        relevance: BaseEstimator | Relevance | None = None,
        extremes: str = 'both',
        relevance_threshold: float = 0.8,
        regressor: BaseEstimator | None = None,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.oversampler = oversampler
        self.relevance = relevance
        self.extremes = extremes
        self.relevance_threshold = relevance_threshold
        self.regressor = regressor
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Take the input tags of the oversampler."""
        tags = super().__sklearn_tags__()
        tags.input_tags = get_tags(self.oversampler).input_tags
        return tags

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

    def _bin_sampling_strategy(self: Self, bins: IntArray) -> dict[int, int]:
        """Return the number of samples to generate per bin, with the normal bin as the majority."""
        counts = np.bincount(bins)
        if isinstance(self.sampling_strategy, Real) or self.sampling_strategy in (None, 'auto', 'not majority'):
            ratio = float(self.sampling_strategy) if isinstance(self.sampling_strategy, Real) else 1.0
            target = int(ratio * counts[0])
            return {label: max(target - int(counts[label]), 0) for label in range(1, counts.size)}
        return {
            int(label): n_samples
            for label, n_samples in check_sampling_strategy(self.sampling_strategy, bins, 'over-sampling').items()
        }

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

    def _resample_continuous(self: Self, X: FeatureLike, y: FloatArray) -> tuple[FeatureLike, FloatArray]:
        """Resample the bins of a continuous target and give continuous targets to the synthetic samples."""
        self.relevance_ = self._relevance(y)
        is_rare = self.relevance_ >= self.relevance_threshold
        if not is_rare.any() or is_rare.all():
            error_msg = (
                'No target value is rare. Lower `relevance_threshold`.'
                if not is_rare.any()
                else 'Every target value is rare. Raise `relevance_threshold`.'
            )
            raise ValueError(error_msg)
        bins, self.bins_ = make_bins(y, is_rare)
        self.sampling_strategy_ = self._bin_sampling_strategy(bins)
        counts = np.bincount(bins)
        targets = {label: int(counts[label]) + n_samples for label, n_samples in self.sampling_strategy_.items()}
        self.oversampler_ = seed_unseeded(clone(self.oversampler), check_random_state(self.random_state))
        self.oversampler_.set_params(sampling_strategy=targets)
        X_resampled, bins_resampled = self.oversampler_.fit_resample(X, bins)
        new = np.arange(bins.size, _num_samples(X_resampled))
        X_new, bins_new = _safe_indexing(X_resampled, new), np.asarray(bins_resampled)[new]
        y_new = self._synthetic_targets(X, y, bins, X_new, bins_new)
        return X_resampled, np.concatenate([y, y_new])

    def _fit_resample(self: Self, X: FeatureLike, y: TargetLike) -> tuple[FeatureLike, Array]:
        """Resample a continuous target by bins, or pass class labels to the oversampler."""
        check_consistent_length(X, y)
        y_array = np.asarray(y)
        if y_array.dtype.kind == 'f' and y_array.ndim == 1 and np.unique(y_array).size > MAX_LABEL_VALUES:
            return self._resample_continuous(X, check_array(y_array, ensure_2d=False, input_name='y'))
        self.oversampler_ = seed_unseeded(clone(self.oversampler), check_random_state(self.random_state))
        if self.sampling_strategy is not None:
            self.oversampler_.set_params(sampling_strategy=self.sampling_strategy)
        X_resampled, y_resampled = self.oversampler_.fit_resample(X, y)
        self.sampling_strategy_ = self.oversampler_.sampling_strategy_
        return X_resampled, y_resampled

    def fit_resample(self: Self, X: FeatureLike, y: TargetLike, **params: object) -> tuple[FeatureLike, Array]:
        """Resample the dataset.

        Args:
            X:
                The input data, of any type the oversampler accepts.

            y:
                The continuous target or the class labels.

            **params:
                Unused, kept for compatibility with imbalanced-learn.

        Returns:
            The original samples followed by the synthetic samples, and their targets.
        """
        self._validate_params()
        X_resampled, y_resampled = self._fit_resample(X, y)
        for attribute in ('n_features_in_', 'feature_names_in_'):
            if hasattr(self.oversampler_, attribute):
                setattr(self, attribute, getattr(self.oversampler_, attribute))
        return X_resampled, y_resampled

    def fit(self: Self, X: FeatureLike, y: TargetLike, **params: object) -> Self:
        """Fit the sampler by resampling the dataset.

        Args:
            X:
                The input data, of any type the oversampler accepts.

            y:
                The continuous target or the class labels.

            **params:
                Unused, kept for compatibility with imbalanced-learn.

        Returns:
            The fitted sampler.
        """
        self.fit_resample(X, y, **params)
        return self
