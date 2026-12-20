"""Share the validation of the relevances and the resampling of a continuous target by bins."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from numbers import Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_sampling_strategy
from sklearn.base import BaseEstimator, clone
from sklearn.utils import Tags, _safe_indexing, check_consistent_length, check_random_state, column_or_1d, get_tags
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.validation import _num_samples, check_array, check_is_fitted

from .._types import Array, FeatureLike, FloatArray, IntArray, RandomStateLike, SamplingStrategyLike, TargetLike
from ..utils import seed_estimator

MAX_LABEL_VALUES = 2


class BaseRelevance(BaseEstimator, metaclass=ABCMeta):
    """Validate the target of a relevance, which tells how rare each target value is.

    A subclass implements `_fit` and `_transform`.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {}

    @abstractmethod
    def _fit(self: Self, y: FloatArray) -> None:
        """Learn the relevance from the validated target."""

    @abstractmethod
    def _transform(self: Self, y: FloatArray) -> FloatArray:
        """Return the relevance of each validated target value."""

    def _check_target(self: Self, y: TargetLike) -> FloatArray:
        """Return the target as a one-dimensional array of floats."""
        target: FloatArray = column_or_1d(check_array(y, ensure_2d=False, input_name='y'), dtype=float)
        return target

    def fit(self: Self, y: TargetLike) -> Self:
        """Learn the relevance from the target.

        Args:
            y:
                The target values.

        Returns:
            The fitted relevance.
        """
        self._validate_params()
        self._fit(self._check_target(y))
        return self

    def transform(self: Self, y: TargetLike) -> FloatArray:
        """Return the relevance of each target value.

        Args:
            y:
                The target values.

        Returns:
            The relevance of each value, in [0, 1].
        """
        check_is_fitted(self)
        return self._transform(self._check_target(y))

    def fit_transform(self: Self, y: TargetLike) -> FloatArray:
        """Learn the relevance from the target and return the relevance of each of its values.

        Args:
            y:
                The target values.

        Returns:
            The relevance of each value, in [0, 1].
        """
        return self.fit(y).transform(y)


class BaseRegressionOverSampler(BaseOverSampler, metaclass=ABCMeta):
    """Resample the bins of a continuous target as classes with a wrapped oversampler.

    A subclass implements `_discretize`, which cuts the target into bins, where bin 0 holds the normal samples, and
    `_synthetic_targets`, which gives continuous targets to the synthetic samples. Class labels go to the oversampler
    unchanged.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'sampling_strategy': [*BaseOverSampler._parameter_constraints['sampling_strategy'], None],
        'oversampler': [HasMethods(['fit_resample'])],
    }

    @abstractmethod
    def __init__(
        self: Self,
        oversampler: BaseOverSampler,
        sampling_strategy: SamplingStrategyLike | None,
        random_state: RandomStateLike,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.oversampler = oversampler
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Take the input tags of the oversampler."""
        tags = super().__sklearn_tags__()
        tags.input_tags = get_tags(self.oversampler).input_tags
        return tags

    @abstractmethod
    def _discretize(self: Self, y: FloatArray) -> IntArray:
        """Return the bin of each target value, 0 for the normal samples."""

    @abstractmethod
    def _synthetic_targets(
        self: Self,
        X: FeatureLike,
        y: FloatArray,
        bins: IntArray,
        X_new: FeatureLike,
        bins_new: IntArray,
    ) -> FloatArray:
        """Return the targets of the synthetic samples, given the real samples and the bins of both."""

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

    def _resample_continuous(self: Self, X: FeatureLike, y: FloatArray) -> tuple[FeatureLike, FloatArray]:
        """Resample the bins of a continuous target and give continuous targets to the synthetic samples."""
        bins = self._discretize(y)
        self.sampling_strategy_ = self._bin_sampling_strategy(bins)
        counts = np.bincount(bins)
        targets = {label: int(counts[label]) + n_samples for label, n_samples in self.sampling_strategy_.items()}
        self.oversampler_ = seed_estimator(clone(self.oversampler), check_random_state(self.random_state))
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
        self.oversampler_ = seed_estimator(clone(self.oversampler), check_random_state(self.random_state))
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
