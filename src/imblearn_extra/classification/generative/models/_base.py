"""Share the validation and the random state of the generators."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from typing import ClassVar, Self

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state, get_tags
from sklearn.utils.validation import check_is_fitted, validate_data

from ...._types import Array, FeatureLike, FloatArray, RandomStateLike, TargetLike


class BaseGenerator(BaseEstimator, metaclass=ABCMeta):
    """Validate the input and hold the random state of a generator of synthetic samples.

    A subclass implements `_fit` and `_sample`.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {'random_state': ['random_state']}

    @abstractmethod
    def __init__(self: Self, random_state: RandomStateLike) -> None:
        self.random_state = random_state

    @abstractmethod
    def _fit(self: Self, X: FloatArray, y: Array | None, random_state: np.random.RandomState) -> None:
        """Fit the model to the validated data, where the classes are given only when the generator requires them."""

    @abstractmethod
    def _sample(self: Self, n_samples: int, y: object = None) -> FloatArray:
        """Return samples of the fitted model, of a class when the generator is conditional."""

    def fit(self: Self, X: FeatureLike, y: TargetLike | None = None) -> Self:
        """Fit the generator.

        Args:
            X:
                The input data.

            y:
                Ignored.

        Returns:
            The fitted generator.
        """
        self._validate_params()
        random_state = check_random_state(self.random_state)
        if get_tags(self).target_tags.required:
            X, y_valid = validate_data(self, X, y, dtype=np.float64)
            self._fit(X, y_valid, random_state)
        else:
            self._fit(validate_data(self, X, dtype=np.float64), None, random_state)
        self.random_state_ = random_state
        return self

    def sample(self: Self, n_samples: int) -> FloatArray:
        """Generate samples.

        Args:
            n_samples:
                The number of samples.

        Returns:
            The samples, on the scale of the input.
        """
        check_is_fitted(self)
        return self._sample(n_samples)
