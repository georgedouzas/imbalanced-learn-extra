"""Share the validation of the filters of the text oversampler."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, _fit_context
from sklearn.utils.validation import check_is_fitted, validate_data

from ...._types import BoolArray, FloatArray, IntArray, TargetLike


class BaseFilter(BaseEstimator, metaclass=ABCMeta):
    """The base class of the filters of `TextOverSampler`.

    A filter is fitted on the embeddings of the real texts and a target that is true for the texts of the class it
    judges candidates for. Like a scikit-learn outlier detector, its `predict` returns 1 for a candidate it accepts and
    -1 for one it rejects. Subclass it to write a custom filter.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {}

    @abstractmethod
    def _fit(self: Self, X: FloatArray, y: BoolArray) -> Self:
        """Fit the filter on validated embeddings and class membership."""

    @abstractmethod
    def _predict(self: Self, X: FloatArray) -> BoolArray:
        """Return whether each validated candidate is accepted."""

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: npt.ArrayLike, y: TargetLike) -> Self:
        """Fit the filter on the embeddings of the real texts.

        Args:
            X:
                The embeddings of the real texts.

            y:
                Whether each real text is of the class the filter judges candidates for.

        Returns:
            The fitted filter.
        """
        X_array, y_array = validate_data(self, X, y)
        return self._fit(X_array, y_array.astype(bool))

    def predict(self: Self, X: npt.ArrayLike) -> IntArray:
        """Return 1 for each candidate the filter accepts and -1 for each it rejects.

        Args:
            X:
                The embeddings of the candidates.

        Returns:
            The prediction of each candidate.
        """
        check_is_fitted(self)
        X_array = validate_data(self, X, reset=False)
        return np.where(self._predict(X_array), 1, -1)
