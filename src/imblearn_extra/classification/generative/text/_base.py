"""Validate texts and their embeddings, and hold the bases of the text filters, generators, and oversamplers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from sklearn.base import BaseEstimator, _fit_context
from sklearn.utils import Tags, check_consistent_length, check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from ...._types import (
    Array,
    BoolArray,
    EmbedderCallable,
    FloatArray,
    IntArray,
    ObjectArray,
    RandomStateLike,
    TargetLike,
)
from ....errors import InvalidOutputError


def check_texts(X: object) -> ObjectArray:
    """Return the texts as a one-dimensional object array, or raise when they are not a sequence of strings.

    Args:
        X:
            The texts.

    Returns:
        The texts as a one-dimensional object array.

    Raises:
        ValueError: If the texts are not a one-dimensional sequence of strings.
    """
    texts = np.asarray(X, dtype=object)
    if texts.ndim == 1 and all(isinstance(text, str) for text in texts):
        return texts
    error_msg = (
        'The input must be a one-dimensional sequence of strings, such as a list of texts or a pandas Series. '
        f'Got an array of shape {texts.shape} instead.'
    )
    raise ValueError(error_msg)


def embed(embedder: EmbedderCallable, texts: Sequence[str] | ObjectArray) -> FloatArray:
    """Embed the texts, or raise when the embedder does not return one row per text.

    Args:
        embedder:
            The callable that embeds a sequence of texts.

        texts:
            The texts to embed.

    Returns:
        The embeddings, one row per text.

    Raises:
        InvalidOutputError: If the embedder does not return one row per text.
    """
    embeddings = np.asarray(embedder(list(texts)), dtype=float)
    if embeddings.ndim == 2 and embeddings.shape[0] == len(texts):  # noqa: PLR2004
        return embeddings
    error_msg = (
        f'The embedder {embedder!r} must return an array of shape (n_texts, n_features). Got shape '
        f'{embeddings.shape} for {len(texts)} texts instead.'
    )
    raise InvalidOutputError(error_msg)


class TextInputMixin:
    """Declare that an estimator takes a one-dimensional sequence of texts instead of a feature matrix."""

    def __sklearn_tags__(self: Self) -> Tags:
        """Set the input tags of texts."""
        tags = super().__sklearn_tags__()  # type: ignore[misc]  # defined by the estimator the mixin is used with
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        return tags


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


class BaseTextGenerator(TextInputMixin, BaseEstimator, metaclass=ABCMeta):
    """Validate the real texts and hold the random state of a generator of texts.

    A subclass implements `_fit` and has a `sample` method, whose `y` argument, if any, makes it conditional.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {'random_state': ['random_state']}
    random_state: RandomStateLike

    @abstractmethod
    def _fit(self: Self, y: Array) -> None:
        """Fit the generator to the texts in `texts_` and their classes."""

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: npt.ArrayLike, y: TargetLike) -> Self:
        """Fit the generator on real texts.

        Args:
            X:
                The real texts, as a one-dimensional sequence of strings.

            y:
                The class of each real text.

        Returns:
            The fitted generator.
        """
        self.texts_ = check_texts(X)
        self.random_state_ = check_random_state(self.random_state)
        self._fit(np.asarray(y))
        return self


class BaseTextOverSampler(TextInputMixin, BaseOverSampler):
    """Take a one-dimensional sequence of texts as the input of an oversampler."""

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the sampler takes neither sparse data nor a DataFrame."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        tags.input_tags.dataframe = False
        return tags

    def _check_X_y(  # noqa: N802
        self: Self,
        X: npt.ArrayLike,
        y: TargetLike,
    ) -> tuple[ObjectArray, Array, bool]:
        """Validate the texts and the labels."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        texts = check_texts(X)
        check_consistent_length(texts, y)
        return texts, np.asarray(y), binarize_y
