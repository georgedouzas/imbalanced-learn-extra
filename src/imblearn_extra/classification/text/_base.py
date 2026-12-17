"""Validate texts and their embeddings, and share the input of the text oversamplers."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from typing import Self

import numpy as np
import numpy.typing as npt
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from sklearn.utils import Tags, check_consistent_length

from ..._types import Array, Embedder, FloatArray, ObjectArray, TargetLike
from ...errors import InvalidOutputError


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


def embed(embedder: Embedder, texts: Sequence[str] | ObjectArray) -> FloatArray:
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


class BaseTextOverSampler(BaseOverSampler):
    """Take a one-dimensional sequence of texts as the input of an oversampler."""

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the sampler takes a one-dimensional sequence of texts instead of a feature matrix."""
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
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
