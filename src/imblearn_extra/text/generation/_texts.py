"""Validate texts and their embeddings."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ...errors import InvalidOutputError

Embedder = Callable[[Sequence[str]], npt.ArrayLike]


def check_texts(X: object) -> npt.NDArray[np.object_]:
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


def embed(embedder: Embedder, texts: Sequence[str] | npt.NDArray[np.object_]) -> npt.NDArray[np.floating[Any]]:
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
