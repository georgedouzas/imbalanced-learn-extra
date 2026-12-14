"""Oversample texts in the embedding space of a frozen encoder."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from sklearn.base import BaseEstimator, clone
from sklearn.utils import Tags, check_consistent_length, check_random_state
from sklearn.utils._param_validation import HasMethods

from ...._types import Array, Embedder, FloatArray, ObjectArray, RandomStateLike, TargetLike
from ....utils import seed_unseeded
from ..generation._texts import check_texts, embed


class EmbeddingOverSampler(BaseOverSampler):
    """Oversample texts in the embedding space of a frozen encoder, and return embeddings.

    The sampler embeds the texts with `embedder` and resamples the embeddings with a numeric `oversampler`, so that
    SMOTE, Geometric SMOTE, Simplicial SMOTE, and the other numeric oversamplers apply to text. It returns the original
    and synthetic embeddings with their labels, a training set for a classifier head on the frozen encoder. An
    imbalanced-learn pipeline skips samplers when it predicts, so in a pipeline embed the texts with a transformer, such
    as `FunctionTransformer(embedder)`, and follow it with the numeric oversampler itself. To obtain texts instead, use
    `TextOverSampler` with an `InterpolationGenerator`.

    Args:
        embedder:
            A callable taking a sequence of texts and returning their embeddings, one row per text.

        oversampler:
            A numeric oversampler of imbalanced-learn or of this library. If `None`, `SMOTE` with its default
            parameters. Its sampling strategy is replaced by the sampler's.

        sampling_strategy:
            Sampling information to resample the data set, as in imbalanced-learn's oversamplers.

        random_state:
            Seed the oversampler when its own `random_state` is `None`.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, the random number generator is the `RandomState` instance used by `np.random`.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            Number of embeddings to generate for each class.

        oversampler_ (imblearn.over_sampling.base.BaseOverSampler):
            The fitted oversampler.

    Examples:
        >>> import numpy as np
        >>> from collections import Counter
        >>> from imblearn.over_sampling import SMOTE
        >>> from imblearn_extra.classification.text.embedding import EmbeddingOverSampler
        >>> vocabulary = ['good', 'great', 'bad', 'poor']
        >>> def embedder(texts):
        ...     return np.array([[text.split().count(word) for word in vocabulary] for text in texts], dtype=float)
        >>> texts = ['good good', 'great', 'good great', 'bad', 'poor', 'bad bad', 'poor bad', 'bad poor', 'poor poor']
        >>> sampler = EmbeddingOverSampler(embedder, SMOTE(k_neighbors=2), random_state=0)
        >>> embeddings, labels = sampler.fit_resample(texts, [1, 1, 1, 0, 0, 0, 0, 0, 0])
        >>> embeddings.shape, sorted(Counter(labels).items())
        ((12, 4), [(0, 6), (1, 6)])
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'embedder': [callable],
        'oversampler': [HasMethods(['fit_resample']), None],
    }

    def __init__(
        self: Self,
        embedder: Embedder,
        oversampler: BaseEstimator | None = None,
        sampling_strategy: dict[int, int] | str | float = 'auto',
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.embedder = embedder
        self.oversampler = oversampler
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare that the sampler takes a one-dimensional sequence of texts instead of a feature matrix."""
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.string = True
        tags.input_tags.sparse = False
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

    def fit_resample(self: Self, X: npt.ArrayLike, y: TargetLike) -> tuple[FloatArray, Array]:
        """Embed the texts and resample the embeddings.

        Args:
            X:
                The texts, as a one-dimensional sequence of strings.

            y:
                The class of each text.

        Returns:
            The original and synthetic embeddings, and their labels.
        """
        return super().fit_resample(check_texts(X), y)

    def _fit_resample(self: Self, X: ObjectArray, y: Array) -> tuple[FloatArray, Array]:
        """Resample the embeddings with the oversampler, with the sampler's strategy."""
        random_state = check_random_state(self.random_state)
        embeddings = embed(self.embedder, X)
        counts = {label: int(np.sum(y == label)) for label in np.unique(y)}
        strategy = {label: counts[label] + n_samples for label, n_samples in self.sampling_strategy_.items()}
        oversampler = SMOTE() if self.oversampler is None else clone(self.oversampler)
        oversampler = seed_unseeded(oversampler, random_state).set_params(sampling_strategy=strategy)
        self.oversampler_ = oversampler
        X_resampled, y_resampled = oversampler.fit_resample(embeddings, y)
        return np.asarray(X_resampled, dtype=float), np.asarray(y_resampled)
