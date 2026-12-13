"""Oversample text classification data with a pluggable generator and shared filters."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Callable, Hashable, Sequence
from numbers import Integral
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from sklearn.base import BaseEstimator, clone
from sklearn.utils import Tags, check_consistent_length, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...errors import CallBudgetExhaustedError
from ...utils import check_strings, seed_unseeded
from ._filters import BaseFilter, NoveltyFilter
from ._texts import check_texts, embed


class TextOverSampler(BaseOverSampler):
    """Oversample text classification data with new texts written by a generator and kept by filters.

    The sampler embeds the real texts, fits the generator on them, and asks it, round after round, for the texts each
    class still misses. A candidate is kept only when every filter accepts it. The rounds stop when the sampling
    strategy is met, after `max_rounds`, or when the generator spends its LLM call budget.

    Args:
        generator:
            A scikit-learn estimator with `fit(X, y)` on the real texts and `generate(target_class, n_samples)`
            returning a list of strings, such as `PromptGenerator`.

        embedder:
            A callable taking a sequence of texts and returning their embeddings, one row per text.

        filters:
            The filters a candidate must pass. If `None`, `NoveltyFilter` with its default parameters, which rejects
            near duplicates only. Add `FidelityFilter` or `SupportFilter` when the generator often writes off-label or
            off-topic texts. An empty list accepts every candidate.

        sampling_strategy:
            Sampling information to resample the data set, as in imbalanced-learn's oversamplers.

        max_rounds:
            The largest number of times the generator is asked for the texts still missing per class.

        random_state:
            Control the randomization of the algorithm. It seeds the generator when its own `random_state` is `None`.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, the random number generator is the `RandomState` instance used by `np.random`.

    Attributes:
        sampling_strategy_ (dict):
            Dictionary containing the information to sample the dataset. The keys correspond to the class labels from
            which to sample and the values are the number of samples to sample.

        generator_ (BaseEstimator):
            The fitted clone of the generator.

        filters_ (list):
            The fitted clones of the filters.

        history_ (list):
            One dict per evaluated candidate, with its `text`, `class`, `round`, whether it was `accepted`, and the
            `reason` of a rejection.

    Examples:
        >>> from collections import Counter
        >>> import numpy as np
        >>> from imblearn_extra.text.generation import PromptGenerator, TextOverSampler
        >>> texts = ['good movie', 'great film', 'nice plot', 'fine acting', 'awful movie', 'bad film']
        >>> labels = [1, 1, 1, 1, 0, 0]
        >>> def embedder(texts):
        ...     return np.array([[len(text), text.count('o')] for text in texts], dtype=float)
        >>> def llm(prompt, n_samples):
        ...     return [f'poor film number {index}' for index in range(n_samples)]
        >>> sampler = TextOverSampler(PromptGenerator(llm), embedder, filters=[], random_state=0)
        >>> texts_resampled, labels_resampled = sampler.fit_resample(texts, labels)
        >>> sorted(Counter(labels_resampled).items())
        [(0, 4), (1, 4)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'generator': [HasMethods(['fit', 'generate'])],
        'embedder': [callable],
        'filters': [list, None],
        'max_rounds': [Interval(Integral, 1, None, closed='left')],
    }

    def __init__(
        self: Self,
        generator: BaseEstimator,
        embedder: Callable[[Sequence[str]], npt.ArrayLike],
        filters: list[BaseFilter] | None = None,
        sampling_strategy: dict[int, int] | str | float = 'auto',
        max_rounds: int = 10,
        random_state: np.random.RandomState | int | None = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.generator = generator
        self.embedder = embedder
        self.filters = filters
        self.max_rounds = max_rounds
        self.random_state = random_state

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
        y: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.object_], npt.NDArray[Any], bool]:
        """Validate the texts and the labels."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        texts = check_texts(X)
        check_consistent_length(texts, y)
        return texts, np.asarray(y), binarize_y

    def _rejection(
        self: Self,
        embedding: npt.NDArray[np.floating[Any]],
        target_class: Hashable,
    ) -> str | None:
        """Return the reason of the first filter that rejects the candidate, or `None`."""
        accepted = np.asarray(self._accepted_embeddings[target_class]).reshape(-1, embedding.size)
        reasons = (filter_.reject(embedding[None, :], target_class, accepted) for filter_ in self.filters_)
        return next((reason for reason in reasons if reason is not None), None)

    def _filter(self: Self, candidates: list[str], target_class: Hashable, round_: int) -> None:
        """Keep the candidates that pass every filter, until the class misses no text."""
        if not candidates:
            return
        for text, embedding in zip(candidates, embed(self.embedder, candidates), strict=True):
            if not self._missing[target_class]:
                return
            reason = self._rejection(embedding, target_class)
            self.history_.append(
                {'text': text, 'class': target_class, 'round': round_, 'accepted': reason is None, 'reason': reason},
            )
            if reason is None:
                self._accepted[target_class].append(text)
                self._accepted_embeddings[target_class].append(embedding)
                self._missing[target_class] -= 1

    def _run_round(self: Self, round_: int) -> None:
        """Ask the generator for the texts each class still misses and filter them."""
        for target_class, n_missing in self._missing.items():
            if n_missing:
                candidates = check_strings(self.generator_, self.generator_.generate(target_class, n_missing))
                self._filter(candidates, target_class, round_)

    def _generate(self: Self) -> str | None:
        """Run the rounds, and return why they stopped before the strategy was met, or `None`."""
        for round_ in range(self.max_rounds):
            if not any(self._missing.values()):
                return None
            try:
                self._run_round(round_)
            except CallBudgetExhaustedError:
                return 'the LLM call budget was spent'
        return f'{self.max_rounds} rounds were run' if any(self._missing.values()) else None

    def _fit_resample(
        self: Self,
        X: npt.NDArray[np.object_],
        y: npt.NDArray[Any],
    ) -> tuple[npt.NDArray[np.object_], npt.NDArray[Any]]:
        random_state = check_random_state(self.random_state)
        embeddings = embed(self.embedder, X)
        self.generator_ = seed_unseeded(clone(self.generator), random_state).fit(X, y)
        filters = [NoveltyFilter()] if self.filters is None else self.filters
        self.filters_ = [clone(filter_).fit(embeddings, y) for filter_ in filters]
        self.history_: list[dict[str, Any]] = []
        self._missing = {label: n for label, n in self.sampling_strategy_.items() if n > 0}
        self._accepted: dict[Any, list[str]] = {label: [] for label in self._missing}
        self._accepted_embeddings: dict[Any, list[npt.NDArray[np.floating[Any]]]] = {
            label: [] for label in self._missing
        }
        stop_reason = self._generate()
        if stop_reason is not None:
            obtained = ', '.join(f'{label}: {len(texts)}' for label, texts in self._accepted.items())
            msg = (
                f'The sampling strategy was not met because {stop_reason}. Texts obtained per class: {{{obtained}}}. '
                'Increase `max_rounds` or `max_calls`, or loosen the filters.'
            )
            warnings.warn(msg, UserWarning, stacklevel=2)
        synthetic = [(text, label) for label, texts in self._accepted.items() for text in texts]
        X_new = np.array([text for text, _ in synthetic], dtype=object)
        y_new = np.array([label for _, label in synthetic], dtype=y.dtype)
        return np.concatenate([X, X_new]), np.concatenate([y, y_new])
