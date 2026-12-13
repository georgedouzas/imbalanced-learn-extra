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

    For each class to oversample, the sampler fits a clone of the generator on the real texts of the class and clones
    of the filters on the embeddings of all real texts, and asks the generator, round after round, for the texts the
    class still misses. A candidate is kept only when every filter predicts 1 for it, and is then passed to
    `partial_fit` of the filters that have it. The rounds stop when the sampling strategy is met, after `max_rounds`,
    or when the generators spend their LLM call budget.

    Args:
        generator:
            A scikit-learn estimator with `fit(X, y)` on the real texts of a class and `sample(n_samples)` returning a
            list of new texts of the class, such as `PromptGenerator`.

        embedder:
            A callable taking a sequence of texts and returning their embeddings, one row per text.

        filters:
            The filters a candidate must pass, each a scikit-learn estimator with `fit(X, y)` on the embeddings of the
            real texts and whether each is of the class, and `predict(X)` returning 1 to accept a candidate and -1 to
            reject it. If `None`, `NoveltyFilter` with its default parameters, which rejects near duplicates only. Add
            `FidelityFilter` or `SupportFilter` when the generator often writes off-label or off-topic texts. An empty
            list accepts every candidate.

        sampling_strategy:
            Sampling information to resample the data set, as in imbalanced-learn's oversamplers.

        max_rounds:
            The largest number of times the generator is asked for the texts still missing per class.

        random_state:
            Control the randomization of the algorithm. It seeds the generators when their own `random_state` is
            `None`.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, the random number generator is the `RandomState` instance used by `np.random`.

    Attributes:
        sampling_strategy_ (dict):
            Dictionary containing the information to sample the dataset. The keys correspond to the class labels from
            which to sample and the values are the number of samples to sample.

        generators_ (dict):
            The fitted clone of the generator for each oversampled class.

        filters_ (dict):
            The fitted clones of the filters for each oversampled class.

        history_ (list):
            One dict per evaluated candidate, with its `text`, `class`, `round`, whether it was `accepted`, and the
            `reason` of a rejection, the class name of the filter that rejected it.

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
        'generator': [HasMethods(['fit', 'sample'])],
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

    def _rejection(self: Self, embedding: npt.NDArray[np.floating[Any]], target_class: Hashable) -> str | None:
        """Return the class name of the first filter that rejects the candidate, or `None`."""
        rejecting = (filter_ for filter_ in self.filters_[target_class] if filter_.predict(embedding[None, :])[0] == -1)
        return next((type(filter_).__name__ for filter_ in rejecting), None)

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
                self._missing[target_class] -= 1
                for filter_ in self.filters_[target_class]:
                    if hasattr(filter_, 'partial_fit'):
                        filter_.partial_fit(embedding[None, :])

    def _run_round(self: Self, round_: int) -> None:
        """Ask the generator of each class for the texts the class still misses and filter them."""
        for target_class, n_missing in self._missing.items():
            if not n_missing or target_class in self._exhausted:
                continue
            generator = self.generators_[target_class]
            try:
                candidates = check_strings(generator, generator.sample(n_missing))
            except CallBudgetExhaustedError:
                self._exhausted.add(target_class)
                continue
            self._filter(candidates, target_class, round_)

    def _generate(self: Self) -> str | None:
        """Run the rounds, and return why they stopped before the strategy was met, or `None`."""
        for round_ in range(self.max_rounds):
            if all(not n_missing or label in self._exhausted for label, n_missing in self._missing.items()):
                break
            self._run_round(round_)
        if not any(self._missing.values()):
            return None
        if any(self._missing[label] for label in self._exhausted):
            return 'the LLM call budget was spent'
        return f'{self.max_rounds} rounds were run'

    def _fit_resample(
        self: Self,
        X: npt.NDArray[np.object_],
        y: npt.NDArray[Any],
    ) -> tuple[npt.NDArray[np.object_], npt.NDArray[Any]]:
        random_state = check_random_state(self.random_state)
        embeddings = embed(self.embedder, X)
        filters = [NoveltyFilter()] if self.filters is None else self.filters
        self._missing = {label: n for label, n in self.sampling_strategy_.items() if n > 0}
        self.generators_ = {}
        self.filters_ = {}
        for label in self._missing:
            is_class = y == label
            generator = seed_unseeded(clone(self.generator), random_state)
            self.generators_[label] = generator.fit(X[is_class], y[is_class])
            self.filters_[label] = [clone(filter_).fit(embeddings, is_class) for filter_ in filters]
        self.history_: list[dict[str, Any]] = []
        self._accepted: dict[Any, list[str]] = {label: [] for label in self._missing}
        self._exhausted: set[Any] = set()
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
