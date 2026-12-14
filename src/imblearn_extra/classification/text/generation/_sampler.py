"""Oversample text classification data with a pluggable generator and shared filters."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Hashable
from numbers import Integral, Real
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_target_type
from sklearn.base import BaseEstimator, clone
from sklearn.utils import Tags, check_consistent_length, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...._types import Array, BoolArray, Embedder, FloatArray, IntArray, ObjectArray, RandomStateLike, TargetLike
from ....errors import CallBudgetExhaustedError
from ....utils import check_strings, is_conditional, seed_unseeded
from ._filters import BaseFilter, FidelityFilter, NoveltyFilter, proxy_classifier
from ._texts import check_texts, embed


class TextOverSampler(BaseOverSampler):
    """Oversample text classification data with new texts written by a generator and kept by filters.

    For each class to oversample, the sampler fits a clone of the generator on the real texts of the class and clones
    of the filters on the embeddings of all real texts. A conditional generator, whose `sample` takes `y`, is instead
    fitted once on the real texts of every class and asked for the texts of each class with `y`. The sampler asks the
    generators, round after round, for the texts each class still misses. A candidate is kept only when every filter
    predicts 1 for it, and is then passed to `partial_fit` of the filters that have it. The rounds stop when the
    sampling strategy is met, after `max_rounds`, or when the generators spend their LLM call budget.

    Args:
        generator:
            A scikit-learn estimator with `fit(X, y)` on the real texts of a class and `sample(n_samples)` returning a
            list of new texts of the class, such as `PromptGenerator`, or a conditional one with `fit(X, y)` on the
            real texts of every class and `sample(n_samples, y)` returning new texts of class `y`, such as
            `InterpolationGenerator`. A conditional generator shares one LLM call budget across the classes.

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

        validation_size:
            The share of the real texts of each class to oversample held out from its generator. When set, and the
            generator has the private `_refine` of `PromptGenerator`, the sampler sends it the feedback of each round:
            the recall of the class on its held-out texts by a proxy classifier, the classifier of the first
            `FidelityFilter` or a balanced logistic regression, retrained on the other real texts and the texts
            accepted in the round, the held-out texts it missed, the rejected candidates with the filter that
            rejected each, and the acceptance and diversity of the round. The split happens inside `fit_resample`, so
            it does not leak in a cross-validated pipeline. If `None`, every real text reaches the generator.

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

        validation_indices_ (dict):
            The indices of the held-out real texts of each class to oversample, empty without `validation_size`.

        feedback_ (dict):
            The feedback of each round per class, as sent to the generator.

        history_ (list):
            One dict per evaluated candidate, with its `text`, `class`, `round`, whether it was `accepted`, and the
            `reason` of a rejection, the class name of the filter that rejected it.

    Examples:
        >>> from collections import Counter
        >>> import numpy as np
        >>> from imblearn_extra.classification.text.generation import PromptGenerator, TextOverSampler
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
        'validation_size': [Interval(Real, 0, 1, closed='neither'), None],
    }

    def __init__(
        self: Self,
        generator: BaseEstimator,
        embedder: Embedder,
        filters: list[BaseFilter] | None = None,
        sampling_strategy: dict[int, int] | str | float = 'auto',
        max_rounds: int = 10,
        validation_size: float | None = None,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.generator = generator
        self.embedder = embedder
        self.filters = filters
        self.max_rounds = max_rounds
        self.validation_size = validation_size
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
        y: TargetLike,
    ) -> tuple[ObjectArray, Array, bool]:
        """Validate the texts and the labels."""
        y, binarize_y = check_target_type(y, indicate_one_vs_all=True)
        texts = check_texts(X)
        check_consistent_length(texts, y)
        return texts, np.asarray(y), binarize_y

    def _rejection(self: Self, embedding: FloatArray, target_class: Hashable) -> str | None:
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
            self._ran.add(target_class)
            n_requested = n_missing
            if target_class in self.validation_indices_ and hasattr(generator, '_round_size'):
                n_requested = generator._round_size(n_missing)
            try:
                samples = (
                    generator.sample(n_requested, y=target_class)
                    if is_conditional(generator)
                    else generator.sample(n_requested)
                )
                candidates = check_strings(generator, samples)
            except CallBudgetExhaustedError:
                self._exhausted.add(target_class)
                continue
            self._filter(candidates, target_class, round_)

    def _split(self: Self, y: Array, random_state: np.random.RandomState) -> BoolArray:
        """Hold out real texts of each class to oversample, and return which texts are held out."""
        self.validation_indices_: dict[Any, IntArray] = {}
        held_out = np.zeros(y.size, dtype=bool)
        if self.validation_size is None:
            return held_out
        for label in self._missing:
            indices = np.flatnonzero(y == label)
            n_held_out = min(indices.size - 1, max(1, round(self.validation_size * indices.size)))
            if n_held_out < 1:
                continue
            chosen = np.sort(random_state.permutation(indices)[:n_held_out])
            self.validation_indices_[label] = chosen
            held_out[chosen] = True
        return held_out

    def _proxy(self: Self) -> BaseEstimator:
        """Return the proxy classifier of the feedback, the classifier of the first fidelity filter by default."""
        filters = [] if self.filters is None else self.filters
        fidelity = next((filter_ for filter_ in filters if isinstance(filter_, FidelityFilter)), None)
        return proxy_classifier(None if fidelity is None else fidelity.classifier)

    def _feedback(self: Self, label: Hashable, round_: int) -> dict[str, Any]:
        """Return the feedback of a round for a class, from its held-out texts and the decisions of the filters."""
        records = [entry for entry in self.history_ if entry['round'] == round_ and entry['class'] == label]
        accepted = [entry['text'] for entry in records if entry['accepted']]
        kept = ~self._held_out
        X_train = self._embeddings[kept]
        y_train = self._y[kept] == label
        if accepted:
            accepted_embeddings = embed(self.embedder, accepted)
            X_train = np.vstack([X_train, accepted_embeddings])
            y_train = np.concatenate([y_train, np.ones(len(accepted), dtype=bool)])
        indices = self.validation_indices_[label]
        predicted = np.asarray(self._proxy().fit(X_train, y_train).predict(self._embeddings[indices]), dtype=bool)
        diversity = 0.0
        if len(accepted) > 1:
            normalized = accepted_embeddings / np.linalg.norm(accepted_embeddings, axis=1, keepdims=True).clip(1e-12)
            similarities = normalized @ normalized.T
            diversity = float(1 - similarities[np.triu_indices(len(accepted), k=1)].mean())
        return {
            'class': label,
            'round': round_,
            'recall': float(predicted.mean()),
            'misclassified': [str(text) for text in self._X[indices][~predicted]],
            'rejected': [(entry['text'], entry['reason']) for entry in records if not entry['accepted']],
            'n_candidates': len(records),
            'n_accepted': len(accepted),
            'diversity': diversity,
        }

    def _send_feedback(self: Self, round_: int) -> None:
        """Send the feedback of the round to the generators that refine, when texts are held out."""
        for label in self._ran:
            generator = self.generators_[label]
            if not hasattr(generator, '_refine') or label not in self.validation_indices_:
                continue
            feedback = self._feedback(label, round_)
            self.feedback_.setdefault(label, []).append(feedback)
            generator._refine(feedback)

    def _generate(self: Self) -> str | None:
        """Run the rounds, and return why they stopped before the strategy was met, or `None`."""
        for round_ in range(self.max_rounds):
            if all(not n_missing or label in self._exhausted for label, n_missing in self._missing.items()):
                break
            self._ran: set[Any] = set()
            self._run_round(round_)
            self._send_feedback(round_)
        if not any(self._missing.values()):
            return None
        if any(self._missing[label] for label in self._exhausted):
            return 'the LLM call budget was spent'
        return f'{self.max_rounds} rounds were run'

    def _fit_resample(
        self: Self,
        X: ObjectArray,
        y: Array,
    ) -> tuple[ObjectArray, Array]:
        random_state = check_random_state(self.random_state)
        embeddings = embed(self.embedder, X)
        filters = [NoveltyFilter()] if self.filters is None else self.filters
        self._missing = {label: n for label, n in self.sampling_strategy_.items() if n > 0}
        self._held_out = self._split(y, random_state)
        self._X, self._y, self._embeddings = X, y, embeddings
        self.feedback_: dict[Any, list[dict[str, Any]]] = {}
        self.generators_ = {}
        self.filters_ = {}
        shared = None
        if is_conditional(self.generator):
            shared = seed_unseeded(clone(self.generator), random_state).fit(X[~self._held_out], y[~self._held_out])
        for label in self._missing:
            is_class = y == label
            seen = is_class & ~self._held_out
            if shared is None:
                self.generators_[label] = seed_unseeded(clone(self.generator), random_state).fit(X[seen], y[seen])
            else:
                self.generators_[label] = shared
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
