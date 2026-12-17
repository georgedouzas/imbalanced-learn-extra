"""Oversample text classification data with a pluggable generator and shared filters."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Hashable
from numbers import Integral, Real
from typing import Any, ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from sklearn.base import BaseEstimator, clone
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...._types import Array, Embedder, FeatureArray, FloatArray, ObjectArray, RandomStateLike
from ....errors import CallBudgetExhaustedError
from ....utils import is_conditional, seed_unseeded
from ..._base import BaseIterativeOverSampler
from .._base import BaseTextOverSampler, embed
from ..llm import check_strings
from ._base import BaseFilter
from ._filters import FidelityFilter, NoveltyFilter, proxy_classifier

MIN_NORM = 1e-12


def _diversity(embeddings: FloatArray) -> float:
    """Return one minus the mean cosine similarity of every pair of embeddings, or zero for fewer than two."""
    if len(embeddings) < 2:  # noqa: PLR2004
        return 0.0
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(MIN_NORM)
    similarities = normalized @ normalized.T
    return float(1 - similarities[np.triu_indices(len(embeddings), k=1)].mean())


class TextOverSampler(BaseTextOverSampler, BaseIterativeOverSampler):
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
            generator has a `refine(feedback)` method, as `PromptGenerator` has, the sampler asks it in each round for
            as many texts as its `round_size(n_samples)` returns, when it has that method too, and sends it the feedback
            of the round: the recall of the class on its held-out texts by a proxy classifier, the classifier of the
            first `FidelityFilter` or a balanced logistic regression, retrained on the other real texts and the texts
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

    _unmet_hint: ClassVar[str] = 'Increase `max_rounds` or `max_calls`, or loosen the filters.'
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

    def _proxy(self: Self) -> BaseEstimator:
        """Return the proxy classifier of the feedback, the classifier of the first fidelity filter by default."""
        filters = [] if self.filters is None else self.filters
        fidelity = next((filter_ for filter_ in filters if isinstance(filter_, FidelityFilter)), None)
        return proxy_classifier(None if fidelity is None else fidelity.classifier)

    def _rejection(self: Self, embedding: FloatArray, label: Hashable) -> str | None:
        """Return the name of the first filter that rejects the candidate, or `None`."""
        rejecting = (filter_ for filter_ in self.filters_[label] if filter_.predict(embedding[None, :])[0] == -1)
        return next((type(filter_).__name__ for filter_ in rejecting), None)

    def _filter(self: Self, candidates: list[str], label: Hashable, n_missing: int, round_: int) -> list[str]:
        """Record the candidates until none is missing, and return those every filter accepts."""
        accepted: list[str] = []
        if not candidates:
            return accepted
        for text, embedding in zip(candidates, embed(self.embedder, candidates), strict=True):
            if len(accepted) == n_missing:
                break
            reason = self._rejection(embedding, label)
            self.history_.append(
                {'text': text, 'class': label, 'round': round_, 'accepted': reason is None, 'reason': reason},
            )
            if reason is not None:
                continue
            accepted.append(text)
            for filter_ in self.filters_[label]:
                if hasattr(filter_, 'partial_fit'):
                    filter_.partial_fit(embedding[None, :])
        return accepted

    def _is_refined(self: Self, label: Hashable) -> bool:
        """Return whether the generator of the class receives feedback on held-out texts."""
        return label in self.validation_indices_ and callable(getattr(self.generators_[label], 'refine', None))

    def _candidates(self: Self, label: Hashable, n_missing: int) -> list[str]:
        """Return new texts of the generator of the class, as many as it writes per round when it is refined."""
        generator = self.generators_[label]
        n_requested = n_missing
        if self._is_refined(label) and hasattr(generator, 'round_size'):
            n_requested = generator.round_size(n_missing)
        if is_conditional(generator):
            return check_strings(generator, generator.sample(n_requested, y=label))
        return check_strings(generator, generator.sample(n_requested))

    def _feedback(
        self: Self,
        X: ObjectArray,
        y: Array,
        embeddings: FloatArray,
        label: Hashable,
        round_: int,
    ) -> dict[str, Any]:
        """Return the feedback of a round for a class, from its held-out texts and the decisions of the filters."""
        records = [entry for entry in self.history_ if entry['round'] == round_ and entry['class'] == label]
        accepted = [entry['text'] for entry in records if entry['accepted']]
        accepted_embeddings = embed(self.embedder, accepted) if accepted else embeddings[:0]
        seen = np.ones(y.size, dtype=bool)
        seen[np.concatenate(list(self.validation_indices_.values()))] = False
        X_train = np.vstack([embeddings[seen], accepted_embeddings])
        y_train = np.concatenate([y[seen] == label, np.ones(len(accepted), dtype=bool)])
        indices = self.validation_indices_[label]
        hits = np.asarray(self._proxy().fit(X_train, y_train).predict(embeddings[indices]), dtype=bool)
        return {
            'class': label,
            'round': round_,
            'recall': float(hits.mean()),
            'misclassified': [str(text) for text in X[indices][~hits]],
            'rejected': [(record['text'], record['reason']) for record in records if not record['accepted']],
            'n_candidates': len(records),
            'n_accepted': len(accepted),
            'diversity': _diversity(accepted_embeddings),
        }

    def _sample_round(
        self: Self,
        X: FeatureArray,
        y: Array,
        missing: dict[Any, int],
        round_: int,
        random_state: np.random.RandomState,
        round_params: dict[str, Any],
    ) -> tuple[FeatureArray, Array]:
        """Ask the generators that have calls left for the missing texts, filter them, and send the feedback."""
        embeddings, exhausted = round_params['embeddings'], round_params['exhausted']
        active = [label for label in missing if label not in exhausted]
        if not active:
            raise CallBudgetExhaustedError
        accepted: dict[Any, list[str]] = {}
        for label in active:
            try:
                candidates = self._candidates(label, missing[label])
            except CallBudgetExhaustedError:
                exhausted.add(label)
                candidates = []
            accepted[label] = self._filter(candidates, label, missing[label], round_)
        for label in filter(self._is_refined, active):
            feedback = self._feedback(X, y, embeddings, label, round_)
            self.feedback_.setdefault(label, []).append(feedback)
            self.generators_[label].refine(feedback)
        texts = [text for label in active for text in accepted[label]]
        labels = [label for label in active for _ in accepted[label]]
        return np.array(texts, dtype=object), np.array(labels, dtype=y.dtype)

    def _fit_generators(
        self: Self,
        X: ObjectArray,
        y: Array,
        labels: list[Any],
        random_state: np.random.RandomState,
    ) -> dict[Any, Any]:
        """Return the generator of each class, fitted on the texts that are not held out."""
        seen = np.ones(y.size, dtype=bool)
        for indices in self.validation_indices_.values():
            seen[indices] = False
        if is_conditional(self.generator):
            return dict.fromkeys(labels, seed_unseeded(clone(self.generator), random_state).fit(X[seen], y[seen]))
        generators = {}
        for label in labels:
            rows = seen & (y == label)
            generators[label] = seed_unseeded(clone(self.generator), random_state).fit(X[rows], y[rows])
        return generators

    def _fit_resample(self: Self, X: ObjectArray, y: Array) -> tuple[ObjectArray, Array]:
        """Fit the generators and the filters of each class, and refill each class with the accepted texts."""
        random_state = check_random_state(self.random_state)
        embeddings = embed(self.embedder, X)
        filters = [NoveltyFilter()] if self.filters is None else self.filters
        labels = [label for label, n_samples in self.sampling_strategy_.items() if n_samples > 0]
        self.validation_indices_ = self._hold_out(y, self.validation_size, random_state)
        self.generators_ = self._fit_generators(X, y, labels, random_state)
        self.filters_ = {label: [clone(filter_).fit(embeddings, y == label) for filter_ in filters] for label in labels}
        self.history_: list[dict[str, Any]] = []
        self.feedback_: dict[Any, list[dict[str, Any]]] = {}
        X_rounds, y_rounds = self._refill(
            X,
            y,
            self.sampling_strategy_,
            self.max_rounds,
            random_state,
            {'embeddings': embeddings, 'exhausted': set()},
        )
        X_new, y_new = np.concatenate([X[:0], *X_rounds]), np.concatenate([y[:0], *y_rounds])
        by_class = [index for label in labels for index in np.flatnonzero(y_new == label)]
        return np.concatenate([X, X_new[by_class]]), np.concatenate([y, y_new[by_class]])
