"""Generate texts by oversampling their embeddings and decoding the synthetic points with an LLM."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Hashable, Sequence
from numbers import Integral, Real
from typing import Any, ClassVar, Self

import numpy as np
from imblearn.over_sampling import SMOTE
from joblib import Memory
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, clone
from sklearn.neighbors import NearestNeighbors
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted

from ...._types import Array, DecoderProtocol, EmbedderCallable, FloatArray, IntArray, LLMCallable, RandomStateLike
from ....errors import CallBudgetExhaustedError
from ....utils import SEED_BOUND
from ..llm import LLMMixin, check_template
from ._base import BaseTextGenerator, embed

MIN_WEIGHT = 1e-3
SUM_PENALTY = 1e3
DEFAULT_TEMPLATE = (
    'Write one new text that blends the texts below, taking from each in proportion to its weight, so that it reads '
    'like a real text of the same kind and copies none of them. Return only the new text.\n\n{parents}'
)
TEMPLATE_FIELDS = {'parents': '- (weight 1.00) text'}


def _convex_weights(target: FloatArray, vertices: FloatArray) -> FloatArray:
    """Return the non-negative weights, summing to one, whose combination of the vertices is closest to the target."""
    scale = SUM_PENALTY * max(1.0, float(np.abs(vertices).max(initial=0.0)))
    matrix = np.vstack([vertices.T, np.full(vertices.shape[0], scale)])
    weights, _ = nnls(matrix, np.append(target, scale))
    weights[weights < MIN_WEIGHT] = 0.0
    total = weights.sum()
    if total == 0:
        weights[np.argmin(np.linalg.norm(vertices - target, axis=1))] = 1.0
        return weights
    return weights / total


def _recover_parents(
    points: FloatArray,
    candidates: FloatArray,
    n_parents: int | None,
) -> list[tuple[IntArray, FloatArray]]:
    """Return the indices and weights of the candidates whose convex combination reproduces each point."""
    n_neighbors = candidates.shape[0] if n_parents is None else min(n_parents, candidates.shape[0])
    _, neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(candidates).kneighbors(points)
    parents = []
    for point, indices in zip(points, neighbors, strict=True):
        weights = _convex_weights(point, candidates[indices])
        kept = weights > 0
        order = np.argsort(indices[kept])
        parents.append((indices[kept][order], weights[kept][order]))
    return parents


class InterpolationPromptDecoder(LLMMixin, BaseEstimator):
    """Decode a synthetic embedding by asking an LLM for a text that blends the texts of its parents.

    `InterpolationGenerator` passes the texts of the real parents of a synthetic point and their interpolation weights.
    The prompt lists each parent with its weight and asks for one text combining them in those proportions. The LLM is
    reached only through the `llm` callable, within the call budget and the cache of the shared runtime.

    Args:
        llm:
            A callable taking a prompt and a number of responses and returning a list of strings. The first response is
            the decoded text.

        template:
            The prompt template, with the single field `{parents}`, which holds one line per parent with its weight.
            Another template raises `InvalidTemplateError`. If `None`, a default template asking
            for a blend of the parents.

        max_calls:
            The largest number of LLM calls. If `None`, there is no limit. Responses read from the cache cost no call.
            `InterpolationGenerator` clones the decoder, so the limit applies to each of its fits.

        memory:
            Used to cache the LLM responses, as in scikit-learn's `Pipeline`. By default, no caching is performed. If
            a string is given, it is the path to the caching directory.

    Attributes:
        n_calls_ (int):
            The number of LLM calls made so far.

    Examples:
        >>> from imblearn_extra.classification.generative.text import InterpolationPromptDecoder
        >>> def llm(prompt, n_samples):
        ...     return ['a fairly good movie']
        >>> decoder = InterpolationPromptDecoder(llm)
        >>> decoder.decode(['a good movie', 'a dull movie'], [0.7, 0.3])
        'a fairly good movie'
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **LLMMixin._parameter_constraints,
        'template': [str, None],
    }

    def __init__(
        self: Self,
        llm: LLMCallable,
        template: str | None = None,
        max_calls: int | None = None,
        memory: str | Memory | None = None,
    ) -> None:
        self.llm = llm
        self.template = template
        self.max_calls = max_calls
        self.memory = memory

    def prompt(self: Self, parents: Sequence[str], weights: Sequence[float]) -> str:
        """Return the prompt for the parents and their weights.

        Args:
            parents:
                The texts of the parents.

            weights:
                The interpolation weight of each parent.

        Returns:
            The prompt.
        """
        template = DEFAULT_TEMPLATE if self.template is None else self.template
        check_template(template, TEMPLATE_FIELDS)
        lines = '\n'.join(f'- (weight {weight:.2f}) {text}' for text, weight in zip(parents, weights, strict=True))
        return template.format(parents=lines)

    def decode(self: Self, parents: Sequence[str], weights: Sequence[float]) -> str:
        """Return a text blending the parents in the proportions of their weights.

        Args:
            parents:
                The texts of the parents.

            weights:
                The interpolation weight of each parent.

        Returns:
            The decoded text, or an empty string when the LLM returns nothing.
        """
        self._validate_params()
        if not hasattr(self, 'n_calls_'):
            self._start_calls()
        responses = self._ask(self.prompt(parents, weights), 1)
        return responses[0].strip() if responses else ''


class InterpolationGenerator(BaseTextGenerator):
    """Generate texts by oversampling their embeddings and decoding each synthetic point to text.

    Experimental. A conditional generator for `TextOverSampler`. It embeds the real texts of every class with its
    `embedder` in `fit`. Asked for texts of a class, it runs a clone of the numeric `oversampler` on the embeddings,
    with a strategy of `n_samples` new points for that class alone, so that oversamplers that use the other classes,
    such as Borderline SMOTE, place the points as they do on numeric data. The parents of each synthetic point are
    recovered as the convex combination of the real embeddings of the class that reproduces it, and
    the `decoder` writes a text from the parents' texts and weights. A decoded text is kept only when its embedding
    lies within `max_decode_distance` of the synthetic point.

    Args:
        embedder:
            A callable taking a sequence of texts and returning their embeddings, one row per text. It embeds both the
            real and the decoded texts, so one encoder defines the target and the check.

        decoder:
            An object with `decode(parents, weights)` returning a text, such as
            [`InterpolationPromptDecoder`][imblearn_extra.classification.generative.text.InterpolationPromptDecoder].

        oversampler:
            A numeric oversampler of imbalanced-learn or of this library. If `None`, `SMOTE` with its default
            parameters.

        max_decode_distance:
            The largest Euclidean distance between the embedding of a decoded text and its synthetic point. If `None`,
            the distance from the point to its farthest parent, so the decoding must land within the neighborhood it was
            asked for.

        n_parents:
            The number of nearest real embeddings of the class searched for the parents of a synthetic point. If
            `None`, every real embedding of the class. Set it for classes of thousands of texts, to bound the cost.

        random_state:
            Control the randomization of the oversampler.

            - If int, `random_state` is the seed used by the random number generator.
            - If `RandomState` instance, random_state is the random number generator.
            - If `None`, `TextOverSampler` seeds it from its own `random_state`.

    Attributes:
        texts_ (numpy.ndarray):
            The real texts.

        labels_ (numpy.ndarray):
            The class of each real text.

        embeddings_ (numpy.ndarray):
            The embeddings of the real texts.

        decoder_ (object):
            The clone of the `decoder` that writes the texts, which holds the state of the decoding.

        n_decoded_ (int):
            The number of texts decoded so far.

        n_rejected_ (int):
            The number of decoded texts dropped because their embedding lies too far from their synthetic point.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.generative.text import InterpolationGenerator
        >>> vocabulary = ['good', 'great', 'bad', 'poor']
        >>> def embedder(texts):
        ...     return np.array([[text.split().count(word) for word in vocabulary] for text in texts], dtype=float)
        >>> class Decoder:
        ...     def decode(self, parents, weights):
        ...         return parents[int(np.argmax(weights))]
        >>> texts = ['good good', 'great good', 'good great', 'bad', 'poor', 'bad bad', 'poor bad', 'bad poor']
        >>> from imblearn.over_sampling import SMOTE
        >>> generator = InterpolationGenerator(
        ...     embedder, Decoder(), SMOTE(k_neighbors=2), max_decode_distance=1.0, random_state=0
        ... )
        >>> generator.fit(texts, [1, 1, 1, 0, 0, 0, 0, 0])
        InterpolationGenerator(...)
        >>> all(text in texts[:3] for text in generator.sample(2, y=1))
        True
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseTextGenerator._parameter_constraints,
        'embedder': [callable],
        'decoder': [HasMethods(['decode'])],
        'oversampler': [HasMethods(['fit_resample']), None],
        'max_decode_distance': [Interval(Real, 0, None, closed='left'), None],
        'n_parents': [Interval(Integral, 2, None, closed='left'), None],
    }

    def __init__(
        self: Self,
        embedder: EmbedderCallable,
        decoder: DecoderProtocol,
        oversampler: BaseEstimator | None = None,
        max_decode_distance: float | None = None,
        n_parents: int | None = None,
        random_state: RandomStateLike = None,
    ) -> None:
        self.embedder = embedder
        self.decoder = decoder
        self.oversampler = oversampler
        self.max_decode_distance = max_decode_distance
        self.n_parents = n_parents
        self.random_state = random_state

    def _fit(self: Self, y: Array) -> None:
        """Embed the real texts of every class."""
        self.labels_ = y
        self.embeddings_ = embed(self.embedder, self.texts_)
        self.decoder_ = clone(self.decoder, safe=False)
        self.n_decoded_ = 0
        self.n_rejected_ = 0

    def _synthetic_points(self: Self, n_samples: int, y: Hashable) -> FloatArray:
        """Return new points of the class from the oversampler, run on the embeddings of every class."""
        oversampler = SMOTE() if self.oversampler is None else clone(self.oversampler)
        params = oversampler.get_params(deep=False)
        new_params: dict[str, Any] = {'sampling_strategy': {y: int(np.sum(self.labels_ == y)) + n_samples}}
        if 'random_state' in params:
            new_params['random_state'] = self.random_state_.randint(SEED_BOUND)
        oversampler.set_params(**new_params)
        X_resampled, _ = oversampler.fit_resample(self.embeddings_, self.labels_)
        return np.asarray(X_resampled[len(self.labels_) :], dtype=float)

    def sample(self: Self, n_samples: int = 1, y: Hashable = None) -> list[str]:
        """Decode new points of class `y` to texts, and return those that embed close to their point.

        Args:
            n_samples:
                The number of synthetic points to decode.

            y:
                The class of the texts.

        Returns:
            The decoded texts that passed the distance check, at most `n_samples`. When the decoder's call budget runs
            out after some texts were decoded, those are checked and returned, and the next call raises
            `CallBudgetExhaustedError`.

        Raises:
            CallBudgetExhaustedError: If the decoder's call budget is spent before any text is decoded.
        """
        check_is_fitted(self, 'embeddings_')
        points = self._synthetic_points(n_samples, y)
        if not len(points):
            return []
        is_class = self.labels_ == y
        class_texts, class_embeddings = self.texts_[is_class], self.embeddings_[is_class]
        decoded: list[str] = []
        targets: list[FloatArray] = []
        radii: list[float] = []
        for point, (indices, weights) in zip(
            points,
            _recover_parents(points, class_embeddings, self.n_parents),
            strict=True,
        ):
            try:
                text = self.decoder_.decode([str(text) for text in class_texts[indices]], weights.tolist())
            except CallBudgetExhaustedError:
                if not decoded:
                    raise
                break
            self.n_decoded_ += 1
            if not isinstance(text, str) or not text.strip():
                self.n_rejected_ += 1
                continue
            decoded.append(text)
            targets.append(point)
            radii.append(float(np.linalg.norm(class_embeddings[indices] - point, axis=1).max()))
        if not decoded:
            return []
        distances = np.linalg.norm(embed(self.embedder, decoded) - np.array(targets), axis=1)
        limits = (
            np.array(radii) if self.max_decode_distance is None else np.full(len(decoded), self.max_decode_distance)
        )
        kept = distances <= limits
        self.n_rejected_ += int((~kept).sum())
        return [text for text, keep in zip(decoded, kept, strict=True) if keep]
