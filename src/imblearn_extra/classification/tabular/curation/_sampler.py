"""Curate the synthetic samples of any oversampler by the training dynamics of an estimator fitted on the real data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import warnings
from collections.abc import Callable
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling.base import BaseOverSampler
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils import Tags, _safe_indexing, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...._types import Array, BoolArray, FeatureArray, FloatArray, RandomStateLike
from ....errors import NonAppendingSamplerError
from ._dynamics import checkpoint_probabilities, confidence_and_uncertainty, fit_checkpoints

SEED_BOUND = np.iinfo(np.int32).max


def _dense(X: FeatureArray) -> Array:
    """Return the data as a dense array."""
    return X if isinstance(X, np.ndarray) else X.toarray()


def _same_samples(X: FeatureArray, X_other: FeatureArray) -> bool:
    """Return whether two arrays of samples are equal."""
    if isinstance(X, np.ndarray) or isinstance(X_other, np.ndarray):
        return np.array_equal(_dense(X), _dense(X_other))
    return X.shape == X_other.shape and (X_other != X).nnz == 0


def _stack(X: FeatureArray, parts: list[FeatureArray]) -> FeatureArray:
    """Stack the samples and the parts, as a dense array or in the sparse format of the samples."""
    if isinstance(X, np.ndarray):
        return np.vstack([X, *parts])
    return type(X)(sparse.vstack([X, *parts], format=X.format))


class CuratedOverSampler(BaseOverSampler):
    """Curated oversampler, which keeps only the synthetic samples of an oversampler that the real data supports.

    Curated LLM (Seedat, Huynh, van Breugel, van der Schaar, ICML 2024) fits an estimator on the real data and reads its
    probabilities at checkpoints of its training. For each synthetic sample, the confidence is the mean probability of
    its assigned class across the checkpoints, and the aleatoric uncertainty the mean of `p * (1 - p)`. A sample is kept
    when its confidence is at least `confidence_threshold` and its uncertainty at most `uncertainty_threshold`, the
    easy samples of the paper, so samples in the region of another class or on top of label noise are discarded.

    The wrapped oversampler generates the candidates, and the sampler asks it again for the samples still missing,
    until every class reaches its sampling strategy or `max_rounds` rounds have run. The original samples are never
    removed. The checkpoints come from `staged_predict_proba`, or from ten epochs of `partial_fit`.

    Strict thresholds also discard the borderline samples that Borderline-SMOTE exists to create, so the thresholds are
    worth tuning together with the oversampler.

    Args:
        oversampler:
            The oversampler that generates the candidates, which must append them after the original samples. If
            `None`, SMOTE. Its `random_state`, when it has one, is set from `random_state` in every round, so that the
            rounds draw different candidates.

        estimator:
            The probabilistic estimator whose training dynamics score the candidates. If `None`, a histogram gradient
            boosting classifier.

        sampling_strategy:
            The sampling strategy, with the meaning it has in imbalanced-learn.

        confidence_threshold:
            The minimum confidence of a kept sample in its assigned class.

        uncertainty_threshold:
            The maximum aleatoric uncertainty of a kept sample.

        max_rounds:
            The maximum number of rounds of generation.

        random_state:
            Control the randomization of the oversampler in each round.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per class.

        checkpoints_ (list[object]):
            The estimator fitted on the original samples, or its copy after each epoch.

        confidence_ (numpy.ndarray):
            The confidence of every candidate of every round.

        uncertainty_ (numpy.ndarray):
            The aleatoric uncertainty of every candidate of every round.

        kept_mask_ (numpy.ndarray):
            Whether each candidate was kept.

        candidates_ (numpy.ndarray or scipy.sparse matrix):
            Every candidate of every round, in the format of the input.

        candidate_labels_ (numpy.ndarray):
            The assigned class of each candidate.

        n_rounds_ (int):
            The number of rounds that ran.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.curation import CuratedOverSampler
        >>> X, y = make_classification(n_samples=500, weights=[0.8, 0.2], random_state=0)
        >>> sampler = CuratedOverSampler(random_state=0)
        >>> X_res, y_res = sampler.fit_resample(X, y)
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 400), (1, 400)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'oversampler': [HasMethods(['fit_resample']), None],
        'estimator': [HasMethods(['fit', 'predict_proba']), None],
        'confidence_threshold': [Interval(Real, 0, 1, closed='both')],
        'uncertainty_threshold': [Interval(Real, 0, 0.25, closed='both')],
        'max_rounds': [Interval(Integral, 1, None, closed='left')],
        'random_state': ['random_state'],
    }

    def __init__(
        self: Self,
        oversampler: BaseOverSampler | None = None,
        estimator: BaseEstimator | None = None,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] = 'auto',
        confidence_threshold: float = 0.8,
        uncertainty_threshold: float = 0.2,
        max_rounds: int = 5,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.oversampler = oversampler
        self.estimator = estimator
        self.confidence_threshold = confidence_threshold
        self.uncertainty_threshold = uncertainty_threshold
        self.max_rounds = max_rounds
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare support for sparse input, which the estimator receives as dense."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags

    def _candidates(
        self: Self,
        X: FeatureArray,
        y: Array,
        missing: dict[object, int],
        random_state: np.random.RandomState,
    ) -> tuple[FeatureArray, Array]:
        """Return the samples the oversampler appends for the missing counts, after checking it kept the originals."""
        oversampler = clone(SMOTE() if self.oversampler is None else self.oversampler)
        params = oversampler.get_params()
        if 'random_state' in params:
            oversampler.set_params(random_state=random_state.randint(SEED_BOUND))
        counts = {label: int(np.sum(y == label)) for label in missing}
        oversampler.set_params(sampling_strategy={label: counts[label] + n for label, n in missing.items()})
        X_res, y_res = oversampler.fit_resample(X, y)
        n_samples = y.size
        if y_res.size < n_samples or not (
            _same_samples(_safe_indexing(X_res, slice(0, n_samples)), X) and np.array_equal(y_res[:n_samples], y)
        ):
            error_msg = (
                f'{oversampler!r} did not return the original samples first and unchanged, so its synthetic samples '
                'cannot be told apart. Only oversamplers that append synthetic samples can be curated.'
            )
            raise NonAppendingSamplerError(error_msg)
        return _safe_indexing(X_res, slice(n_samples, None)), y_res[n_samples:]

    def _score(self: Self, X_candidates: FeatureArray, y_candidates: Array) -> tuple[FloatArray, FloatArray]:
        """Return the confidence and uncertainty of the candidates in their assigned classes."""
        probabilities = checkpoint_probabilities(self.checkpoints_, _dense(X_candidates))
        classes = list(self.checkpoints_[0].classes_)
        class_indices = np.array([classes.index(label) for label in y_candidates], dtype=int)
        return confidence_and_uncertainty(probabilities, class_indices)

    def _fit_resample(self: Self, X: FeatureArray, y: Array) -> tuple[FeatureArray, Array]:
        """Generate candidates with the oversampler and keep those the training dynamics support."""
        random_state = check_random_state(self.random_state)
        estimator = HistGradientBoostingClassifier() if self.estimator is None else self.estimator
        self.checkpoints_ = fit_checkpoints(estimator, _dense(X), y)
        missing = {label: n for label, n in self.sampling_strategy_.items() if n > 0}
        kept_X: list[FeatureArray] = []
        kept_y: list[Array] = []
        confidences: list[FloatArray] = []
        uncertainties: list[FloatArray] = []
        masks: list[BoolArray] = []
        labels: list[Array] = []
        candidates: list[FeatureArray] = []
        self.n_rounds_ = 0
        while missing and self.n_rounds_ < self.max_rounds:
            self.n_rounds_ += 1
            X_candidates, y_candidates = self._candidates(X, y, missing, random_state)
            confidence, uncertainty = self._score(X_candidates, y_candidates)
            kept = (confidence >= self.confidence_threshold) & (uncertainty <= self.uncertainty_threshold)
            for label in list(missing):
                in_class = np.flatnonzero(kept & (y_candidates == label))[: missing[label]]
                kept_X.append(_safe_indexing(X_candidates, in_class))
                kept_y.append(y_candidates[in_class])
                missing[label] -= in_class.size
                surplus = np.flatnonzero(kept & (y_candidates == label))[in_class.size :]
                kept[surplus] = False
                if missing[label] == 0:
                    del missing[label]
            confidences.append(confidence)
            uncertainties.append(uncertainty)
            masks.append(kept)
            labels.append(y_candidates)
            candidates.append(X_candidates)
        self.confidence_ = np.concatenate(confidences) if confidences else np.empty(0)
        self.uncertainty_ = np.concatenate(uncertainties) if uncertainties else np.empty(0)
        self.kept_mask_ = np.concatenate(masks) if masks else np.empty(0, dtype=bool)
        self.candidate_labels_ = np.concatenate(labels) if labels else np.empty(0, dtype=y.dtype)
        self.candidates_ = _safe_indexing(_stack(X, candidates), slice(y.size, None))
        if missing:
            reached = ', '.join(
                f'class {label}: {self.sampling_strategy_[label] - n} of {self.sampling_strategy_[label]}'
                for label, n in missing.items()
            )
            warnings.warn(
                f'Stopped after {self.max_rounds} rounds with fewer curated samples than the strategy asks for, '
                f'{reached}.',
                UserWarning,
                stacklevel=2,
            )
        return _stack(X, kept_X), np.hstack([y, *kept_y])
