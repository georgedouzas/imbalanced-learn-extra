"""Oversample with a generative model of each class, optionally with the overlap of the classes as its own class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect
import warnings
from collections.abc import Callable
from numbers import Integral, Real
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_neighbors_object
from scipy import sparse
from sklearn.base import clone
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import Tags, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...._types import Array, BoolArray, FeatureArray, FloatArray, Generator, IntArray, RandomStateLike
from ....errors import InvalidOutputError, MissingMethodError
from ....utils import DANGER_SHARE, seed_unseeded, share_of_other_classes
from ._generators import AdversarialRandomForest

MIN_CLASS_SIZE = 30
MAX_DRAWS = 10
GENERATOR_METHODS = ('fit', 'sample')


def _check_generator(generator: Generator) -> None:
    """Raise when the generator lacks a method of the generator protocol, naming the method."""
    for method in GENERATOR_METHODS:
        if not callable(getattr(generator, method, None)):
            error_msg = f'The generator {generator!r} has no `{method}` method, so it cannot generate samples.'
            raise MissingMethodError(error_msg)


def _is_conditional(generator: Generator) -> bool:
    """Return whether the generator samples a given class, by the `y` argument of its `sample` method."""
    return 'y' in inspect.signature(generator.sample).parameters


def _nearest_distances(X: FloatArray, queries: FloatArray, exclude_self: bool) -> FloatArray:
    """Return the distance of each query to its nearest sample, skipping the query itself when it is a sample."""
    n_neighbors = 2 if exclude_self else 1
    distances, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(X).kneighbors(queries)
    return distances[:, -1]


class GenerativeOverSampler(BaseOverSampler):
    """Generative oversampler, which draws the synthetic samples of each class from a generative model.

    A generator is any object with `fit` and `sample`. An unconditional generator, with `fit(X)` and
    `sample(n_samples)`, is cloned and fitted on the samples of each class to oversample. A conditional generator, whose
    `sample(n_samples, y)` takes a class, is fitted once with `fit(X, y)` on all samples, with the classes encoded as
    integers, and asked for the samples of each class. The library offers
    [`AdversarialRandomForest`][imblearn_extra.classification.tabular.generative.AdversarialRandomForest], the default,
    [`ConditionalGAN`][imblearn_extra.classification.tabular.generative.ConditionalGAN], and
    [`ForestFlow`][imblearn_extra.classification.tabular.generative.ForestFlow].

    With `overlap_class=True`, as D'souza, M, and Sarawagi (AAAI 2025) propose, a sample is in the overlap when at least
    half, but not all, of its `k_neighbors` nearest neighbors belong to other classes, the danger rule of
    Borderline-SMOTE. The overlap samples become a class of their own for a conditional generator, and are left out of
    the fit of an unconditional one, so the synthetic samples come from the region each class does not share. No
    sample of the overlap is generated, and the original samples keep their labels.

    Against memorization, a synthetic sample is rejected when its distance to the closest real sample is below the
    `min_distance_quantile` quantile of the distances from each real sample of its class to its nearest other real
    sample of the class. Rejected samples are drawn again, up to ten rounds.

    Generators fitted on fewer than 30 samples tend to memorize or collapse, and the sampler warns then. On numeric
    data, SMOTE is often as good, so the sampler is most useful where interpolation between neighbors is not.

    Args:
        generator:
            The generator. If `None`, an `AdversarialRandomForest`.

        sampling_strategy:
            The sampling strategy, with the meaning it has in imbalanced-learn.

        overlap_class:
            Whether to treat the samples where the classes overlap as a class of their own.

        k_neighbors:
            If `int`, the number of nearest neighbors that decide the overlap. If an object, a nearest neighbors
            estimator whose `n_neighbors` counts the sample itself.

        min_distance_quantile:
            The quantile of the nearest distances within a class below which a synthetic sample is rejected. If `None`,
            no sample is rejected.

        random_state:
            Control the seeds of the generators that have none.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per class.

        generators_ (dict[int, object]):
            The fitted generator of each class oversampled, the same object for every class when it is conditional.

        overlap_indices_ (numpy.ndarray):
            The indices of the samples in the overlap, empty when `overlap_class=False`.

        nn_k_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator of the overlap, when `overlap_class=True`.

        min_distances_ (dict[int, float]):
            The distance to the closest real sample below which a synthetic sample of the class is rejected.

        n_rejected_ (dict[int, int]):
            The number of synthetic samples rejected per class oversampled.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.generative import GenerativeOverSampler
        >>> X, y = make_classification(n_samples=500, weights=[0.8, 0.2], random_state=0)
        >>> X_res, y_res = GenerativeOverSampler(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 400), (1, 400)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object] | str]] = {
        **BaseOverSampler._parameter_constraints,
        'generator': 'no_validation',
        'overlap_class': ['boolean'],
        'k_neighbors': [Interval(Integral, 1, None, closed='left'), HasMethods(['kneighbors', 'kneighbors_graph'])],
        'min_distance_quantile': [Interval(Real, 0, 1, closed='both'), None],
        'random_state': ['random_state'],
    }

    def __init__(
        self: Self,
        generator: Generator | None = None,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] = 'auto',
        overlap_class: bool = False,
        k_neighbors: int | NearestNeighbors = 5,
        min_distance_quantile: float | None = 0.0,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.generator = generator
        self.overlap_class = overlap_class
        self.k_neighbors = k_neighbors
        self.min_distance_quantile = min_distance_quantile
        self.random_state = random_state

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare support for sparse input, which the generators receive as dense."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags

    def _overlap(self: Self, X: FeatureArray, y: Array) -> BoolArray:
        """Return whether each sample is in the overlap of the classes."""
        if not self.overlap_class:
            return np.zeros(y.size, dtype=bool)
        self.nn_k_ = check_neighbors_object('k_neighbors', self.k_neighbors, additional_neighbor=1)
        share = share_of_other_classes(self.nn_k_, X, y, np.arange(y.size))
        return (share >= DANGER_SHARE) & (share < 1)

    def _fit_generators(
        self: Self,
        X: FloatArray,
        y: Array,
        codes: IntArray,
        overlap: BoolArray,
        random_state: np.random.RandomState,
    ) -> None:
        """Fit the generator once with the encoded classes, or a clone per class to oversample."""
        generator = AdversarialRandomForest() if self.generator is None else self.generator
        _check_generator(generator)
        self.generators_: dict[object, Generator] = {}
        oversampled = [label for label, n_samples in self.sampling_strategy_.items() if n_samples > 0]
        for label in oversampled:
            n_fit = int(np.sum((y == label) & ~overlap))
            if n_fit < MIN_CLASS_SIZE:
                warnings.warn(
                    f'The generator of class {label} is fitted on {n_fit} samples, fewer than {MIN_CLASS_SIZE}, '
                    'so it may memorize or collapse.',
                    UserWarning,
                    stacklevel=3,
                )
        if _is_conditional(generator):
            fitted = seed_unseeded(clone(generator), random_state)
            fitted.fit(X, np.where(overlap, codes.max() + 1, codes))
            self.generators_ = dict.fromkeys(oversampled, fitted)
            return
        for label in oversampled:
            rows = (y == label) & ~overlap
            if not rows.any():
                warnings.warn(
                    f'Every sample of class {label} is in the overlap, so its generator is fitted on all of them.',
                    UserWarning,
                    stacklevel=3,
                )
                rows = y == label
            self.generators_[label] = seed_unseeded(clone(generator), random_state).fit(X[rows])

    def _draw(self: Self, label: object, code: int, n_samples: int, n_features: int) -> FloatArray:
        """Return the samples the generator of the class draws, after checking their shape."""
        generator = self.generators_[label]
        samples = generator.sample(n_samples, code) if _is_conditional(generator) else generator.sample(n_samples)
        samples = np.asarray(samples, dtype=np.float64)
        if samples.shape != (n_samples, n_features):
            error_msg = (
                f'{generator!r} must return an array of shape {(n_samples, n_features)} from `sample`. '
                f'Got shape {samples.shape} instead.'
            )
            raise InvalidOutputError(error_msg)
        return samples

    def _fit_resample(self: Self, X: FeatureArray, y: Array) -> tuple[FeatureArray, Array]:
        """Generate the samples of every class to oversample with its generator."""
        random_state = check_random_state(self.random_state)
        X_input = X
        X = np.asarray(X if isinstance(X, np.ndarray) else X.toarray(), dtype=np.float64)
        classes, codes = np.unique(y, return_inverse=True)
        overlap = self._overlap(X, y)
        self.overlap_indices_ = np.flatnonzero(overlap)
        self._fit_generators(X, y, codes, overlap, random_state)
        self.min_distances_: dict[object, float] = {}
        self.n_rejected_: dict[object, int] = {}
        X_resampled, y_resampled = [], [y]
        for label in self.generators_:
            n_samples = self.sampling_strategy_[label]
            X_class = X[y == label]
            min_distance = 0.0
            if self.min_distance_quantile is not None and X_class.shape[0] > 1:
                nearest = _nearest_distances(X_class, X_class, exclude_self=True)
                min_distance = float(np.quantile(nearest, self.min_distance_quantile))
            self.min_distances_[label] = min_distance
            self.n_rejected_[label] = 0
            accepted: list[FloatArray] = []
            n_missing = n_samples
            for _ in range(MAX_DRAWS):
                samples = self._draw(label, int(np.flatnonzero(classes == label)[0]), n_missing, X.shape[1])
                if self.min_distance_quantile is not None:
                    kept = _nearest_distances(X, samples, exclude_self=False) >= min_distance
                    self.n_rejected_[label] += int(np.sum(~kept))
                    samples = samples[kept]
                accepted.append(samples)
                n_missing -= samples.shape[0]
                if n_missing == 0:
                    break
            if n_missing > 0:
                warnings.warn(
                    f'Class {label} is {n_missing} samples short after {MAX_DRAWS} draws, since the generator keeps '
                    'returning samples too close to the real ones.',
                    UserWarning,
                    stacklevel=2,
                )
            X_new = np.vstack(accepted).astype(X_input.dtype)
            X_resampled.append(X_new)
            y_resampled.append(np.full(X_new.shape[0], label, dtype=y.dtype))
        if isinstance(X_input, np.ndarray):
            return np.vstack([X_input, *X_resampled]), np.hstack(y_resampled)
        X_stacked = sparse.vstack([X_input, *(sparse.csr_array(X_new) for X_new in X_resampled)], format=X_input.format)
        return type(X_input)(X_stacked), np.hstack(y_resampled)
