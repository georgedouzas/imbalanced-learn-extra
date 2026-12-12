"""Filter generated texts by label fidelity, novelty, and support."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from collections.abc import Hashable
from numbers import Real
from typing import Any, ClassVar, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, _fit_context, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import check_is_fitted, validate_data

Embeddings = npt.NDArray[np.floating[Any]]


class BaseFilter(BaseEstimator, metaclass=ABCMeta):
    """The base class of the filters of `TextOverSampler`.

    A filter is fitted on the embeddings and labels of the real texts, and then tells, for each candidate, whether it
    rejects it and why. Subclass it to write a custom filter.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {}

    @abstractmethod
    def _fit(self: Self, X: Embeddings, y: npt.NDArray[Any]) -> Self:
        """Fit the filter on validated embeddings and labels."""

    @abstractmethod
    def reject(
        self: Self,
        embedding: Embeddings,
        target_class: Hashable,
        accepted: Embeddings,
    ) -> str | None:
        """Return the reason a candidate is rejected, or `None` when it is accepted.

        Args:
            embedding:
                The embedding of the candidate, as an array of shape `(1, n_features)`.

            target_class:
                The class the candidate was written for.

            accepted:
                The embeddings of the candidates of the class accepted so far.

        Returns:
            The reason of the rejection, or `None`.
        """

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self: Self, X: npt.ArrayLike, y: npt.ArrayLike) -> Self:
        """Fit the filter on the embeddings and labels of the real texts.

        Args:
            X:
                The embeddings of the real texts.

            y:
                The class label of each real text.

        Returns:
            The fitted filter.
        """
        X_array, y_array = validate_data(self, X, y)
        return self._fit(X_array, y_array)


class FidelityFilter(BaseFilter):
    """Reject a candidate that a proxy classifier does not assign to its target class.

    Args:
        classifier:
            The proxy classifier, fitted on the embeddings of the real texts. If `None`, a logistic regression with
            balanced class weights, so the imbalance of the real texts does not bias it against the minority class.

        threshold:
            The lowest probability of the target class a candidate must get to be accepted.

    Attributes:
        classifier_ (sklearn.base.ClassifierMixin):
            The fitted proxy classifier.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'classifier': [HasMethods(['fit', 'predict_proba']), None],
        'threshold': [Interval(Real, 0, 1, closed='both')],
    }

    def __init__(self: Self, classifier: BaseEstimator | None = None, threshold: float = 0.5) -> None:
        self.classifier = classifier
        self.threshold = threshold

    def _fit(self: Self, X: Embeddings, y: npt.NDArray[Any]) -> Self:
        default = LogisticRegression(max_iter=1000, class_weight='balanced')
        classifier = default if self.classifier is None else self.classifier
        self.classifier_ = clone(classifier).fit(X, y)
        return self

    def reject(
        self: Self,
        embedding: Embeddings,
        target_class: Hashable,
        accepted: Embeddings,
    ) -> str | None:
        """Return `'fidelity'` when the target class gets a probability below the threshold.

        Args:
            embedding:
                The embedding of the candidate, as an array of shape `(1, n_features)`.

            target_class:
                The class the candidate was written for.

            accepted:
                The embeddings of the candidates of the class accepted so far, unused here.

        Returns:
            `'fidelity'` or `None`.
        """
        check_is_fitted(self)
        classes = list(self.classifier_.classes_)
        probability = self.classifier_.predict_proba(embedding)[0, classes.index(target_class)]
        return 'fidelity' if probability < self.threshold else None


class NoveltyFilter(BaseFilter):
    """Reject a candidate that is a near duplicate of a real text or of an accepted candidate.

    Args:
        duplicate_threshold:
            The cosine similarity at or above which a candidate counts as a duplicate.

    Attributes:
        embeddings_ (numpy.ndarray):
            The normalized embeddings of the real texts.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'duplicate_threshold': [Interval(Real, -1, 1, closed='both')],
    }

    def __init__(self: Self, duplicate_threshold: float = 0.95) -> None:
        self.duplicate_threshold = duplicate_threshold

    def _fit(self: Self, X: Embeddings, y: npt.NDArray[Any]) -> Self:
        self.embeddings_ = normalize(X)
        return self

    def reject(
        self: Self,
        embedding: Embeddings,
        target_class: Hashable,
        accepted: Embeddings,
    ) -> str | None:
        """Return `'novelty'` when the candidate is too similar to a real or an accepted text.

        Args:
            embedding:
                The embedding of the candidate, as an array of shape `(1, n_features)`.

            target_class:
                The class the candidate was written for, unused here.

            accepted:
                The embeddings of the candidates of the class accepted so far.

        Returns:
            `'novelty'` or `None`.
        """
        check_is_fitted(self)
        references = np.vstack([self.embeddings_, normalize(accepted)]) if len(accepted) else self.embeddings_
        similarity = (references @ normalize(embedding).T).max()
        return 'novelty' if similarity >= self.duplicate_threshold else None


class SupportFilter(BaseFilter):
    """Reject a candidate that lies farther from its class than the real texts of the class lie from each other.

    The support radius of a class is the `quantile` of the distances from each real text of the class to its nearest
    other real text of the class. A candidate is accepted when its distance to the nearest real text of its class is
    within that radius. A class with a single real text has no radius, so its candidates are accepted.

    Args:
        quantile:
            The quantile of the within-class nearest-neighbor distances used as the support radius.

    Attributes:
        radii_ (dict):
            The support radius of each class with at least two real texts.

        class_embeddings_ (dict):
            The embeddings of the real texts of each class.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'quantile': [Interval(Real, 0, 1, closed='both')],
    }

    def __init__(self: Self, quantile: float = 0.95) -> None:
        self.quantile = quantile

    def _fit(self: Self, X: Embeddings, y: npt.NDArray[Any]) -> Self:
        self.class_embeddings_ = {label: X[y == label] for label in np.unique(y)}
        self.radii_ = {}
        for label, embeddings in self.class_embeddings_.items():
            if len(embeddings) < 2:  # noqa: PLR2004
                continue
            distances = pairwise_distances(embeddings)
            np.fill_diagonal(distances, np.inf)
            self.radii_[label] = float(np.quantile(distances.min(axis=1), self.quantile))
        return self

    def reject(
        self: Self,
        embedding: Embeddings,
        target_class: Hashable,
        accepted: Embeddings,
    ) -> str | None:
        """Return `'support'` when the candidate lies outside the support radius of its class.

        Args:
            embedding:
                The embedding of the candidate, as an array of shape `(1, n_features)`.

            target_class:
                The class the candidate was written for.

            accepted:
                The embeddings of the candidates of the class accepted so far, unused here.

        Returns:
            `'support'` or `None`.
        """
        check_is_fitted(self)
        if target_class not in self.radii_:
            return None
        distance = pairwise_distances(embedding, self.class_embeddings_[target_class]).min()
        return 'support' if distance > self.radii_[target_class] else None
