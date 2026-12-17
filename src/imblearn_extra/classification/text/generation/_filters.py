"""Filter generated texts by label fidelity, novelty, and support."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from numbers import Real
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, _fit_context, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
from sklearn.utils._param_validation import HasMethods, Interval
from sklearn.utils.validation import validate_data

from ...._types import BoolArray, FloatArray, TargetLike
from ._base import BaseFilter


def proxy_classifier(classifier: BaseEstimator | None = None) -> BaseEstimator:
    """Return the proxy classifier that tells a class from the others, a balanced logistic regression by default.

    Args:
        classifier:
            The classifier. If `None`, a logistic regression with balanced class weights.

    Returns:
        An unfitted clone of the classifier.
    """
    default = LogisticRegression(max_iter=1000, class_weight='balanced')
    return clone(default if classifier is None else classifier)


class FidelityFilter(BaseFilter):
    """Reject a candidate that a proxy classifier does not assign to the class.

    Args:
        classifier:
            The proxy classifier, fitted on the embeddings of the real texts to tell the class from the other classes.
            If `None`, a logistic regression with balanced class weights, so the imbalance of the real texts does not
            bias it against the minority class. When the real texts are all of the class or all of other classes, a
            `DummyClassifier` takes its place, so every candidate is accepted or rejected.

        threshold:
            The lowest probability of the class a candidate must get to be accepted.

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

    def _fit(self: Self, X: FloatArray, y: BoolArray) -> Self:
        classifier = proxy_classifier(self.classifier)
        if np.unique(y).size < 2:  # noqa: PLR2004
            classifier = DummyClassifier()
        self.classifier_ = classifier.fit(X, y)
        return self

    def _predict(self: Self, X: FloatArray) -> BoolArray:
        classes = list(self.classifier_.classes_)
        if True not in classes:
            return np.zeros(len(X), dtype=bool)
        probabilities = self.classifier_.predict_proba(X)[:, classes.index(True)]
        return np.asarray(probabilities >= self.threshold)


class NoveltyFilter(BaseFilter):
    """Reject a candidate that is a near duplicate of a real text or of an accepted candidate.

    The accepted candidates are added with `partial_fit`, which `TextOverSampler` calls after accepting a candidate.

    Args:
        duplicate_threshold:
            The cosine similarity at or above which a candidate counts as a duplicate.

    Attributes:
        embeddings_ (numpy.ndarray):
            The normalized embeddings of the real texts and of the accepted candidates.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'duplicate_threshold': [Interval(Real, -1, 1, closed='both')],
    }

    def __init__(self: Self, duplicate_threshold: float = 0.95) -> None:
        self.duplicate_threshold = duplicate_threshold

    def _fit(self: Self, X: FloatArray, y: BoolArray) -> Self:
        self.embeddings_ = normalize(X)
        return self

    def _predict(self: Self, X: FloatArray) -> BoolArray:
        return np.asarray((normalize(X) @ self.embeddings_.T).max(axis=1) < self.duplicate_threshold)

    @_fit_context(prefer_skip_nested_validation=True)
    def partial_fit(self: Self, X: npt.ArrayLike, y: TargetLike | None = None) -> Self:
        """Add embeddings, such as those of accepted candidates, to the texts a candidate must not duplicate.

        Args:
            X:
                The embeddings to add.

            y:
                Ignored.

        Returns:
            The filter.
        """
        if not hasattr(self, 'embeddings_'):
            self.embeddings_ = normalize(validate_data(self, X))
            return self
        X_array = validate_data(self, X, reset=False)
        self.embeddings_ = np.vstack([self.embeddings_, normalize(X_array)])
        return self


class SupportFilter(BaseFilter):
    """Reject a candidate that lies farther from the class than the real texts of the class lie from each other.

    The support radius is the `quantile` of the distances from each real text of the class to its nearest other real
    text of the class. A candidate is accepted when its distance to the nearest real text of the class is within that
    radius. A class with a single real text has no radius, so its candidates are accepted.

    Args:
        quantile:
            The quantile of the within-class nearest-neighbor distances used as the support radius.

    Attributes:
        radius_ (float or None):
            The support radius, or `None` when the class has a single real text.

        class_embeddings_ (numpy.ndarray):
            The embeddings of the real texts of the class.
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        'quantile': [Interval(Real, 0, 1, closed='both')],
    }

    def __init__(self: Self, quantile: float = 0.95) -> None:
        self.quantile = quantile

    def _fit(self: Self, X: FloatArray, y: BoolArray) -> Self:
        self.class_embeddings_ = X[y]
        self.radius_ = None
        if len(self.class_embeddings_) >= 2:  # noqa: PLR2004
            distances = pairwise_distances(self.class_embeddings_)
            np.fill_diagonal(distances, np.inf)
            self.radius_ = float(np.quantile(distances.min(axis=1), self.quantile))
        return self

    def _predict(self: Self, X: FloatArray) -> BoolArray:
        if self.radius_ is None:
            return np.ones(len(X), dtype=bool)
        return np.asarray(pairwise_distances(X, self.class_embeddings_).min(axis=1) <= self.radius_)
