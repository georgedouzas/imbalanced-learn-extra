"""Collect the training dynamics of an estimator, its class probabilities across checkpoints of its training."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import copy

import numpy as np
from sklearn.base import BaseEstimator, clone

from ...._types import Array, FeatureArray, FloatArray, IntArray
from ....errors import UnsupportedEstimatorError

N_EPOCHS = 10


def fit_checkpoints(estimator: BaseEstimator, X: FeatureArray, y: Array) -> list[BaseEstimator]:
    """Fit the estimator on the data and return its checkpoints.

    An estimator with `staged_predict_proba` is fitted once, and its stages are the checkpoints. An estimator with
    `partial_fit` is trained for ten epochs, and a copy after each epoch is a checkpoint.

    Args:
        estimator:
            The probabilistic estimator.

        X:
            The input data.

        y:
            The class labels.

    Returns:
        The fitted estimator, when it has staged predictions, or a copy of it after each epoch.

    Raises:
        UnsupportedEstimatorError: If the estimator has neither staged predictions nor incremental fitting, or no
            `predict_proba`.
    """
    if hasattr(estimator, 'staged_predict_proba'):
        return [clone(estimator).fit(X, y)]
    if hasattr(estimator, 'partial_fit') and hasattr(estimator, 'predict_proba'):
        fitted = clone(estimator)
        checkpoints = []
        for _ in range(N_EPOCHS):
            fitted.partial_fit(X, y, classes=np.unique(y))
            checkpoints.append(copy.deepcopy(fitted))
        return checkpoints
    error_msg = (
        f'{estimator!r} needs `staged_predict_proba`, or `partial_fit` and `predict_proba`, so that its probabilities '
        'can be read at checkpoints of its training.'
    )
    raise UnsupportedEstimatorError(error_msg)


def checkpoint_probabilities(checkpoints: list[BaseEstimator], X: FeatureArray) -> FloatArray:
    """Return the class probabilities of the samples at every checkpoint, with shape checkpoints, samples, classes.

    Args:
        checkpoints:
            The checkpoints that `fit_checkpoints` returned.

        X:
            The samples.

    Returns:
        The probabilities.
    """
    if hasattr(checkpoints[0], 'staged_predict_proba'):
        return np.stack(list(checkpoints[0].staged_predict_proba(X)))
    return np.stack([checkpoint.predict_proba(X) for checkpoint in checkpoints])


def confidence_and_uncertainty(probabilities: FloatArray, class_indices: IntArray) -> tuple[FloatArray, FloatArray]:
    """Return the confidence and the aleatoric uncertainty of each sample in its assigned class.

    The confidence is the mean probability of the assigned class across checkpoints, and the aleatoric uncertainty the
    mean of `p * (1 - p)` across checkpoints, as in Data-IQ and Curated LLM.

    Args:
        probabilities:
            The probabilities with shape checkpoints, samples, classes.

        class_indices:
            The index of the assigned class of each sample among the classes of the estimator.

    Returns:
        The confidence and the aleatoric uncertainty.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.tabular.curation._dynamics import confidence_and_uncertainty
        >>> probabilities = np.array([[[0.2, 0.8]], [[0.4, 0.6]]])
        >>> confidence, uncertainty = confidence_and_uncertainty(probabilities, np.array([1]))
        >>> confidence.round(2).tolist(), uncertainty.round(2).tolist()
        ([0.7], [0.2])
    """
    assigned = probabilities[:, np.arange(class_indices.size), class_indices]
    return assigned.mean(axis=0), (assigned * (1 - assigned)).mean(axis=0)
