"""Test the _dynamics module."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier

from imblearn_extra.classification.tabular.curation._dynamics import (
    N_EPOCHS,
    checkpoint_probabilities,
    confidence_and_uncertainty,
    fit_checkpoints,
)
from imblearn_extra.errors import UnsupportedEstimatorError

RANDOM_STATE = 0
X, y = make_classification(n_samples=200, random_state=RANDOM_STATE)
N_ITER = 7
PROBABILITIES = np.array(
    [
        [[0.9, 0.1], [0.3, 0.7]],
        [[0.7, 0.3], [0.1, 0.9]],
        [[0.5, 0.5], [0.2, 0.8]],
    ],
)
CLASS_INDICES = np.array([0, 1])
EXPECTED_CONFIDENCE = [0.7, 0.8]
EXPECTED_UNCERTAINTY = [(0.09 + 0.21 + 0.25) / 3, (0.21 + 0.09 + 0.16) / 3]


def test_confidence_and_uncertainty_by_hand():
    """Test the confidence and the aleatoric uncertainty against values computed by hand."""
    confidence, uncertainty = confidence_and_uncertainty(PROBABILITIES, CLASS_INDICES)
    np.testing.assert_allclose(confidence, EXPECTED_CONFIDENCE)
    np.testing.assert_allclose(uncertainty, EXPECTED_UNCERTAINTY)


def test_staged_checkpoints():
    """Test that an estimator with staged predictions gives one checkpoint per stage."""
    checkpoints = fit_checkpoints(HistGradientBoostingClassifier(max_iter=N_ITER, early_stopping=False), X, y)
    assert len(checkpoints) == 1
    assert checkpoint_probabilities(checkpoints, X[:5]).shape == (N_ITER, 5, 2)


def test_partial_fit_checkpoints():
    """Test that an incremental estimator gives one checkpoint per epoch."""
    checkpoints = fit_checkpoints(SGDClassifier(loss='log_loss', random_state=RANDOM_STATE), X, y)
    assert len(checkpoints) == N_EPOCHS
    probabilities = checkpoint_probabilities(checkpoints, X[:5])
    assert probabilities.shape == (N_EPOCHS, 5, 2)
    assert not np.allclose(probabilities[0], probabilities[-1])


def test_unsupported_estimator():
    """Test that an estimator without checkpoints raises an error naming the methods it needs."""
    with pytest.raises(UnsupportedEstimatorError, match='staged_predict_proba'):
        fit_checkpoints(LogisticRegression(), X, y)
