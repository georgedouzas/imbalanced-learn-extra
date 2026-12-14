"""Test the training dynamics that score the candidates, through the curated oversampler."""

import numpy as np
import pytest
from imblearn.over_sampling import RandomOverSampler
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier

from imblearn_extra.classification.tabular.curation import CuratedOverSampler
from imblearn_extra.errors import UnsupportedEstimatorError

RANDOM_STATE = 0
X, y = make_classification(n_samples=200, weights=[0.8, 0.2], random_state=RANDOM_STATE)
N_ITER = 7
N_EPOCHS = 10
PROBABILITIES = np.array(
    [
        [[0.9, 0.1], [0.3, 0.7]],
        [[0.7, 0.3], [0.1, 0.9]],
        [[0.5, 0.5], [0.2, 0.8]],
    ],
)
X_SMALL = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
Y_SMALL = np.array([0, 0, 0, 0, 1, 1])
CANDIDATES = np.array([[10.0], [11.0]])
CANDIDATE_LABELS = np.array([0, 1])
EXPECTED_CONFIDENCE = [0.7, 0.8]
EXPECTED_UNCERTAINTY = [(0.09 + 0.21 + 0.25) / 3, (0.21 + 0.09 + 0.16) / 3]


class StagedClassifier(ClassifierMixin, BaseEstimator):
    """Return fixed probabilities at three stages of its training."""

    def fit(self, X, y):
        """Learn the classes."""
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        """Return the probabilities of the last stage."""
        return PROBABILITIES[-1]

    def staged_predict_proba(self, X):
        """Yield the probabilities of every stage."""
        yield from PROBABILITIES


class FixedOverSampler(BaseEstimator):
    """Append one fixed candidate per class after the original samples."""

    def __init__(self, sampling_strategy='auto'):
        self.sampling_strategy = sampling_strategy

    def fit_resample(self, X, y):
        """Return the samples followed by the fixed candidates."""
        return np.vstack([X, CANDIDATES]), np.concatenate([y, CANDIDATE_LABELS])


def test_confidence_and_uncertainty_by_hand():
    """Test the confidence and the aleatoric uncertainty against values computed by hand."""
    sampler = CuratedOverSampler(
        FixedOverSampler(),
        StagedClassifier(),
        sampling_strategy={0: 5, 1: 3},
        confidence_threshold=0.0,
        uncertainty_threshold=0.25,
    )
    sampler.fit_resample(X_SMALL, Y_SMALL)
    np.testing.assert_allclose(sampler.confidence_, EXPECTED_CONFIDENCE)
    np.testing.assert_allclose(sampler.uncertainty_, EXPECTED_UNCERTAINTY)


def test_staged_checkpoints():
    """Test that an estimator with staged predictions is fitted once and scores at every stage."""
    estimator = HistGradientBoostingClassifier(max_iter=N_ITER, early_stopping=False)
    sampler = CuratedOverSampler(RandomOverSampler(), estimator, confidence_threshold=0.0, uncertainty_threshold=0.25)
    sampler.fit_resample(X, y)
    assert len(sampler.checkpoints_) == 1
    assert sampler.checkpoints_[0].n_iter_ == N_ITER
    assert sampler.confidence_.size == sampler.candidates_.shape[0]


def test_partial_fit_checkpoints():
    """Test that an incremental estimator gives one checkpoint per epoch, each after more training."""
    estimator = SGDClassifier(loss='log_loss', random_state=RANDOM_STATE)
    sampler = CuratedOverSampler(RandomOverSampler(), estimator, confidence_threshold=0.0, uncertainty_threshold=0.25)
    sampler.fit_resample(X, y)
    assert len(sampler.checkpoints_) == N_EPOCHS
    first, last = sampler.checkpoints_[0], sampler.checkpoints_[-1]
    assert first is not last
    assert not np.allclose(first.coef_, last.coef_)


def test_unsupported_estimator():
    """Test that an estimator without checkpoints raises an error naming the methods it needs."""
    with pytest.raises(UnsupportedEstimatorError, match='staged_predict_proba'):
        CuratedOverSampler(estimator=LogisticRegression()).fit_resample(X, y)
