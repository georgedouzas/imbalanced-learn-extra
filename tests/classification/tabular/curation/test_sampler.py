"""Test the _sampler module."""

from collections import Counter

import numpy as np
import pytest
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import KMeansSMOTE
from imblearn_extra.classification.tabular.curation import CuratedOverSampler
from imblearn_extra.classification.tabular.smote import GeometricSMOTE
from imblearn_extra.errors import NonAppendingSamplerError

RANDOM_STATE = 0
X, y = make_classification(n_samples=400, weights=[0.8, 0.2], flip_y=0.05, random_state=RANDOM_STATE)
COUNTS = Counter(y.tolist())
FAST_ESTIMATOR = HistGradientBoostingClassifier(max_iter=20, random_state=RANDOM_STATE)
OVERSAMPLERS = [SMOTE(), GeometricSMOTE(), KMeansSMOTE(random_state=RANDOM_STATE)]
RNG = np.random.RandomState(RANDOM_STATE)
X_SEPARATED = np.vstack([RNG.normal(0, 1, (300, 2)), RNG.normal(8, 1, (60, 2))])
Y_SEPARATED = np.repeat([0, 1], [300, 60])
MINORITY_REGION = 4
MAX_ROUNDS = 2
EXPECTED_FAILED_CHECKS = {
    'check_samplers_fit_resample': 'Curation discards candidates, so a class can stay below the balance asked for.',
}
CHECKED_SAMPLERS = [CuratedOverSampler(estimator=FAST_ESTIMATOR, random_state=RANDOM_STATE)]


class MisplacedOverSampler(BaseOverSampler):
    """Oversampler that appends minority samples alternately near the minority and deep in the majority."""

    _sampling_type = 'over-sampling'

    def __init__(self, sampling_strategy='auto', random_state=None):
        super().__init__(sampling_strategy=sampling_strategy)
        self.random_state = random_state

    def _fit_resample(self, X, y):
        """Append the samples."""
        X_new, y_new = [X], [y]
        for label, n_samples in self.sampling_strategy_.items():
            centers = np.where(
                np.arange(n_samples)[:, None] % 2 == 0,
                X[y == label].mean(axis=0),
                X[y != label].mean(axis=0),
            )
            X_new.append(centers + np.random.RandomState(self.random_state).normal(0, 0.1, centers.shape))
            y_new.append(np.full(n_samples, label))
        return np.vstack(X_new), np.hstack(y_new)


def test_misplaced_samples_discarded():
    """Test that minority samples generated deep in the majority region are absent from the output."""
    sampler = CuratedOverSampler(MisplacedOverSampler(), random_state=RANDOM_STATE, max_rounds=1)
    with pytest.warns(UserWarning, match='Stopped after 1 rounds'):
        X_res, _ = sampler.fit_resample(X_SEPARATED, Y_SEPARATED)
    synthetic = X_res[Y_SEPARATED.size :]
    assert synthetic.size > 0
    assert np.all(synthetic.mean(axis=1) > MINORITY_REGION)
    assert not sampler.kept_mask_[1::2].any()


def test_originals_never_removed():
    """Test that every original sample comes first and unchanged."""
    X_res, y_res = CuratedOverSampler(random_state=RANDOM_STATE).fit_resample(X, y)
    np.testing.assert_array_equal(X_res[: X.shape[0]], X)
    np.testing.assert_array_equal(y_res[: y.size], y)


def test_round_limit_warning():
    """Test that the sampler warns with the counts per class when the round limit stops it."""
    sampler = CuratedOverSampler(confidence_threshold=1.0, max_rounds=MAX_ROUNDS, random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match=f'class 1: 0 of {COUNTS[0] - COUNTS[1]}'):
        _, y_res = sampler.fit_resample(X, y)
    assert Counter(y_res.tolist()) == COUNTS
    assert sampler.n_rounds_ == MAX_ROUNDS


def test_scores_available():
    """Test that the scores and the kept mask hold one entry per candidate."""
    sampler = CuratedOverSampler(random_state=RANDOM_STATE)
    _, y_res = sampler.fit_resample(X, y)
    n_candidates = sampler.candidate_labels_.size
    assert sampler.confidence_.shape == sampler.uncertainty_.shape == sampler.kept_mask_.shape == (n_candidates,)
    assert sampler.candidates_.shape == (n_candidates, X.shape[1])
    assert sampler.kept_mask_.sum() == y_res.size - y.size
    kept = sampler.kept_mask_
    assert np.all(sampler.confidence_[kept] >= sampler.confidence_threshold)
    assert np.all(sampler.uncertainty_[kept] <= sampler.uncertainty_threshold)


def test_non_appending_sampler():
    """Test that a sampler that removes samples is rejected."""
    with pytest.raises(NonAppendingSamplerError, match='did not return the original samples'):
        CuratedOverSampler(SMOTEENN(random_state=RANDOM_STATE)).fit_resample(X, y)


@pytest.mark.parametrize('oversampler', OVERSAMPLERS)
def test_wrapped_oversamplers(oversampler):
    """Test that the library's and imbalanced-learn's oversamplers can be curated."""
    sampler = CuratedOverSampler(oversampler, random_state=RANDOM_STATE)
    X_res, y_res = sampler.fit_resample(X, y)
    np.testing.assert_array_equal(X_res[: X.shape[0]], X)
    assert Counter(y_res.tolist())[1] <= COUNTS[0]
    assert sampler.kept_mask_.any()


def test_sparse_input():
    """Test that sparse input gives sparse output of the same format."""
    X_res, _ = CuratedOverSampler(random_state=RANDOM_STATE).fit_resample(sparse.csr_matrix(X), y)
    assert sparse.issparse(X_res)
    assert X_res.format == 'csr'


def test_reproducible():
    """Test that the same random state gives the same samples."""
    first = CuratedOverSampler(random_state=RANDOM_STATE).fit_resample(X, y)[0]
    second = CuratedOverSampler(random_state=RANDOM_STATE).fit_resample(X, y)[0]
    np.testing.assert_array_equal(first, second)


@parametrize_with_checks(CHECKED_SAMPLERS)
def test_sklearn_checks(estimator, check):
    """Test that the sampler passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(CHECKED_SAMPLERS, expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
