"""Test the _sampler module."""

from collections import Counter

import numpy as np
import pytest
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import BaseEstimator, clone
from sklearn.datasets import make_classification
from sklearn.utils import check_random_state
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.generative import (
    AdversarialRandomForest,
    ConditionalGAN,
    GenerativeOverSampler,
)
from imblearn_extra.errors import InvalidOutputError

RANDOM_STATE = 0
X, y = make_classification(n_samples=400, weights=[0.8, 0.2], random_state=RANDOM_STATE)
COUNTS = Counter(y.tolist())
X_MULTI, Y_MULTI = make_classification(
    n_samples=600,
    n_classes=3,
    n_informative=4,
    weights=[0.6, 0.3, 0.1],
    random_state=RANDOM_STATE,
)
OVERLAP_SIZES = [300, 100]
OVERLAP_RNG = np.random.RandomState(RANDOM_STATE)
X_OVERLAP = np.vstack(
    [OVERLAP_RNG.uniform(0, 2, (OVERLAP_SIZES[0], 1)), OVERLAP_RNG.uniform(1, 3, (OVERLAP_SIZES[1], 1))],
)
Y_OVERLAP = np.repeat([0, 1], OVERLAP_SIZES)
OVERLAP_BOUNDARY = 2.0
FAR_OFFSET = 100.0
MULTI_LABELS = ['common', 'medium', 'rare']
CHECKED_SAMPLERS = [GenerativeOverSampler(ConditionalGAN(n_epochs=2), random_state=RANDOM_STATE)]


class GaussianGenerator(BaseEstimator):
    """Unconditional generator that draws from a normal distribution with the mean and deviation of the data."""

    def __init__(self, offset=0.0, random_state=None):
        self.offset = offset
        self.random_state = random_state

    def fit(self, X):
        """Store the mean and deviation of the data."""
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.random_state_ = check_random_state(self.random_state)
        return self

    def sample(self, n_samples):
        """Draw from the normal distribution."""
        return self.random_state_.normal(self.mean_ + self.offset, self.scale_, (n_samples, self.mean_.size))


class ConditionalGaussianGenerator(BaseEstimator):
    """Conditional generator that draws from a normal distribution per class, recording the labels of its fit."""

    def __init__(self, random_state=None):
        self.random_state = random_state

    def fit(self, X, y):
        """Store the mean of each class."""
        self.labels_ = np.unique(y)
        self.means_ = {label: X[y == label].mean(axis=0) for label in self.labels_}
        self.random_state_ = check_random_state(self.random_state)
        return self

    def sample(self, n_samples, y):
        """Draw from the normal distribution of the class."""
        return self.random_state_.normal(self.means_[y], 1.0, (n_samples, self.means_[y].size))


class CopyGenerator(BaseEstimator):
    """Generator that returns real rows on even draws and rows far from the data on odd ones."""

    def fit(self, X):
        """Store the data."""
        self.X_ = X
        return self

    def sample(self, n_samples):
        """Return real rows and far rows in turn."""
        samples = self.X_[np.arange(n_samples) % self.X_.shape[0]].copy()
        samples[1::2] += FAR_OFFSET
        return samples


class FitOnlyGenerator:
    """Object without a sample method."""

    def fit(self, X):
        """Return the object."""
        return self


class SampleOnlyGenerator:
    """Object without a fit method."""

    def sample(self, n_samples):
        """Return zeros."""
        return np.zeros((n_samples, 1))


class WrongShapeGenerator(GaussianGenerator):
    """Generator that returns one feature too few."""

    def sample(self, n_samples):
        """Drop the first feature."""
        return super().sample(n_samples)[:, 1:]


def test_generator_protocol():
    """Test that the original samples come first, followed by the generated ones with their labels."""
    sampler = GenerativeOverSampler(GaussianGenerator(), random_state=RANDOM_STATE)
    X_res, y_res = sampler.fit_resample(X, y)
    np.testing.assert_array_equal(X_res[: X.shape[0]], X)
    np.testing.assert_array_equal(y_res[: y.size], y)
    assert Counter(y_res.tolist()) == {0: COUNTS[0], 1: COUNTS[0]}
    assert set(sampler.generators_) == {1}


def test_multiclass_strategy():
    """Test that every class reaches the size the sampling strategy asks for."""
    _, y_res = GenerativeOverSampler(GaussianGenerator(), random_state=RANDOM_STATE).fit_resample(X_MULTI, Y_MULTI)
    assert set(Counter(y_res.tolist()).values()) == {max(Counter(Y_MULTI.tolist()).values())}


@pytest.mark.parametrize(('generator', 'method'), [(FitOnlyGenerator(), 'sample'), (SampleOnlyGenerator(), 'fit')])
def test_missing_protocol(generator, method):
    """Test that a generator without a method of the protocol raises an error naming it."""
    with pytest.raises(TypeError, match=f'no `{method}` method'):
        GenerativeOverSampler(generator).fit_resample(X, y)


def test_wrong_output_shape():
    """Test that a generator returning the wrong shape raises an error."""
    with pytest.raises(InvalidOutputError, match='must return an array of shape'):
        GenerativeOverSampler(WrongShapeGenerator()).fit_resample(X, y)


def test_conditional_generator():
    """Test that a conditional generator is fitted once with the encoded classes and sampled per class."""
    y_strings = np.array(MULTI_LABELS)[Y_MULTI]
    sampler = GenerativeOverSampler(ConditionalGaussianGenerator(), random_state=RANDOM_STATE)
    _, y_res = sampler.fit_resample(X_MULTI, y_strings)
    generators = list(sampler.generators_.values())
    assert all(generator is generators[0] for generator in generators)
    assert generators[0].labels_.tolist() == [0, 1, 2]
    assert set(Counter(y_res.tolist()).values()) == {max(Counter(y_strings.tolist()).values())}


def test_overlap_class_unconditional():
    """Test that the generator of the minority class is fitted outside the overlap and that no overlap label returns."""
    sampler = GenerativeOverSampler(GaussianGenerator(), overlap_class=True, random_state=RANDOM_STATE)
    X_res, y_res = sampler.fit_resample(X_OVERLAP, Y_OVERLAP)
    assert sampler.overlap_indices_.size > 0
    assert set(y_res.tolist()) == {0, 1}
    assert sampler.generators_[1].mean_[0] > OVERLAP_BOUNDARY
    assert X_res[Y_OVERLAP.size :, 0].mean() > X_OVERLAP[Y_OVERLAP == 1, 0].mean()


def test_overlap_class_conditional():
    """Test that a conditional generator sees the overlap as one more class, never sampled."""
    sampler = GenerativeOverSampler(ConditionalGaussianGenerator(), overlap_class=True, random_state=RANDOM_STATE)
    _, y_res = sampler.fit_resample(X_OVERLAP, Y_OVERLAP)
    assert sampler.generators_[1].labels_.tolist() == [0, 1, 2]
    assert set(y_res.tolist()) == {0, 1}


def test_no_overlap_by_default():
    """Test that no sample is in the overlap by default."""
    sampler = GenerativeOverSampler(GaussianGenerator(), random_state=RANDOM_STATE)
    sampler.fit_resample(X_OVERLAP, Y_OVERLAP)
    assert sampler.overlap_indices_.size == 0


def test_copied_rows_rejected():
    """Test that copies of real rows are rejected, counted, and replaced."""
    sampler = GenerativeOverSampler(CopyGenerator(), random_state=RANDOM_STATE)
    with pytest.warns(UserWarning, match='samples short'):
        X_res, _ = sampler.fit_resample(X, y)
    synthetic = X_res[X.shape[0] :]
    assert not (synthetic[:, None, :] == X[None, :, :]).all(axis=2).any()
    assert sampler.n_rejected_[1] > 0


def test_memorization_check_disabled():
    """Test that no row is rejected without a quantile."""
    sampler = GenerativeOverSampler(CopyGenerator(), min_distance_quantile=None, random_state=RANDOM_STATE)
    _, y_res = sampler.fit_resample(X, y)
    assert sampler.n_rejected_[1] == 0
    assert Counter(y_res.tolist())[1] == COUNTS[0]


def test_small_class_warning():
    """Test that fitting a generator on few samples warns."""
    with pytest.warns(UserWarning, match='may memorize or collapse'):
        GenerativeOverSampler(GaussianGenerator(), random_state=RANDOM_STATE).fit_resample(X[:60], y[:60])


def test_unseeded_generator_seeded_by_sampler():
    """Test that the random state of the sampler makes an unseeded generator reproducible."""
    sampler = GenerativeOverSampler(AdversarialRandomForest(n_estimators=5), random_state=RANDOM_STATE)
    first = clone(sampler).fit_resample(X, y)
    second = clone(sampler).fit_resample(X, y)
    np.testing.assert_array_equal(first[0], second[0])


def test_default_generator_is_adversarial_random_forest():
    """Test that the default generator is an adversarial random forest."""
    sampler = GenerativeOverSampler(random_state=RANDOM_STATE)
    sampler.fit_resample(X, y)
    assert isinstance(sampler.generators_[1], AdversarialRandomForest)
    assert sampler.generator is None


@parametrize_with_checks(CHECKED_SAMPLERS)
def test_sklearn_checks(estimator, check):
    """Test that the sampler passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(CHECKED_SAMPLERS)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
