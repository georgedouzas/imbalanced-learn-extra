"""Test the generators of the generative family."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.generative import AdversarialRandomForest, ConditionalGAN, ForestFlow

RANDOM_STATE = 0
SEEDS = [0, 1, 2]
CLASS_SIZES = [200, 60]
CLASS_CENTERS = [0.0, 6.0]
RNG = np.random.RandomState(RANDOM_STATE)
X = np.vstack([RNG.normal(center, 1.0, (size, 2)) for center, size in zip(CLASS_CENTERS, CLASS_SIZES, strict=True)])
y = np.repeat([0, 1], CLASS_SIZES)
X_MINORITY = X[y == 1]
N_SAMPLES = 1000
CENTER_TOLERANCE = 1.0
GAN_CENTER_TOLERANCE = 1.5
FLOW_LEVELS = 3
N_FEATURES = 2
N_EPOCHS = 1000
FAST_FLOW = {'regressor': LinearRegression(), 'n_t': 10, 'duplicate_K': 10}
FOREST_GENERATORS = [
    ForestFlow(**FAST_FLOW, random_state=RANDOM_STATE),
    AdversarialRandomForest(n_estimators=10, random_state=RANDOM_STATE),
]
CHECKED_GENERATORS = [
    ConditionalGAN(n_epochs=2, random_state=RANDOM_STATE),
    *FOREST_GENERATORS,
]


def test_conditional_gan_training_moves_samples_to_the_class():
    """Test that training moves the samples of each class from where the untrained networks put them to its center."""
    untrained = ConditionalGAN(n_epochs=1, random_state=RANDOM_STATE).fit(X, y)
    trained = ConditionalGAN(n_epochs=N_EPOCHS, random_state=RANDOM_STATE).fit(X, y)
    for label, center in enumerate(CLASS_CENTERS):
        before = np.abs(untrained.sample(N_SAMPLES, label).mean(axis=0) - center).max()
        after = np.abs(trained.sample(N_SAMPLES, label).mean(axis=0) - center).max()
        assert after < before


@pytest.mark.parametrize('seed', SEEDS)
def test_conditional_gan_samples_the_class(seed):
    """Test that a trained conditional GAN samples each class near its center and within the data range."""
    cgan = ConditionalGAN(n_epochs=N_EPOCHS, random_state=seed).fit(X, y)
    for label, center in enumerate(CLASS_CENTERS):
        samples = cgan.sample(N_SAMPLES, label)
        assert np.all(np.abs(samples.mean(axis=0) - center) < GAN_CENTER_TOLERANCE)
        assert np.all((samples >= X.min(axis=0)) & (samples <= X.max(axis=0)))


def test_conditional_gan_reproducible():
    """Test that the same random state gives the same samples."""
    first = ConditionalGAN(n_epochs=5, random_state=RANDOM_STATE).fit(X, y).sample(10, 1)
    second = ConditionalGAN(n_epochs=5, random_state=RANDOM_STATE).fit(X, y).sample(10, 1)
    np.testing.assert_array_equal(first, second)


def test_conditional_gan_records_losses():
    """Test that the losses are recorded per epoch."""
    cgan = ConditionalGAN(n_epochs=5, random_state=RANDOM_STATE).fit(X, y)
    assert cgan.discriminator_loss_.shape == cgan.generator_loss_.shape == (5,)


def test_conditional_gan_string_labels():
    """Test that the classes can be strings."""
    cgan = ConditionalGAN(n_epochs=2, random_state=RANDOM_STATE).fit(X, np.where(y == 1, 'rare', 'common'))
    assert cgan.sample(3, 'rare').shape == (3, 2)


def test_conditional_gan_unknown_class():
    """Test that sampling a class not in the fit raises an error."""
    cgan = ConditionalGAN(n_epochs=2, random_state=RANDOM_STATE).fit(X, y)
    with pytest.raises(ValueError, match='not among the classes'):
        cgan.sample(3, 7)


@pytest.mark.parametrize('generator', [ConditionalGAN(), *FOREST_GENERATORS])
def test_sample_before_fit(generator):
    """Test that sampling an unfitted generator raises an error."""
    with pytest.raises(NotFittedError):
        clone(generator).sample(3, 1) if isinstance(generator, ConditionalGAN) else clone(generator).sample(3)


@pytest.mark.parametrize('generator', FOREST_GENERATORS)
def test_forest_generator_samples_the_class(generator):
    """Test that a forest generator samples near the fitted class and within its range."""
    samples = generator.fit(X_MINORITY).sample(N_SAMPLES)
    assert samples.shape == (N_SAMPLES, 2)
    assert np.all(np.abs(samples.mean(axis=0) - CLASS_CENTERS[1]) < CENTER_TOLERANCE)
    assert np.all((samples >= X_MINORITY.min(axis=0)) & (samples <= X_MINORITY.max(axis=0)))


@pytest.mark.parametrize('generator', FOREST_GENERATORS)
def test_forest_generator_reproducible(generator):
    """Test that the same random state gives the same samples."""
    first = generator.fit(X_MINORITY).sample(10)
    second = generator.fit(X_MINORITY).sample(10)
    np.testing.assert_array_equal(first, second)


def test_forest_flow_wraps_single_output_regressor():
    """Test that the default regressor, which predicts one output, is fitted per feature."""
    flow = ForestFlow(n_t=FLOW_LEVELS, duplicate_K=2, random_state=RANDOM_STATE).fit(X_MINORITY)
    assert len(flow.regressors_) == FLOW_LEVELS
    assert len(flow.regressors_[0].estimators_) == N_FEATURES
    assert flow.sample(4).shape == (4, 2)


def test_adversarial_random_forest_density():
    """Test that the leaf probabilities sum to one and that no leaf copies a single real row."""
    arf = AdversarialRandomForest(n_estimators=10, random_state=RANDOM_STATE).fit(X_MINORITY)
    assert arf.leaf_weights_.sum() == pytest.approx(1.0)
    assert np.all(arf.leaf_scale_.sum(axis=1) > 0)
    assert arf.accuracies_


@pytest.mark.parametrize('generator', FOREST_GENERATORS)
def test_forest_generator_constant_feature(generator):
    """Test that a constant feature stays constant in the samples."""
    X_constant = np.column_stack([X_MINORITY, np.ones(X_MINORITY.shape[0])])
    samples = clone(generator).fit(X_constant).sample(N_SAMPLES)
    np.testing.assert_array_equal(samples[:, -1], 1.0)


@parametrize_with_checks(CHECKED_GENERATORS)
def test_sklearn_checks(estimator, check):
    """Test that the generators pass the checks of scikit-learn."""
    check(estimator)
