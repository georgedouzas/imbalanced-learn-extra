"""Test the helpers shared across the package."""

import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.neighbors import KNeighborsClassifier

from imblearn_extra.utils import is_conditional, seed_unseeded


class Conditional:
    """Sample a given class."""

    def sample(self, n_samples, y):
        """Return no samples."""
        return []


class Unconditional:
    """Sample any class."""

    def sample(self, n_samples):
        """Return no samples."""
        return []


def test_seed_unseeded_sets_missing_seed():
    """Test that an estimator without a seed gets one drawn from the random state."""
    estimator = seed_unseeded(SMOTE(), np.random.RandomState(0))
    assert isinstance(estimator.random_state, int)


def test_seed_unseeded_keeps_seed():
    """Test that an estimator with a seed, or without a `random_state` parameter, is left unchanged."""
    assert seed_unseeded(SMOTE(random_state=3), np.random.RandomState(0)).random_state == 3  # noqa: PLR2004
    assert 'random_state' not in seed_unseeded(KNeighborsClassifier(), np.random.RandomState(0)).get_params()


def test_is_conditional():
    """Test that a generator is conditional when its `sample` takes `y`."""
    assert is_conditional(Conditional())
    assert not is_conditional(Unconditional())
