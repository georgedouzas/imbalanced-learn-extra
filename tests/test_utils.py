"""Test the helpers shared across the package."""

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from imblearn_extra.utils import is_conditional, seed_unseeded, share_of_other_classes, stack_samples, to_dense

X = np.array([[1, 0], [0, 2]])
BLOCKS = [np.array([[0, 3]]), np.array([[4, 0]])]
STACKED = [[1, 0], [0, 2], [0, 3], [4, 0]]
CONTAINERS = [np.asarray, sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array, sparse.csc_array]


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


@pytest.mark.parametrize('container', CONTAINERS)
def test_stack_samples(container):
    """Test that the blocks come after the data, dense or sparse, in the type and format of the data."""
    data = container(X)
    for blocks in (BLOCKS, [sparse.csr_array(block) for block in BLOCKS] if sparse.issparse(data) else BLOCKS, []):
        stacked = stack_samples(data, blocks)
        assert type(stacked) is type(data)
        assert getattr(stacked, 'format', None) == getattr(data, 'format', None)
        assert to_dense(stacked).tolist() == STACKED[: len(X) + len(blocks)]


@pytest.mark.parametrize('container', CONTAINERS)
def test_to_dense(container):
    """Test that any container gives the dense array, and a dense array itself."""
    data = container(X)
    assert to_dense(data).tolist() == X.tolist()
    assert (to_dense(data) is data) is isinstance(data, np.ndarray)


def test_share_of_other_classes():
    """Test that the share counts the neighbors of another class, without the sample itself."""
    data, labels = np.array([[0.0], [1.0], [1.5], [9.0]]), np.array([0, 0, 1, 1])
    shares = share_of_other_classes(NearestNeighbors(n_neighbors=3), data, labels, np.arange(len(labels)))
    assert shares.tolist() == [0.5, 0.5, 1.0, 0.5]
