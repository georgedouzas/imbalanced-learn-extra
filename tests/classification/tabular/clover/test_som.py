"""Test the _som module."""

import numpy as np
import pytest
from minisom import MiniSom
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn.datasets import make_classification
from sklearn.preprocessing import minmax_scale
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import SOM, generate_labels_mapping

EXPECTED_FAILED_CHECKS = {
    'check_clustering': (
        'The check sets n_clusters to match three blobs, which a map cannot do: its units split the blobs and the '
        'adjusted Rand score stays below the threshold.'
    ),
}

GRIDS = [(4, 4), (3, 6), (6, 3), (2, 5)]
RANDOM_STATE = 5
X, _ = make_classification(random_state=RANDOM_STATE, n_samples=1000)
X_UNIFORM = np.random.RandomState(RANDOM_STATE).uniform(size=(2000, 2))
MINISOM_SETTINGS = [
    {},
    {'sigma_decay_function': 'inverse_decay_to_one'},
    {'sigma_decay_function': 'linear_decay_to_one'},
    {'init': 'pca'},
    {'n_iterations': 50},
]


def _unit_distance_pairs(som):
    """Return the cluster pairs whose units are one unit apart in MiniSom's coordinates."""
    xx, yy = som.algorithm_.get_euclidean_coordinates()
    units = sorted(som.labels_mapping_)
    return {
        (som.labels_mapping_[unit1], som.labels_mapping_[unit2])
        for index, unit1 in enumerate(units)
        for unit2 in units[index + 1 :]
        if np.isclose(np.hypot(xx[unit1] - xx[unit2], yy[unit1] - yy[unit2]), 1.0)
    }


def _minisom_weights(som, X):
    """Return the weights of a MiniSom trained directly with the settings and seed of the fitted SOM."""
    algorithm = MiniSom(
        x=som.n_rows_,
        y=som.n_columns_,
        input_len=X.shape[1],
        sigma=som.sigma,
        learning_rate=som.learning_rate,
        decay_function=som.decay_function,
        neighborhood_function=som.neighborhood_function,
        topology=som.topology,
        activation_distance=som.activation_distance,
        random_seed=som.random_state_,
        sigma_decay_function=som.sigma_decay_function,
    )
    X_scaled = minmax_scale(X.astype(np.float32))
    if som.init == 'pca':
        algorithm.pca_weights_init(X_scaled)
    algorithm.train(X_scaled, som.n_iterations)
    return algorithm.get_weights()


def test_generate_labels_mapping():
    """Test the generation of the labels mapping."""
    grid_labels = [(1, 1), (0, 0), (0, 1), (1, 0), (1, 1), (1, 0), (0, 1)]
    labels_mapping = {(0, 0): 0, (0, 1): 1, (1, 0): 2, (1, 1): 3}
    assert generate_labels_mapping(grid_labels) == labels_mapping


def test_no_fit():
    """Test the SOM initialization."""
    som = SOM(random_state=RANDOM_STATE)
    assert not hasattr(som, 'labels_')
    assert not hasattr(som, 'neighbors_')
    assert not hasattr(som, 'algorithm_')
    assert not hasattr(som, 'n_columns_')
    assert not hasattr(som, 'n_rows_')
    assert not hasattr(som, 'labels_mapping_')


def test_fit_sparse_rejected():
    """Test that SOM rejects sparse input."""
    with pytest.raises(TypeError, match='SOM needs dense input'):
        SOM(random_state=RANDOM_STATE).fit(sparse.csr_matrix(X))


def test_fit():
    """Test the SOM fitting process."""
    n_rows = 5
    n_columns = 3
    som = SOM(n_rows=n_rows, n_columns=n_columns, random_state=RANDOM_STATE)
    som.fit(X)
    assert all(np.unique(som.labels_) >= 0)
    assert all(np.unique(som.labels_) < n_rows * n_columns)
    assert som.n_rows_ == n_rows
    assert som.n_columns_ == n_columns
    assert hasattr(som, 'neighbors_')
    assert hasattr(som, 'algorithm_')
    assert hasattr(som, 'labels_mapping_')


@pytest.mark.parametrize('topology', ['rectangular', 'hexagonal'])
@pytest.mark.parametrize(('n_rows', 'n_columns'), GRIDS)
def test_fit_neighbors_unit_distance(topology, n_rows, n_columns):
    """Test that the neighbors are exactly the clusters whose units are one unit apart."""
    som = SOM(n_rows=n_rows, n_columns=n_columns, topology=topology, random_state=RANDOM_STATE).fit(X)
    assert {tuple(pair) for pair in som.neighbors_.tolist()} == _unit_distance_pairs(som)


@pytest.mark.parametrize(('topology', 'n_pairs'), [('rectangular', 27), ('hexagonal', 37)])
def test_fit_neighbors_full_grid(topology, n_pairs):
    """Test the number of adjacent pairs of a fully occupied 3 by 6 grid."""
    n_rows, n_columns = 3, 6
    som = SOM(n_rows=n_rows, n_columns=n_columns, topology=topology, random_state=RANDOM_STATE).fit(X_UNIFORM)
    assert len(som.labels_mapping_) == n_rows * n_columns
    assert len(som.neighbors_) == n_pairs


@pytest.mark.parametrize('settings', MINISOM_SETTINGS)
def test_fit_minisom_settings(settings):
    """Test that the decay, initialization, and iteration settings reach MiniSom."""
    som = SOM(n_rows=4, n_columns=4, random_state=RANDOM_STATE, **settings).fit(X)
    assert_allclose(som.algorithm_.get_weights(), _minisom_weights(som, X))


def test_fit_num_iteration_overrides_n_iterations():
    """Test that a num_iteration passed to fit overrides n_iterations."""
    som = SOM(n_rows=4, n_columns=4, random_state=RANDOM_STATE, n_iterations=10).fit(X, num_iteration=50)
    expected = SOM(n_rows=4, n_columns=4, random_state=RANDOM_STATE, n_iterations=50).fit(X)
    assert_allclose(som.algorithm_.get_weights(), expected.algorithm_.get_weights())


@parametrize_with_checks([SOM(random_state=RANDOM_STATE)], expected_failed_checks=lambda _: EXPECTED_FAILED_CHECKS)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)
