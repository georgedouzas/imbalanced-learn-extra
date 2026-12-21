"""Test the self-organizing map and the variants of SMOTE that use it."""

from collections import Counter, OrderedDict
from math import sqrt

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from minisom import MiniSom
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_classification
from sklearn.preprocessing import minmax_scale
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.clover import SOM, SOMO, DensityDistributor, GeometricSOMO, generate_labels_mapping
from imblearn_extra.classification.smote import GeometricSMOTE

RANDOM_STATE = 1
X, y = make_classification(
    random_state=RANDOM_STATE,
    n_classes=3,
    n_samples=5000,
    n_features=10,
    n_clusters_per_class=2,
    weights=[0.25, 0.45, 0.3],
    n_informative=5,
)
COUNTS = Counter(y)
TARGETS = OrderedDict({0: COUNTS[1] - COUNTS[0], 2: COUNTS[1] - COUNTS[2]})
PANDAS_SPARSE_REASON = (
    'imbalanced-learn runs this check on every sampler that accepts dataframes, ignoring the sparse tag, while the '
    'self-organizing map needs dense data.'
)
SOMO_SAMPLERS = [SOMO(random_state=RANDOM_STATE), GeometricSOMO(random_state=RANDOM_STATE)]
DISTRIBUTIONS = [(3, 2.0, 'auto', 0.3), (5, 1.5, 8, 0.5), (8, 'auto', 10, 0.8)]
N_CLUSTERS = [5, 6, 12]
PROPORTIONS = [0.0, 0.5, 1.0]
INVALID_ESTIMATORS = [-3, 0, -1.5, 2.0, AgglomerativeClustering(), [3, 5]]
GRIDS = [(4, 4), (3, 6), (6, 3), (2, 5)]
SOM_RANDOM_STATE = 5
X_SOM, _ = make_classification(random_state=SOM_RANDOM_STATE, n_samples=1000)
X_UNIFORM = np.random.RandomState(SOM_RANDOM_STATE).uniform(size=(2000, 2))
MINISOM_SETTINGS = [
    {},
    {'sigma_decay_function': 'inverse_decay_to_one'},
    {'sigma_decay_function': 'linear_decay_to_one'},
    {'init': 'pca'},
    {'n_iterations': 50},
]
EXPECTED_FAILED_CHECKS = {
    'SOM': {
        'check_clustering': (
            'The check sets n_clusters to match three blobs, which a map cannot do: its units split the blobs and the '
            'adjusted Rand score stays below the threshold.'
        ),
    },
    'SOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
    'GeometricSOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
}


def _expected_failed_checks(estimator):
    """Return the checks an estimator is expected to fail."""
    return EXPECTED_FAILED_CHECKS.get(type(estimator).__name__, {})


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
    som = SOM(random_state=SOM_RANDOM_STATE)
    assert not hasattr(som, 'labels_')
    assert not hasattr(som, 'neighbors_')
    assert not hasattr(som, 'algorithm_')
    assert not hasattr(som, 'n_columns_')
    assert not hasattr(som, 'n_rows_')
    assert not hasattr(som, 'labels_mapping_')


def test_fit_sparse_rejected():
    """Test that SOM rejects sparse input."""
    with pytest.raises(TypeError, match='SOM needs dense input'):
        SOM(random_state=SOM_RANDOM_STATE).fit(sparse.csr_matrix(X_SOM))


def test_fit():
    """Test the SOM fitting process."""
    n_rows = 5
    n_columns = 3
    som = SOM(n_rows=n_rows, n_columns=n_columns, random_state=SOM_RANDOM_STATE)
    som.fit(X_SOM)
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
    som = SOM(n_rows=n_rows, n_columns=n_columns, topology=topology, random_state=SOM_RANDOM_STATE).fit(X_SOM)
    assert {tuple(pair) for pair in som.neighbors_.tolist()} == _unit_distance_pairs(som)


@pytest.mark.parametrize(('topology', 'n_pairs'), [('rectangular', 27), ('hexagonal', 37)])
def test_fit_neighbors_full_grid(topology, n_pairs):
    """Test the number of adjacent pairs of a fully occupied 3 by 6 grid."""
    n_rows, n_columns = 3, 6
    som = SOM(n_rows=n_rows, n_columns=n_columns, topology=topology, random_state=SOM_RANDOM_STATE).fit(X_UNIFORM)
    assert len(som.labels_mapping_) == n_rows * n_columns
    assert len(som.neighbors_) == n_pairs


@pytest.mark.parametrize('settings', MINISOM_SETTINGS)
def test_fit_minisom_settings(settings):
    """Test that the decay, initialization, and iteration settings reach MiniSom."""
    som = SOM(n_rows=4, n_columns=4, random_state=SOM_RANDOM_STATE, **settings).fit(X_SOM)
    assert_allclose(som.algorithm_.get_weights(), _minisom_weights(som, X_SOM))


def test_fit_num_iteration_overrides_n_iterations():
    """Test that a num_iteration passed to fit overrides n_iterations."""
    som = SOM(n_rows=4, n_columns=4, random_state=SOM_RANDOM_STATE, n_iterations=10).fit(X_SOM, num_iteration=50)
    expected = SOM(n_rows=4, n_columns=4, random_state=SOM_RANDOM_STATE, n_iterations=50).fit(X_SOM)
    assert_allclose(som.algorithm_.get_weights(), expected.algorithm_.get_weights())


@pytest.mark.parametrize(('k_neighbors', 'ratio'), [(params[0], params[3]) for params in DISTRIBUTIONS])
def test_somo_fit(k_neighbors, ratio):
    """Test that SOMO has SMOTE and a distributor with a fixed threshold and exponent."""
    sampler = clone(SOMO_SAMPLERS[0]).set_params(k_neighbors=k_neighbors, distribution_ratio=ratio).fit(X, y)
    assert hasattr(sampler, 'random_state_')
    assert isinstance(sampler.oversampler_, SMOTE)
    assert sampler.oversampler_.k_neighbors == k_neighbors
    assert sampler.oversampler_.sampling_strategy == sampler.sampling_strategy
    assert isinstance(sampler.clusterer_, SOM)
    assert isinstance(sampler.distributor_, DensityDistributor)
    assert sampler.distributor_.filtering_threshold == 1
    assert sampler.distributor_.distances_exponent == 2  # noqa: PLR2004
    assert sampler.distributor_.distribution_ratio == ratio
    assert sampler.sampling_strategy_ == TARGETS


@pytest.mark.parametrize(('k_neighbors', 'threshold', 'exponent', 'ratio'), DISTRIBUTIONS)
def test_geometric_somo_fit(k_neighbors, threshold, exponent, ratio):
    """Test that the parameters of GeometricSOMO reach its oversampler and its distributor."""
    sampler = clone(SOMO_SAMPLERS[1]).set_params(
        k_neighbors=k_neighbors,
        imbalance_ratio_threshold=threshold,
        distances_exponent=exponent,
        distribution_ratio=ratio,
    )
    sampler.fit(X, y)
    assert hasattr(sampler, 'random_state_')
    assert isinstance(sampler.oversampler_, GeometricSMOTE)
    for name in ('k_neighbors', 'truncation_factor', 'deformation_factor', 'selection_strategy', 'sampling_strategy'):
        assert getattr(sampler.oversampler_, name) == getattr(sampler, name)
    assert isinstance(sampler.clusterer_, SOM)
    assert isinstance(sampler.distributor_, DensityDistributor)
    assert sampler.distributor_.filtering_threshold == threshold
    assert sampler.distributor_.distances_exponent == exponent
    assert sampler.distributor_.distribution_ratio == ratio
    assert sampler.sampling_strategy_ == TARGETS


@pytest.mark.parametrize('sampler', SOMO_SAMPLERS)
@pytest.mark.parametrize('som_estimator', [None, SOM(), SOM(n_rows=2, n_columns=3)])
def test_somo_estimator(sampler, som_estimator):
    """Test that the map is the default one, or a clone of the one given."""
    fitted = clone(sampler).set_params(som_estimator=som_estimator).fit(X, y)
    expected = SOM() if som_estimator is None else som_estimator
    assert isinstance(fitted.clusterer_, SOM)
    assert fitted.clusterer_ is not som_estimator
    assert (fitted.clusterer_.n_rows, fitted.clusterer_.n_columns) == (expected.n_rows, expected.n_columns)


@pytest.mark.parametrize('sampler', SOMO_SAMPLERS)
@pytest.mark.parametrize('som_estimator', [*N_CLUSTERS, *PROPORTIONS])
def test_somo_size(sampler, som_estimator):
    """Test that an integer or a share of the samples sets the side of a square map."""
    fitted = clone(sampler).set_params(som_estimator=som_estimator).fit(X, y)
    n_clusters = som_estimator if isinstance(som_estimator, int) else (len(X) - 1) * som_estimator + 1
    side = round(sqrt(n_clusters))
    assert (fitted.clusterer_.n_rows, fitted.clusterer_.n_columns) == (side, side)


@pytest.mark.parametrize('sampler', SOMO_SAMPLERS)
@pytest.mark.parametrize('som_estimator', [*INVALID_ESTIMATORS, SOM])
def test_somo_invalid_estimator(sampler, som_estimator):
    """Test that a number out of range and a clusterer other than a map are rejected."""
    with pytest.raises(ValueError, match=f"The 'som_estimator' parameter of {type(sampler).__name__} must be"):
        clone(sampler).set_params(som_estimator=som_estimator).fit(X, y)


@pytest.mark.parametrize('sampler', SOMO_SAMPLERS)
def test_somo_fit_resample(sampler):
    """Test that resampling fits the clusterer and the distributor."""
    fitted = clone(sampler)
    fitted.fit_resample(X, y)
    assert hasattr(fitted.clusterer_, 'labels_')
    assert hasattr(fitted.clusterer_, 'neighbors_')
    assert hasattr(fitted.distributor_, 'intra_distribution_')
    assert hasattr(fitted.distributor_, 'inter_distribution_')


def test_somo_fit_resample_binary_default():
    """Test that the default SOMO balances a plain imbalanced binary dataset."""
    X_bin, y_bin = make_classification(500, weights=[0.9, 0.1], random_state=0)
    _, y_res = SOMO(random_state=0).fit_resample(X_bin, y_bin)
    assert len(set(Counter(y_res).values())) == 1


@parametrize_with_checks(
    [SOM(random_state=SOM_RANDOM_STATE), *SOMO_SAMPLERS],
    expected_failed_checks=_expected_failed_checks,
)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(SOMO_SAMPLERS, expected_failed_checks=_expected_failed_checks)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
