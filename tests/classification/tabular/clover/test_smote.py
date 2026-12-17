"""Test the _smote module."""

from collections import Counter, OrderedDict
from math import sqrt

import pytest
from imblearn.over_sampling import SMOTE
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import SOM, SOMO, DensityDistributor, GeometricSOMO, KMeansSMOTE
from imblearn_extra.classification.tabular.smote import GeometricSMOTE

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
KMEANS_SMOTE = KMeansSMOTE(random_state=RANDOM_STATE)
SOMO_SAMPLERS = [SOMO(random_state=RANDOM_STATE), GeometricSOMO(random_state=RANDOM_STATE)]
SAMPLERS = [KMEANS_SMOTE, *SOMO_SAMPLERS]
EXPECTED_FAILED_CHECKS = {
    'SOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
    'GeometricSOMO': {'check_samplers_pandas_sparse': PANDAS_SPARSE_REASON},
}
DISTRIBUTIONS = [(3, 2.0, 'auto', 0.3), (5, 1.5, 8, 0.5), (8, 'auto', 10, 0.8)]
N_CLUSTERS = [5, 6, 12]
PROPORTIONS = [0.0, 0.5, 1.0]
INVALID_ESTIMATORS = [-3, 0, -1.5, 2.0, AgglomerativeClustering(), [3, 5]]


def _expected_failed_checks(sampler):
    """Return the checks a sampler is expected to fail."""
    return EXPECTED_FAILED_CHECKS.get(type(sampler).__name__, {})


@pytest.mark.parametrize(('k_neighbors', 'threshold', 'exponent'), [params[:3] for params in DISTRIBUTIONS])
def test_kmeans_smote_fit(k_neighbors, threshold, exponent):
    """Test that the parameters of KMeansSMOTE reach its oversampler and its distributor."""
    sampler = clone(KMEANS_SMOTE).set_params(
        k_neighbors=k_neighbors,
        imbalance_ratio_threshold=threshold,
        distances_exponent=exponent,
    )
    sampler.fit(X, y)
    assert hasattr(sampler, 'random_state_')
    assert isinstance(sampler.oversampler_, SMOTE)
    assert sampler.oversampler_.k_neighbors == k_neighbors
    assert sampler.oversampler_.sampling_strategy == sampler.sampling_strategy
    assert isinstance(sampler.clusterer_, MiniBatchKMeans)
    assert isinstance(sampler.distributor_, DensityDistributor)
    assert sampler.distributor_.filtering_threshold == threshold
    assert sampler.distributor_.distances_exponent == exponent
    assert sampler.sampling_strategy_ == TARGETS


def test_kmeans_smote_default_clusterer():
    """Test that the default clusterer is a default mini-batch k-means."""
    sampler = clone(KMEANS_SMOTE).fit(X, y)
    assert isinstance(sampler.clusterer_, MiniBatchKMeans)
    assert sampler.clusterer_.n_clusters == MiniBatchKMeans().n_clusters


@pytest.mark.parametrize('n_clusters', N_CLUSTERS)
def test_kmeans_smote_number_of_clusters(n_clusters):
    """Test that an integer sets the number of clusters."""
    sampler = clone(KMEANS_SMOTE).set_params(kmeans_estimator=n_clusters).fit(X, y)
    assert isinstance(sampler.clusterer_, MiniBatchKMeans)
    assert sampler.clusterer_.n_clusters == n_clusters


@pytest.mark.parametrize('proportion', PROPORTIONS)
def test_kmeans_smote_proportion_of_samples(proportion):
    """Test that a float sets the number of clusters as a share of the samples."""
    sampler = clone(KMEANS_SMOTE).set_params(kmeans_estimator=proportion).fit(X, y)
    assert isinstance(sampler.clusterer_, MiniBatchKMeans)
    assert sampler.clusterer_.n_clusters == round((len(X) - 1) * proportion + 1)


@pytest.mark.parametrize('kmeans_estimator', [KMeans(), MiniBatchKMeans()])
def test_kmeans_smote_estimator(kmeans_estimator):
    """Test that a k-means estimator is cloned."""
    sampler = clone(KMEANS_SMOTE).set_params(kmeans_estimator=kmeans_estimator).fit(X, y)
    assert isinstance(sampler.clusterer_, type(kmeans_estimator))
    assert sampler.clusterer_ is not kmeans_estimator
    assert sampler.clusterer_.n_clusters == kmeans_estimator.n_clusters


@pytest.mark.parametrize('kmeans_estimator', INVALID_ESTIMATORS)
def test_kmeans_smote_invalid_estimator(kmeans_estimator):
    """Test that a number out of range and a clusterer other than k-means are rejected."""
    with pytest.raises(ValueError, match="The 'kmeans_estimator' parameter of KMeansSMOTE must be"):
        clone(KMEANS_SMOTE).set_params(kmeans_estimator=kmeans_estimator).fit(X, y)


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


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_fit_resample(sampler):
    """Test that resampling fits the clusterer and the distributor, with neighbors for the maps only."""
    fitted = clone(sampler)
    fitted.fit_resample(X, y)
    assert hasattr(fitted.clusterer_, 'labels_')
    assert hasattr(fitted.clusterer_, 'neighbors_') is (sampler is not KMEANS_SMOTE)
    assert hasattr(fitted.distributor_, 'intra_distribution_')
    assert hasattr(fitted.distributor_, 'inter_distribution_')


def test_somo_fit_resample_binary_default():
    """Test that the default SOMO balances a plain imbalanced binary dataset."""
    X_bin, y_bin = make_classification(500, weights=[0.9, 0.1], random_state=0)
    _, y_res = SOMO(random_state=0).fit_resample(X_bin, y_bin)
    assert len(set(Counter(y_res).values())) == 1


@parametrize_with_checks(SAMPLERS, expected_failed_checks=_expected_failed_checks)
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(SAMPLERS, expected_failed_checks=_expected_failed_checks)
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
