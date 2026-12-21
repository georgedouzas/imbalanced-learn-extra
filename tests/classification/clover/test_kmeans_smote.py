"""Test the k-means variant of SMOTE."""

from collections import Counter, OrderedDict

import pytest
from imblearn.over_sampling import SMOTE
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans, MiniBatchKMeans
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.clover import DensityDistributor, KMeansSMOTE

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
KMEANS_SMOTE = KMeansSMOTE(random_state=RANDOM_STATE)
DISTRIBUTIONS = [(3, 2.0, 'auto'), (5, 1.5, 8), (8, 'auto', 10)]
N_CLUSTERS = [5, 6, 12]
PROPORTIONS = [0.0, 0.5, 1.0]
INVALID_ESTIMATORS = [-3, 0, -1.5, 2.0, AgglomerativeClustering(), [3, 5]]


@pytest.mark.parametrize(('k_neighbors', 'threshold', 'exponent'), DISTRIBUTIONS)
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


def test_kmeans_smote_fit_resample():
    """Test that resampling fits the clusterer and the distributor, without neighbors of the clusters."""
    sampler = clone(KMEANS_SMOTE)
    sampler.fit_resample(X, y)
    assert hasattr(sampler.clusterer_, 'labels_')
    assert not hasattr(sampler.clusterer_, 'neighbors_')
    assert hasattr(sampler.distributor_, 'intra_distribution_')
    assert hasattr(sampler.distributor_, 'inter_distribution_')


@parametrize_with_checks([KMEANS_SMOTE])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks([KMEANS_SMOTE])
def test_imblearn_checks(estimator, check):
    """Test that the sampler passes the checks of imbalanced-learn."""
    check(estimator)
