"""Test the helpers of the clustering-based samplers and the base distributor."""

from collections import Counter

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE, SVMSMOTE, BorderlineSMOTE, RandomOverSampler
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import (
    BaseDistributor,
    clone_modify,
    extract_inter_data,
    extract_intra_data,
    generate_in_cluster,
    modify_nn,
)

RANDOM_STATE = 1
X, y = make_classification(
    random_state=RANDOM_STATE,
    n_classes=3,
    n_samples=5000,
    n_features=10,
    n_clusters_per_class=2,
    weights=[0.2, 0.5, 0.3],
    n_informative=5,
)
OVERSAMPLERS = [
    RandomOverSampler(random_state=RANDOM_STATE),
    SMOTE(random_state=RANDOM_STATE),
    BorderlineSMOTE(random_state=RANDOM_STATE),
    SVMSMOTE(random_state=RANDOM_STATE),
]


def test_modify_nn_object():
    """Test modification of nearest neighbors.

    Object case.
    """
    n_neighbors = 3
    assert modify_nn(NearestNeighbors(n_neighbors=5), 3).n_neighbors == n_neighbors
    assert modify_nn(NearestNeighbors(n_neighbors=3), 3).n_neighbors == n_neighbors
    assert modify_nn(NearestNeighbors(n_neighbors=3), 5).n_neighbors == n_neighbors


def test_modify_nn_int():
    """Test modification of nearest neighbors.

    Integer case.
    """
    n_neighbors = 2
    assert modify_nn(5, 3) == n_neighbors
    assert modify_nn(3, 3) == n_neighbors
    assert modify_nn(2, 5) == n_neighbors


def test_clone_modify_ros():
    """Test cloning and modification of oversampler.

    Random oversampler case.
    """
    cloned_oversampler = clone_modify(OVERSAMPLERS[0], None, None)
    assert isinstance(cloned_oversampler, RandomOverSampler)


@pytest.mark.parametrize(
    'oversampler',
    [ovs for ovs in OVERSAMPLERS if not isinstance(ovs, RandomOverSampler)],
)
def test_clone_modify_single_min_sample(oversampler):
    """Test cloning and modification of oversampler.

    One minority class sample case.
    """
    class_label = 1
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    cloned_oversampler = clone_modify(oversampler, class_label, y_in_cluster)
    assert isinstance(cloned_oversampler, RandomOverSampler)


@pytest.mark.parametrize(
    'oversampler',
    [ovs for ovs in OVERSAMPLERS if not isinstance(ovs, RandomOverSampler)],
)
def test_clone_modify_neighbors(oversampler):
    """Test cloning and modification of oversampler.

    Neighbors based oversamplers case.
    """
    class_label = 2
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])
    n_minority_samples = Counter(y_in_cluster)[class_label]
    cloned_oversampler = clone_modify(oversampler, class_label, y_in_cluster)
    assert isinstance(cloned_oversampler, oversampler.__class__)
    if hasattr(cloned_oversampler, 'k_neighbors'):
        assert cloned_oversampler.k_neighbors == n_minority_samples - 1
    if hasattr(cloned_oversampler, 'm_neighbors'):
        assert cloned_oversampler.m_neighbors in (y_in_cluster.size - 1, 'deprecated')
    if hasattr(cloned_oversampler, 'n_neighbors'):
        assert cloned_oversampler.n_neighbors in (n_minority_samples - 1, 'deprecated')


def test_extract_intra_data():
    """Test extraction of in the clusters data.

    Multiclass case.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).reshape(-1, 1)
    y = np.array([0, 0, 0, 0, 1, 2, 2, 2, 0])
    cluster_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    intra_counts = {(1, 1): 4, (1, 2): 2, (2, 2): 0}
    clusters_data = extract_intra_data(X, y, cluster_labels, intra_counts)
    cluster_sampling_strategies, Xs, ys = zip(*clusters_data, strict=True)
    assert cluster_sampling_strategies == ({1: 4}, {2: 2})
    assert [X.tolist() for X in Xs] == [[[4.0], [5.0]], [[4.0], [6.0]]]
    assert [y.tolist() for y in ys] == [[0, 1], [0, 2]]


def test_extract_inter_data():
    """Test extraction of between clusters data.

    Multiclass case.
    """
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).reshape(-1, 1)
    y = np.array([1, 0, 0, 0, 1, 2, 2, 2, 0, 0, 1, 0])
    cluster_labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    inter_counts = {
        ((0, 1), (1, 1)): 2,
        ((1, 1), (2, 1)): 2,
        ((1, 2), (2, 2)): 3,
    }
    random_state = check_random_state(RANDOM_STATE)
    clusters_data = extract_inter_data(X, y, cluster_labels, inter_counts, random_state)
    cluster_sampling_strategies, Xs, ys = zip(*clusters_data, strict=True)
    assert cluster_sampling_strategies == (
        {1: 1},
        {1: 1},
        {1: 1},
        {1: 1},
        {2: 1},
        {2: 1},
        {2: 1},
    )
    assert [X.tolist() for X in Xs] == 2 * [[[1.0], [5.0], [2.0], [3.0], [4.0]]] + 2 * [
        [[5.0], [11.0], [4.0], [9.0], [10.0], [12.0]],
    ] + 2 * [[[6.0], [8.0], [4.0], [9.0], [10.0], [12.0]]] + [[[6.0], [7.0], [4.0], [9.0], [10.0], [12.0]]]
    assert [y.tolist() for y in ys] == 2 * [[1, 1, 0, 0, 0]] + 2 * [[1, 1, 0, 0, 0, 0]] + 3 * [[2, 2, 0, 0, 0, 0]]


@pytest.mark.parametrize('oversampler', OVERSAMPLERS)
def test_generate_in_cluster(oversampler):
    """Test generation in the clusters samples.

    Multiclass case.
    """
    oversampler = clone(oversampler)

    X_in_cluster = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).reshape(-1, 1)
    y_in_cluster = np.array([0, 0, 0, 0, 1, 2, 2, 2])

    # First class
    cluster_sampling_strategy = {1: 5}
    (class_label,) = cluster_sampling_strategy
    X_new, y_new = generate_in_cluster(oversampler, None, cluster_sampling_strategy, X_in_cluster, y_in_cluster)
    assert len(X_new) == len(y_new) <= cluster_sampling_strategy[1]
    np.testing.assert_array_equal(np.unique(X_new), np.array([5.0]))
    assert Counter(y_new)[class_label] == cluster_sampling_strategy[1]

    # Second class
    cluster_sampling_strategy = {2: 3}
    (class_label,) = cluster_sampling_strategy
    X_new, y_new = generate_in_cluster(oversampler, None, cluster_sampling_strategy, X_in_cluster, y_in_cluster)
    assert len(X_new) == len(y_new) <= cluster_sampling_strategy[2]
    assert Counter(y_new)[class_label] <= cluster_sampling_strategy[2]


def test_generate_in_cluster_random_state():
    """Test that the seed passed to the cluster job decides its draws, whatever the oversampler's seed."""
    X_in_cluster = np.arange(10.0).reshape(-1, 1)
    y_in_cluster = np.array([0] * 7 + [1] * 3)
    outputs = [
        generate_in_cluster(SMOTE(k_neighbors=2, random_state=state), None, {1: 4}, X_in_cluster, y_in_cluster, seed)[0]
        for state, seed in [(0, 5), (1, 5), (0, 6)]
    ]
    np.testing.assert_array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[0], outputs[2])


@pytest.mark.parametrize(("n_samples", "n_classes", "weights"), [(20, 2, [0.8, 0.2]), (10, 3, [0.6, 0.2, 0.2])])
def test_base_distributor_fit(n_samples, n_classes, weights):
    """Test that fit returns the distributor with the distributions in its attributes, and no `fit_distribute`."""
    X_class, y_class = make_classification(
        random_state=0,
        n_samples=n_samples,
        n_classes=n_classes,
        weights=weights,
        n_informative=5,
    )
    distributor = BaseDistributor().fit(X_class, y_class)
    assert len(distributor.majority_class_labels_) == 1
    assert distributor.majority_class_labels_[0] == 0
    np.testing.assert_array_equal(distributor.labels_, np.repeat(0, n_samples))
    np.testing.assert_array_equal(distributor.neighbors_, np.empty((0, 2)))
    assert distributor.intra_distribution_ == {(0, class_label): 1.0 for class_label in range(1, n_classes)}
    assert distributor.inter_distribution_ == {}
    assert not hasattr(distributor, 'fit_distribute')


@parametrize_with_checks([BaseDistributor()])
def test_sklearn_checks(estimator, check):
    """Test that the base distributor passes the checks of scikit-learn."""
    check(estimator)
