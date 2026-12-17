"""Test the _distribution module."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import BaseDistributor, DensityDistributor

X = np.array(
    [
        [1.0, 1.0],
        [1.0, 2.0],
        [1.5, 1.5],
        [-1.0, 1.0],
        [-1.0, 1.5],
        [-1.0, -1.0],
        [2.0, -1.0],
        [2.5, -1.0],
        [2.5, -1.5],
        [2.0, -1.5],
        [2.0, -2.0],
        [2.0, -2.5],
        [3.0, -1.0],
        [2.0, -1.0],
        [4.0, -1.0],
    ],
)
y_bin = np.array([1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1])
y_multi = np.array([0, 1, 2, 1, 2, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2])
y_partial_tie = np.array([0, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1, 1, 2])
y_full_tie = np.array([0, 1, 2, 1, 2, 1, 2, 2, 0, 0, 0, 0, 1, 1, 2])
LABELS = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4])
NEIGHBORS_BIN = np.array([(0, 1), (0, 2), (0, 3), (4, 2), (2, 3)])
NEIGHBORS_MULTI = np.array([(0, 1), (1, 4), (2, 3)])
DISTRIBUTOR = DensityDistributor(filtering_threshold=0.6, distances_exponent=1)


@pytest.mark.parametrize(("n_samples", "n_classes", "weights"), [(20, 2, [0.8, 0.2]), (10, 3, [0.6, 0.2, 0.2])])
def test_fit(n_samples, n_classes, weights):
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


def test_filtered_clusters_binary():
    """Test the identification of filtered clusters.

    Binary case.
    """
    distributor = clone(DISTRIBUTOR).fit(X, y_bin, LABELS)
    assert distributor.filtered_clusters_ == [(0, 1), (2, 1), (4, 1)]


def test_filtered_clusters_multiclass():
    """Test the identification of filtered clusters.

    Multiclass case.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_multi, LABELS)
    assert distributor.filtered_clusters_ == [
        (0, 1),
        (0, 2),
        (1, 1),
        (1, 2),
        (4, 1),
        (4, 2),
    ]


def test_filtered_clusters_multiclass_partial_tie():
    """Test the identification of filtered clusters.

    Multiclass case with partial tie.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_partial_tie, LABELS)
    assert distributor.filtered_clusters_ == [(1, 2), (4, 2)]


def test_filtered_clusters_multiclass_full_tie():
    """Test the identification of filtered clusters.

    Multiclass case with full tie.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_full_tie, LABELS)
    assert distributor.filtered_clusters_ == []


def test_clusters_density_binary():
    """Test the filtered clusters density.

    Binary case.
    """
    distributor = clone(DISTRIBUTOR).fit(X, y_bin, LABELS)
    assert distributor.clusters_density_ == {(0, 1): 2.0, (2, 1): 2.25, (4, 1): 2.25}


def test_clusters_density_multiclass():
    """Test the filtered clusters density.

    Multiclass case.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_multi, LABELS)
    assert distributor.clusters_density_ == {
        (0, 1): 2.0,
        (0, 2): 2.0,
        (1, 1): 2.0,
        (1, 2): 2.0,
        (4, 1): 2.0,
        (4, 2): 2.0,
    }


def test_clusters_density_multiclass_partial_tie():
    """Test filtered clusters density.

    Multiclass case with partial tie.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_partial_tie, LABELS)
    assert distributor.clusters_density_ == {
        (1, 2): 4.0,
        (4, 2): 4.0,
    }


def test_clusters_density_multiclass_full_tie():
    """Test filtered clusters density.

    Multiclass case with full tie.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_full_tie, LABELS)
    assert distributor.clusters_density_ == {}


def test_clusters_density_no_filtered():
    """Test filter clusters density.

    No filtered clusters case.
    """
    X = np.arange(0.0, 5.0).reshape(-1, 1)
    y = np.array([0, 0, 0, 1, 1])
    labels = np.array([-1, -1, -1, -1, -1])
    distributor = clone(DISTRIBUTOR).set_params().fit(X, y, labels)
    assert distributor.clusters_density_ == {}


def test_raise_error_filtering_threshold():
    """Test raise error for filtering threshold.

    Value and type error cases.
    """
    with pytest.raises(ValueError, match="The 'filtering_threshold' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(filtering_threshold=-1.0).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'filtering_threshold' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(filtering_threshold=None).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'filtering_threshold' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(filtering_threshold='value').fit(X, y_bin, LABELS)


def test_raise_error_distances_exponent():
    """Test raise error for distances exponent.

    Value and type error cases.
    """
    with pytest.raises(ValueError, match="The 'distances_exponent' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distances_exponent=-1.0).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'distances_exponent' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distances_exponent=None).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'distances_exponent' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distances_exponent='value').fit(X, y_bin, LABELS)


def test_raise_error_sparsity_based():
    """Test raise error for sparsity based.

    Type error case.
    """
    with pytest.raises(ValueError, match="The 'sparsity_based' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(sparsity_based=None).fit(X, y_bin, LABELS)


def test_raise_error_distribution_ratio():
    """Test raise error for distribution ratio.

    Type error case.
    """
    with pytest.raises(ValueError, match="The 'distribution_ratio' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distribution_ratio=-1.0).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'distribution_ratio' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distribution_ratio=2.0).fit(X, y_bin, LABELS)
    with pytest.raises(ValueError, match="The 'distribution_ratio' parameter of DensityDistributor must be"):
        clone(DISTRIBUTOR).set_params(distribution_ratio='value').fit(X, y_bin, LABELS)


def test_raise_error_no_neighbors_distribution_ratio():
    """Test distribution ratio.

    No neighbors value error case.
    """
    with pytest.raises(
        ValueError,
        match=(r'Parameter `distribution_ratio` should be equal to 1.0, when `neighbors` parameter is `None`.'),
    ):
        clone(DISTRIBUTOR).set_params(distribution_ratio=0.5).fit(X, y_bin, LABELS, neighbors=None)


def test_fit_density_default():
    """Test fit method.

    Default initialization case.
    """
    distributor = clone(DISTRIBUTOR).fit(X, y_bin, None, None)
    assert distributor.majority_class_labels_ == [0]
    assert hasattr(distributor, 'filtered_clusters_')
    assert hasattr(distributor, 'clusters_density_')
    np.testing.assert_array_equal(distributor.labels_, np.repeat(0, len(X)))
    np.testing.assert_array_equal(distributor.neighbors_, np.empty((0, 2)))
    assert distributor.intra_distribution_ == {(0, 1): 1.0}
    assert distributor.inter_distribution_ == {}


def test_fit_binary_intra():
    """Test fit method.

    Binary and intra-cluster generation case.
    """
    distributor = clone(DISTRIBUTOR).fit(X, y_bin, LABELS)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 1)], 9.0 / 25.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(2, 1)], 8.0 / 25.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 1)], 8.0 / 25.0)


def test_fit_multiclass_intra():
    """Test fit method.

    Multiclass and intra-cluster generation case.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_multi, LABELS)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 1)], 1.0 / 3.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 1)], 1.0 / 3.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 1)], 1.0 / 3.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 2)], 1.0 / 3.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 2)], 1.0 / 3.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 2)], 1.0 / 3.0)


def test_fit_multiclass_intra_partial_tie():
    """Test fit method.

    Multiclass intra-cluster generation and partial tie case.
    """
    distributor = clone(DISTRIBUTOR).set_params(filtering_threshold=1.0).fit(X, y_partial_tie, LABELS)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 2)], 0.5)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 2)], 0.5)


def test_fit_binary_inter():
    """Test fit method.

    Binary and inter-cluster generation case.
    """
    distributor = clone(DISTRIBUTOR).set_params(distribution_ratio=0.0).fit(X, y_bin, LABELS, NEIGHBORS_BIN)
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_BIN)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 1), (2, 1))], 18.0 / 35.0)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((4, 1), (2, 1))], 17.0 / 35.0)


def test_fit_multiclass_inter():
    """Test fit method.

    Multiclass and inter-cluster generation case.
    """
    distributor = (
        clone(DISTRIBUTOR)
        .set_params(distribution_ratio=0.0, filtering_threshold=1.0)
        .fit(X, y_multi, LABELS, NEIGHBORS_MULTI)
    )
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_MULTI)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 1), (1, 1))], 0.5)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 1), (4, 1))], 0.5)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 2), (1, 2))], 0.5)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 2), (4, 2))], 0.5)


def test_fit_multiclass_inter_partial_tie():
    """Test fit method.

    Multiclass, intra-cluster generation and partial tie case.
    """
    distributor = (
        clone(DISTRIBUTOR)
        .set_params(distribution_ratio=0.0, filtering_threshold=1.0)
        .fit(X, y_partial_tie, LABELS, NEIGHBORS_MULTI)
    )
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_MULTI)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 2), (4, 2))], 1)


def test_fit_binary_intra_inter():
    """Test fit method.

    Binary, intra-cluster generation and inter-cluster generation case.
    """
    distributor = clone(DISTRIBUTOR).set_params(distribution_ratio=0.5).fit(X, y_bin, LABELS, NEIGHBORS_BIN)
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_BIN)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 1)], 9.0 / 50.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(2, 1)], 8.0 / 50.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 1)], 8.0 / 50.0)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 1), (2, 1))], 18.0 / 70.0)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((4, 1), (2, 1))], 17.0 / 70.0)


def test_fit_multiclass_intra_inter():
    """Test fit method.

    Multiclass, intra-cluster generation and inter-cluster generation case.
    """
    distributor = (
        clone(DISTRIBUTOR)
        .set_params(distribution_ratio=0.5, filtering_threshold=1.0)
        .fit(X, y_multi, LABELS, NEIGHBORS_MULTI)
    )
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_MULTI)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 1)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 1)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 1)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 2)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 2)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 2)], 1.0 / 6.0)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 1), (1, 1))], 0.25)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 1), (4, 1))], 0.25)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((0, 2), (1, 2))], 0.25)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 2), (4, 2))], 0.25)


def test_fit_multiclass_intra_inter_partial_tie():
    """Test fit method.

    Multiclass, intra-cluster generation, inter-cluster generation case and partial tie case.
    """
    distributor = (
        clone(DISTRIBUTOR)
        .set_params(distribution_ratio=0.5, filtering_threshold=1.0)
        .fit(X, y_partial_tie, LABELS, NEIGHBORS_MULTI)
    )
    np.testing.assert_equal(distributor.labels_, LABELS)
    np.testing.assert_equal(distributor.neighbors_, NEIGHBORS_MULTI)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(1, 2)], 1.0 / 4.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 2)], 1.0 / 4.0)
    np.testing.assert_almost_equal(distributor.inter_distribution_[((1, 2), (4, 2))], 0.5)


@pytest.mark.parametrize('distribution_ratio', [0.0, 0.5])
def test_fit_no_adjacent_filtered_clusters(distribution_ratio):
    """Test that a class without adjacent filtered clusters puts its whole share inside its clusters."""
    neighbors = np.array([(0, 1), (1, 3)])
    distributor = clone(DISTRIBUTOR).set_params(distribution_ratio=distribution_ratio).fit(X, y_bin, LABELS, neighbors)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(0, 1)], 9.0 / 25.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(2, 1)], 8.0 / 25.0)
    np.testing.assert_almost_equal(distributor.intra_distribution_[(4, 1)], 8.0 / 25.0)
    assert distributor.inter_distribution_ == {}


@parametrize_with_checks([BaseDistributor(), DISTRIBUTOR])
def test_sklearn_checks(estimator, check):
    """Test that the estimator passes the checks of scikit-learn."""
    check(estimator)
