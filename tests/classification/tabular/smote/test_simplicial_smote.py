"""Test the clique complex and the simplicial oversamplers."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest
from imblearn.utils.estimator_checks import parametrize_with_checks as parametrize_with_imblearn_checks
from scipy import sparse
from scipy.optimize import nnls
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import parametrize_with_checks

from imblearn_extra.classification.tabular.clover import ClusterOverSampler
from imblearn_extra.classification.tabular.smote import (
    SimplicialADASYN,
    SimplicialBorderlineSMOTE,
    SimplicialSMOTE,
)
from imblearn_extra.classification.tabular.smote._simplicial_smote import (
    _maximal_cliques,
    _maximal_simplices,
    _neighbor_graph,
    _sample_simplices,
)

RANDOM_STATE = 0
X, y = make_classification(
    n_samples=120,
    n_features=4,
    n_informative=3,
    n_redundant=0,
    weights=[0.85, 0.15],
    flip_y=0.05,
    random_state=RANDOM_STATE,
)
N_SAMPLES = X.shape[0]
SAMPLERS = [
    SimplicialSMOTE(random_state=RANDOM_STATE),
    SimplicialBorderlineSMOTE(random_state=RANDOM_STATE),
    SimplicialADASYN(random_state=RANDOM_STATE),
]
CHECKED_SAMPLERS = [clone(sampler) for sampler in SAMPLERS]
TOLERANCE = 1e-8
DANGER_THRESHOLD = 0.5
MIN_SIMPLEX_SIZE = 2
GRAPH_SEEDS = range(10)
N_VERTICES = 9
EDGE_PROBABILITY = 0.5
MAX_DIMS = [1, 2, 3]
N_POINTS = 200


def in_simplex(point, vertices):
    """Return whether the point is a convex combination of the vertices."""
    system = np.vstack([vertices.T, np.ones(len(vertices))])
    weights, residual = nnls(system, np.append(point, 1.0))
    return residual < TOLERANCE and np.all(weights >= 0)


def separated_data():
    """Return two classes far apart, so that no minority sample has a neighbor of the other class."""
    rng = np.random.RandomState(RANDOM_STATE)
    X_sep = np.vstack([rng.normal(size=(40, 2)), rng.normal(loc=50, size=(10, 2))])
    return X_sep, np.array([0] * 40 + [1] * 10)


def random_graph(seed):
    """Return the adjacency sets of a random undirected graph."""
    rng = np.random.RandomState(seed)
    adjacency = [set() for _ in range(N_VERTICES)]
    for first, second in combinations(range(N_VERTICES), 2):
        if rng.uniform() < EDGE_PROBABILITY:
            adjacency[first].add(second)
            adjacency[second].add(first)
    return adjacency


def brute_force_cliques(adjacency):
    """Return every clique of the graph by checking every subset of vertices."""
    return [
        subset
        for size in range(1, len(adjacency) + 1)
        for subset in combinations(range(len(adjacency)), size)
        if all(second in adjacency[first] for first, second in combinations(subset, 2))
    ]


@pytest.mark.parametrize('seed', GRAPH_SEEDS)
def test_maximal_cliques(seed):
    """Test that the maximal cliques are the cliques contained in no larger clique."""
    adjacency = random_graph(seed)
    cliques = brute_force_cliques(adjacency)
    expected = [clique for clique in cliques if not any(set(clique) < set(other) for other in cliques)]
    assert _maximal_cliques(adjacency) == sorted(expected)


@pytest.mark.parametrize('max_dim', MAX_DIMS)
@pytest.mark.parametrize('seed', GRAPH_SEEDS)
def test_maximal_simplices(seed, max_dim):
    """Test that the maximal simplices of the skeleton are its cliques contained in no larger clique of it."""
    adjacency = random_graph(seed)
    skeleton = [clique for clique in brute_force_cliques(adjacency) if len(clique) <= max_dim + 1]
    expected = [clique for clique in skeleton if not any(set(clique) < set(other) for other in skeleton)]
    assert _maximal_simplices(adjacency, max_dim) == sorted(expected)


def test_neighbor_graph_is_symmetric():
    """Test that two samples are adjacent when either is a nearest neighbor of the other."""
    neighbors = np.array([[1], [2], [1]])
    assert _neighbor_graph(neighbors) == [{1}, {0, 2}, {1}]


@pytest.mark.parametrize('to_sparse', [False, True])
def test_sample_simplices_convex_combinations(to_sparse):
    """Test that every point has nonnegative weights summing to one on the vertices of its simplex."""
    simplices = [(0, 1), (1, 2, 3), (0, 2, 3, 4)]
    X = np.eye(5)
    points, drawn = _sample_simplices(
        sparse.csr_matrix(X) if to_sparse else X,
        simplices,
        N_POINTS,
        None,
        np.random.RandomState(RANDOM_STATE),
    )
    weights = points.toarray() if to_sparse else points
    assert set(drawn) == {0, 1, 2}
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert np.all(weights >= 0)
    for row, index in zip(weights, drawn, strict=True):
        assert set(np.flatnonzero(row)) <= set(simplices[index])


def test_sample_simplices_probabilities():
    """Test that simplices are drawn with the given probabilities."""
    _, drawn = _sample_simplices(
        np.eye(3),
        [(0, 1), (1, 2)],
        N_POINTS,
        np.array([0.0, 1.0]),
        np.random.RandomState(RANDOM_STATE),
    )
    assert set(drawn) == {1}


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_samples_lie_in_minority_simplices(sampler):
    """Test that every synthetic sample is a convex combination of the vertices of a drawn simplex."""
    sampler = clone(sampler)
    X_res, y_res = sampler.fit_resample(X, y)
    simplices = sampler.simplices_[1]
    assert all(MIN_SIMPLEX_SIZE <= len(simplex) <= sampler.max_dim + 1 for simplex in simplices)
    assert all(np.all(y[simplex] == 1) for simplex in simplices)
    for point in X_res[N_SAMPLES:]:
        assert any(in_simplex(point, X[simplex]) for simplex in simplices)
    assert Counter(y_res)[0] == Counter(y_res)[1]


def test_dimension_one_is_smote_sampling():
    """Test that with `max_dim=1` every simplex is an edge, so the samples lie on segments."""
    sampler = SimplicialSMOTE(max_dim=1, random_state=RANDOM_STATE)
    sampler.fit_resample(X, y)
    assert {len(simplex) for simplex in sampler.simplices_[1]} == {2}


def test_every_minority_sample_has_a_simplex():
    """Test that the symmetric graph leaves no minority sample isolated."""
    sampler = SimplicialSMOTE(random_state=RANDOM_STATE)
    sampler.fit_resample(X, y)
    vertices = set(np.concatenate(sampler.simplices_[1]))
    assert vertices == set(np.flatnonzero(y == 1))


def test_borderline_simplices_touch_danger():
    """Test that every simplex drawn by the borderline variant has a vertex in danger."""
    sampler = SimplicialBorderlineSMOTE(random_state=RANDOM_STATE)
    sampler.fit_resample(X, y)
    in_danger = sampler.in_danger_[1]
    assert in_danger.size
    neighbors = sampler.nn_m_.kneighbors(X[in_danger], return_distance=False)[:, 1:]
    other = (y[neighbors] != 1).mean(axis=1)
    assert np.all((other >= DANGER_THRESHOLD) & (other < 1))
    assert all(np.isin(simplex, in_danger).any() for simplex in sampler.simplices_[1])


def test_borderline_without_danger():
    """Test that a class without samples in danger gets no synthetic samples."""
    X_sep, y_sep = separated_data()
    X_res, _ = SimplicialBorderlineSMOTE(random_state=RANDOM_STATE).fit_resample(X_sep, y_sep)
    assert X_res.shape == X_sep.shape


def test_adasyn_difficulty():
    """Test that the difficulty of a sample is the share of its neighbors from other classes."""
    sampler = SimplicialADASYN(random_state=RANDOM_STATE)
    sampler.fit_resample(X, y)
    neighbors = sampler.nn_.kneighbors(X[y == 1], return_distance=False)[:, 1:]
    np.testing.assert_allclose(sampler.difficulty_[1], (y[neighbors] != 1).mean(axis=1))


def test_adasyn_without_difficulty():
    """Test that a class without difficult samples is rejected, as in ADASYN."""
    X_sep, y_sep = separated_data()
    with pytest.raises(RuntimeError, match='difficult'):
        SimplicialADASYN(random_state=RANDOM_STATE).fit_resample(X_sep, y_sep)


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_reproducible(sampler):
    """Test that the same data and random state give identical output."""
    X_first, y_first = clone(sampler).fit_resample(X, y)
    X_second, y_second = clone(sampler).fit_resample(X, y)
    np.testing.assert_array_equal(X_first, X_second)
    np.testing.assert_array_equal(y_first, y_second)


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_sparse_input(sampler):
    """Test that sparse input keeps its format and gives the samples of dense input."""
    X_sparse, _ = clone(sampler).fit_resample(sparse.csr_matrix(X), y)
    X_dense, _ = clone(sampler).fit_resample(X, y)
    assert sparse.issparse(X_sparse)
    assert X_sparse.format == 'csr'
    np.testing.assert_allclose(X_sparse.toarray(), X_dense)


def test_multiclass():
    """Test that every minority class is brought to the size of the majority class."""
    X_multi, y_multi = make_classification(
        n_samples=300,
        n_classes=3,
        n_informative=4,
        weights=[0.7, 0.2, 0.1],
        random_state=RANDOM_STATE,
    )
    _, y_res = SimplicialSMOTE(random_state=RANDOM_STATE).fit_resample(X_multi, y_multi)
    assert len(set(Counter(y_res).values())) == 1


@pytest.mark.parametrize('sampler', SAMPLERS)
def test_inside_cluster_oversampler(sampler):
    """Test that the samplers generate samples within the clusters of `ClusterOverSampler`."""
    cluster_sampler = ClusterOverSampler(
        oversampler=clone(sampler),
        clusterer=KMeans(n_clusters=2, n_init='auto', random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
    )
    X_res, y_res = cluster_sampler.fit_resample(X, y)
    assert X_res.shape[0] == y_res.size > N_SAMPLES


@parametrize_with_checks(CHECKED_SAMPLERS)
def test_sklearn_checks(estimator, check):
    """Test that the estimators pass the checks of scikit-learn."""
    check(estimator)


@parametrize_with_imblearn_checks(CHECKED_SAMPLERS)
def test_imblearn_checks(estimator, check):
    """Test that the samplers pass the checks of imbalanced-learn."""
    check(estimator)
