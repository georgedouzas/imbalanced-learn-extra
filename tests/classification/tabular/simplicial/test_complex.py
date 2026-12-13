"""Test the clique complex and the simplex sampler."""

from itertools import combinations

import numpy as np
import pytest
from scipy import sparse

from imblearn_extra.classification.tabular.simplicial._complex import (
    maximal_cliques,
    maximal_simplices,
    neighbor_graph,
    sample_simplices,
)

RANDOM_STATE = 0
GRAPH_SEEDS = range(10)
N_VERTICES = 9
EDGE_PROBABILITY = 0.5
MAX_DIMS = [1, 2, 3]
N_POINTS = 200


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
    assert maximal_cliques(adjacency) == sorted(expected)


@pytest.mark.parametrize('max_dim', MAX_DIMS)
@pytest.mark.parametrize('seed', GRAPH_SEEDS)
def test_maximal_simplices(seed, max_dim):
    """Test that the maximal simplices of the skeleton are its cliques contained in no larger clique of it."""
    adjacency = random_graph(seed)
    skeleton = [clique for clique in brute_force_cliques(adjacency) if len(clique) <= max_dim + 1]
    expected = [clique for clique in skeleton if not any(set(clique) < set(other) for other in skeleton)]
    assert maximal_simplices(adjacency, max_dim) == sorted(expected)


def test_neighbor_graph_is_symmetric():
    """Test that two samples are adjacent when either is a nearest neighbor of the other."""
    neighbors = np.array([[1], [2], [1]])
    assert neighbor_graph(neighbors) == [{1}, {0, 2}, {1}]


@pytest.mark.parametrize('to_sparse', [False, True])
def test_sample_simplices_convex_combinations(to_sparse):
    """Test that every point has nonnegative weights summing to one on the vertices of its simplex."""
    simplices = [(0, 1), (1, 2, 3), (0, 2, 3, 4)]
    X = np.eye(5)
    points, drawn = sample_simplices(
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
    _, drawn = sample_simplices(np.eye(3), [(0, 1), (1, 2)], N_POINTS, np.array([0.0, 1.0]), np.random.RandomState(0))
    assert set(drawn) == {1}
