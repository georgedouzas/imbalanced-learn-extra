"""Build the clique complex of a neighborhood graph and sample points inside its simplices."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from itertools import combinations

import numpy as np
from scipy import sparse

from ...._types import FeatureArray, FloatArray, IntArray


def _bron_kerbosch(
    clique: set[int],
    candidates: set[int],
    excluded: set[int],
    adjacency: list[set[int]],
    cliques: list[tuple[int, ...]],
) -> None:
    """Append the maximal cliques that extend the clique, with pivoting on the vertex with most candidate neighbors."""
    if not candidates and not excluded:
        cliques.append(tuple(sorted(clique)))
        return
    pivot = max(candidates | excluded, key=lambda vertex: len(adjacency[vertex] & candidates))
    for vertex in sorted(candidates - adjacency[pivot]):
        _bron_kerbosch(
            clique | {vertex},
            candidates & adjacency[vertex],
            excluded & adjacency[vertex],
            adjacency,
            cliques,
        )
        candidates = candidates - {vertex}
        excluded = excluded | {vertex}


def neighbor_graph(neighbors: IntArray) -> list[set[int]]:
    """Return the adjacency sets of the symmetric k-nearest-neighbor graph.

    Two samples are adjacent when either is among the nearest neighbors of the other.

    Args:
        neighbors:
            The indices of the nearest neighbors of each sample, without the sample itself, one row per sample.

    Returns:
        The set of adjacent samples of each sample.
    """
    adjacency: list[set[int]] = [set() for _ in range(neighbors.shape[0])]
    for vertex, row in enumerate(neighbors):
        for neighbor in row:
            if neighbor != vertex:
                adjacency[vertex].add(int(neighbor))
                adjacency[int(neighbor)].add(vertex)
    return adjacency


def maximal_cliques(adjacency: list[set[int]]) -> list[tuple[int, ...]]:
    """Return the maximal cliques of a graph, each as sorted vertex indices, in sorted order.

    Args:
        adjacency:
            The set of adjacent vertices of each vertex.

    Returns:
        The maximal cliques.
    """
    cliques: list[tuple[int, ...]] = []
    _bron_kerbosch(set(), set(range(len(adjacency))), set(), adjacency, cliques)
    return sorted(cliques)


def maximal_simplices(adjacency: list[set[int]], max_dim: int) -> list[tuple[int, ...]]:
    """Return the maximal simplices of the `max_dim`-skeleton of the clique complex of a graph.

    They are the maximal cliques with at most `max_dim + 1` vertices and every clique of `max_dim + 1` vertices, which
    are the faces of the larger maximal cliques.

    Args:
        adjacency:
            The set of adjacent vertices of each vertex.

        max_dim:
            The maximum dimension of a simplex, one less than its number of vertices.

    Returns:
        The maximal simplices, each as sorted vertex indices, in sorted order.
    """
    simplices: set[tuple[int, ...]] = set()
    for clique in maximal_cliques(adjacency):
        if len(clique) <= max_dim + 1:
            simplices.add(clique)
        else:
            simplices.update(combinations(clique, max_dim + 1))
    return sorted(simplices)


def sample_simplices(
    X: FeatureArray,
    simplices: list[tuple[int, ...]],
    n_samples: int,
    probabilities: FloatArray | None,
    random_state: np.random.RandomState,
) -> tuple[FeatureArray, IntArray]:
    """Draw simplices with replacement and return a point of each, with flat Dirichlet barycentric weights.

    Args:
        X:
            The samples that are the vertices of the simplices, dense or sparse.

        simplices:
            The simplices, each as vertex indices.

        n_samples:
            The number of points to return.

        probabilities:
            The probability of drawing each simplex. When `None`, every simplex is equally likely.

        random_state:
            The random number generator.

    Returns:
        The points, dense when `X` is dense and sparse in CSR format otherwise, and the index of the simplex of each.
    """
    drawn = random_state.choice(len(simplices), size=n_samples, p=probabilities)
    rows: list[int] = []
    columns: list[int] = []
    weights: list[float] = []
    for row, index in enumerate(drawn):
        vertices = simplices[index]
        rows.extend([row] * len(vertices))
        columns.extend(vertices)
        weights.extend(random_state.dirichlet(np.ones(len(vertices))))
    barycentric = sparse.csr_array((weights, (rows, columns)), shape=(n_samples, X.shape[0]))
    points = barycentric @ X
    return (points.tocsr() if sparse.issparse(points) else np.asarray(points)), drawn
