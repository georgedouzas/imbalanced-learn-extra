"""Generate samples inside the simplices of the clique complex of a class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from itertools import combinations
from numbers import Integral
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_neighbors_object
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import Tags, _safe_indexing, check_random_state
from sklearn.utils._param_validation import Interval

from ...._types import Array, FeatureArray, FloatArray, IntArray
from ....utils import stack_samples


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


def _neighbor_graph(neighbors: IntArray) -> list[set[int]]:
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


def _maximal_cliques(adjacency: list[set[int]]) -> list[tuple[int, ...]]:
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


def _maximal_simplices(adjacency: list[set[int]], max_dim: int) -> list[tuple[int, ...]]:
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
    for clique in _maximal_cliques(adjacency):
        if len(clique) <= max_dim + 1:
            simplices.add(clique)
        else:
            simplices.update(combinations(clique, max_dim + 1))
    return sorted(simplices)


def _sample_simplices(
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


class BaseSimplicialSMOTE(BaseOverSampler, metaclass=ABCMeta):
    """Generate samples inside the maximal simplices of the clique complex of each class to oversample."""

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **BaseOverSampler._parameter_constraints,
        'max_dim': [Interval(Integral, 1, None, closed='left')],
        'random_state': ['random_state'],
    }

    def __sklearn_tags__(self: Self) -> Tags:
        """Declare support for sparse input."""
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags

    @abstractmethod
    def _graph_neighbors(self: Self) -> int | NearestNeighbors:
        """Return the number of neighbors, or the nearest neighbors estimator, of the minority graph."""

    def _reset(self: Self) -> None:
        """Reset the fitted attributes that the variant fills per class."""

    def _select_simplices(
        self: Self,
        X: FeatureArray,
        y: Array,
        class_label: object,
        class_indices: IntArray,
        simplices: list[tuple[int, ...]],
    ) -> tuple[list[tuple[int, ...]], FloatArray | None]:
        """Return the simplices to draw from and their probabilities, `None` when equally likely."""
        return simplices, None

    def _fit_resample(self: Self, X: FeatureArray, y: Array) -> tuple[FeatureArray, Array]:
        """Generate the samples of every class to oversample inside the simplices of its clique complex."""
        random_state = check_random_state(self.random_state)
        self._reset()
        self.nn_k_ = check_neighbors_object('k_neighbors', self._graph_neighbors(), additional_neighbor=1)
        self.simplices_: dict[object, list[IntArray]] = {}
        X_new, y_new = [], []
        for class_label, n_samples in self.sampling_strategy_.items():
            if n_samples == 0:
                continue
            class_indices = np.flatnonzero(y == class_label)
            X_class = _safe_indexing(X, class_indices)
            neighbors = self.nn_k_.fit(X_class).kneighbors(X_class, return_distance=False)[:, 1:]
            simplices = _maximal_simplices(_neighbor_graph(neighbors), self.max_dim)
            simplices, probabilities = self._select_simplices(X, y, class_label, class_indices, simplices)
            self.simplices_[class_label] = [class_indices[list(simplex)] for simplex in simplices]
            if not simplices:
                continue
            X_class_new, _ = _sample_simplices(X_class, simplices, n_samples, probabilities, random_state)
            X_new.append(X_class_new.astype(X.dtype))
            y_new.append(np.full(n_samples, class_label, dtype=y.dtype))
        return stack_samples(X, X_new), np.hstack([y, *y_new])
