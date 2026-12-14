"""Build the clique complex of the minority neighborhood graph and oversample inside its simplices."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from itertools import combinations
from numbers import Integral
from typing import ClassVar, Self

import numpy as np
from imblearn.over_sampling.base import BaseOverSampler
from imblearn.utils import check_neighbors_object
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import Tags, _safe_indexing, check_random_state
from sklearn.utils._param_validation import HasMethods, Interval

from ...._types import Array, FeatureArray, FloatArray, IntArray, RandomStateLike

DANGER_SHARE = 0.5
NEIGHBORS_CONSTRAINT = [Interval(Integral, 1, None, closed='left'), HasMethods(['kneighbors', 'kneighbors_graph'])]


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


def _neighbors_from_other_classes(
    nn: NearestNeighbors,
    X: FeatureArray,
    y: Array,
    class_indices: IntArray,
    class_label: object,
) -> FloatArray:
    """Return the share of the nearest neighbors of each sample of the class that belong to another class."""
    neighbors = nn.fit(X).kneighbors(_safe_indexing(X, class_indices), return_distance=False)[:, 1:]
    return (y[neighbors] != class_label).mean(axis=1)


class _BaseSimplicialSMOTE(BaseOverSampler):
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

    def _graph_neighbors(self: Self) -> int | NearestNeighbors:
        """Return the number of neighbors, or the nearest neighbors estimator, of the minority graph."""
        raise NotImplementedError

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
        X_resampled, y_resampled = [X], [y]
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
            X_new, _ = _sample_simplices(X_class, simplices, n_samples, probabilities, random_state)
            X_resampled.append(X_new.astype(X.dtype))
            y_resampled.append(np.full(n_samples, class_label, dtype=y.dtype))
        if isinstance(X, np.ndarray):
            return np.vstack(X_resampled), np.hstack(y_resampled)
        return type(X)(sparse.vstack(X_resampled, format=X.format)), np.hstack(y_resampled)


class SimplicialSMOTE(_BaseSimplicialSMOTE):
    """Simplicial SMOTE, which generates samples inside the simplices of the minority neighborhood complex.

    SMOTE places each synthetic sample on the segment between a minority sample and one of its neighbors, so it fills
    only the edges of the minority neighborhood graph. Simplicial SMOTE (Kachan, Savchenko, Gusev, KDD 2025) builds the
    symmetric k-nearest-neighbor graph of each class to oversample, in which two samples are adjacent when either is
    among the nearest neighbors of the other, and the clique complex of that graph. It draws maximal simplices of
    dimension at most `max_dim` uniformly with replacement, and places each synthetic sample at a convex combination of
    the vertices of its simplex, with weights from a flat Dirichlet distribution. With `max_dim=1`, the simplices are
    edges and the samples lie on segments, as in SMOTE.

    The number of simplices grows quickly with `k_neighbors` and `max_dim`. Dirichlet weights over many vertices
    concentrate near the barycenter of the simplex.

    Args:
        sampling_strategy:
            The sampling strategy, with the meaning it has in imbalanced-learn.

        k_neighbors:
            If `int`, the number of nearest neighbors of each sample in the graph of its class. If an object, a
            nearest neighbors estimator whose `n_neighbors` counts the sample itself.

        max_dim:
            The maximum dimension of a simplex, one less than its number of vertices.

        random_state:
            Control the randomization of the algorithm.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per class.

        nn_k_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator of the graph, last fitted on the last class oversampled.

        simplices_ (dict[int, list[numpy.ndarray]]):
            The simplices drawn from per class oversampled, each as the indices of its vertices in the input.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.smote import SimplicialSMOTE
        >>> X, y = make_classification(weights=[0.9, 0.1], random_state=0)
        >>> X_res, y_res = SimplicialSMOTE(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 90), (1, 90)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **_BaseSimplicialSMOTE._parameter_constraints,
        'k_neighbors': NEIGHBORS_CONSTRAINT,
    }

    def __init__(
        self: Self,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] = 'auto',
        k_neighbors: int | NearestNeighbors = 5,
        max_dim: int = 3,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.k_neighbors = k_neighbors
        self.max_dim = max_dim
        self.random_state = random_state

    def _graph_neighbors(self: Self) -> int | NearestNeighbors:
        """Return the nearest neighbors of the minority graph."""
        return self.k_neighbors


class SimplicialBorderlineSMOTE(_BaseSimplicialSMOTE):
    """Simplicial Borderline-SMOTE, which generates samples inside the minority simplices that touch the border.

    As in Borderline-SMOTE, a minority sample is in danger when at least half, but not all, of its `m_neighbors`
    nearest neighbors among all samples belong to other classes. Among the maximal simplices of the clique complex of
    the symmetric `k_neighbors` graph of the class, as in
    [`SimplicialSMOTE`][imblearn_extra.classification.tabular.smote.SimplicialSMOTE], only those with a vertex
    in danger are drawn, uniformly with replacement. When no sample of a class is in danger, no sample of it is
    generated.

    Args:
        sampling_strategy:
            The sampling strategy, with the meaning it has in imbalanced-learn.

        k_neighbors:
            If `int`, the number of nearest neighbors of each sample in the graph of its class. If an object, a
            nearest neighbors estimator whose `n_neighbors` counts the sample itself.

        m_neighbors:
            If `int`, the number of nearest neighbors among all samples that decide whether a sample is in danger. If
            an object, a nearest neighbors estimator whose `n_neighbors` counts the sample itself.

        max_dim:
            The maximum dimension of a simplex, one less than its number of vertices.

        random_state:
            Control the randomization of the algorithm.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per class.

        nn_k_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator of the graph, last fitted on the last class oversampled.

        nn_m_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator that decides the samples in danger, fitted on all samples.

        in_danger_ (dict[int, numpy.ndarray]):
            The indices in the input of the samples in danger per class oversampled.

        simplices_ (dict[int, list[numpy.ndarray]]):
            The simplices drawn from per class oversampled, each as the indices of its vertices in the input.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.smote import SimplicialBorderlineSMOTE
        >>> X, y = make_classification(weights=[0.9, 0.1], flip_y=0.05, random_state=0)
        >>> X_res, y_res = SimplicialBorderlineSMOTE(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 88), (1, 88)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **_BaseSimplicialSMOTE._parameter_constraints,
        'k_neighbors': NEIGHBORS_CONSTRAINT,
        'm_neighbors': NEIGHBORS_CONSTRAINT,
    }

    def __init__(
        self: Self,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] = 'auto',
        k_neighbors: int | NearestNeighbors = 5,
        m_neighbors: int | NearestNeighbors = 10,
        max_dim: int = 3,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.k_neighbors = k_neighbors
        self.m_neighbors = m_neighbors
        self.max_dim = max_dim
        self.random_state = random_state

    def _graph_neighbors(self: Self) -> int | NearestNeighbors:
        """Return the nearest neighbors of the minority graph."""
        return self.k_neighbors

    def _reset(self: Self) -> None:
        """Reset the samples in danger."""
        self.in_danger_: dict[object, IntArray] = {}

    def _select_simplices(
        self: Self,
        X: FeatureArray,
        y: Array,
        class_label: object,
        class_indices: IntArray,
        simplices: list[tuple[int, ...]],
    ) -> tuple[list[tuple[int, ...]], FloatArray | None]:
        """Return the simplices with a vertex in danger, equally likely."""
        self.nn_m_ = check_neighbors_object('m_neighbors', self.m_neighbors, additional_neighbor=1)
        other = _neighbors_from_other_classes(self.nn_m_, X, y, class_indices, class_label)
        in_danger = (other >= DANGER_SHARE) & (other < 1)
        self.in_danger_[class_label] = class_indices[in_danger]
        return [simplex for simplex in simplices if in_danger[list(simplex)].any()], None


class SimplicialADASYN(_BaseSimplicialSMOTE):
    """Simplicial ADASYN, which draws the minority simplices that are harder to learn more often.

    As in ADASYN, the difficulty of a minority sample is the share of its `n_neighbors` nearest neighbors among all
    samples that belong to other classes. The maximal simplices of the clique complex of the symmetric `n_neighbors`
    graph of the class, as in
    [`SimplicialSMOTE`][imblearn_extra.classification.tabular.smote.SimplicialSMOTE], are drawn with probability
    proportional to the mean difficulty of their vertices, which generalizes ADASYN's weighting of pairs to simplices.

    Args:
        sampling_strategy:
            The sampling strategy, with the meaning it has in imbalanced-learn.

        n_neighbors:
            If `int`, the number of nearest neighbors of each sample in the graph of its class and among all samples
            for its difficulty. If an object, a nearest neighbors estimator whose `n_neighbors` counts the sample
            itself.

        max_dim:
            The maximum dimension of a simplex, one less than its number of vertices.

        random_state:
            Control the randomization of the algorithm.

    Attributes:
        sampling_strategy_ (dict[int, int]):
            The number of samples to generate per class.

        nn_k_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator of the graph, last fitted on the last class oversampled.

        nn_ (sklearn.neighbors.NearestNeighbors):
            The nearest neighbors estimator of the difficulty, fitted on all samples.

        difficulty_ (dict[int, numpy.ndarray]):
            The difficulty of each sample per class oversampled, in the order of the samples of the class.

        simplices_ (dict[int, list[numpy.ndarray]]):
            The simplices drawn from per class oversampled, each as the indices of its vertices in the input.

        n_features_in_ (int):
            The number of features of the input.

    Examples:
        >>> from collections import Counter
        >>> from sklearn.datasets import make_classification
        >>> from imblearn_extra.classification.tabular.smote import SimplicialADASYN
        >>> X, y = make_classification(weights=[0.9, 0.1], flip_y=0.05, random_state=0)
        >>> X_res, y_res = SimplicialADASYN(random_state=0).fit_resample(X, y)
        >>> sorted(Counter(y_res.tolist()).items())
        [(0, 88), (1, 88)]
    """

    _parameter_constraints: ClassVar[dict[str, list[object]]] = {
        **_BaseSimplicialSMOTE._parameter_constraints,
        'n_neighbors': NEIGHBORS_CONSTRAINT,
    }

    def __init__(
        self: Self,
        sampling_strategy: dict[int, int] | str | float | Callable[..., dict[int, int]] = 'auto',
        n_neighbors: int | NearestNeighbors = 5,
        max_dim: int = 3,
        random_state: RandomStateLike = None,
    ) -> None:
        super().__init__(sampling_strategy=sampling_strategy)
        self.n_neighbors = n_neighbors
        self.max_dim = max_dim
        self.random_state = random_state

    def _graph_neighbors(self: Self) -> int | NearestNeighbors:
        """Return the nearest neighbors of the minority graph."""
        return self.n_neighbors

    def _reset(self: Self) -> None:
        """Reset the difficulties."""
        self.difficulty_: dict[object, FloatArray] = {}

    def _select_simplices(
        self: Self,
        X: FeatureArray,
        y: Array,
        class_label: object,
        class_indices: IntArray,
        simplices: list[tuple[int, ...]],
    ) -> tuple[list[tuple[int, ...]], FloatArray | None]:
        """Return every simplex, with probability proportional to the mean difficulty of its vertices."""
        self.nn_ = check_neighbors_object('n_neighbors', self.n_neighbors, additional_neighbor=1)
        difficulty = _neighbors_from_other_classes(self.nn_, X, y, class_indices, class_label)
        self.difficulty_[class_label] = difficulty
        if not difficulty.any():
            error_msg = 'No neighbor of the samples of the class belongs to another class, so no sample is difficult.'
            raise RuntimeError(error_msg)
        weights = np.array([difficulty[list(simplex)].mean() for simplex in simplices])
        return simplices, weights / weights.sum()
