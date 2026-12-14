"""Recover the parents of synthetic points as convex combinations of their nearest real points."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np
from scipy.optimize import nnls
from sklearn.neighbors import NearestNeighbors

from ...._types import FloatArray, IntArray

MIN_WEIGHT = 1e-3
SUM_PENALTY = 1e3


def convex_weights(target: FloatArray, vertices: FloatArray) -> FloatArray:
    """Return the non-negative weights, summing to one, whose combination of the vertices is closest to the target.

    A heavily weighted row of ones in the least-squares problem forces the weights to sum to one. Weights below
    `MIN_WEIGHT` are dropped and the rest renormalized.

    Args:
        target:
            The point, of shape `(n_features,)`.

        vertices:
            The candidate parents, of shape `(n_vertices, n_features)`.

    Returns:
        The weight of each vertex.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.text.embedding._parents import convex_weights
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        >>> convex_weights(np.array([0.3, 0.0, 0.0]), vertices).round(3).tolist()
        [0.7, 0.3, 0.0]
    """
    scale = SUM_PENALTY * max(1.0, float(np.abs(vertices).max(initial=0.0)))
    matrix = np.vstack([vertices.T, np.full(vertices.shape[0], scale)])
    weights, _ = nnls(matrix, np.append(target, scale))
    weights[weights < MIN_WEIGHT] = 0.0
    total = weights.sum()
    if total == 0:
        weights[np.argmin(np.linalg.norm(vertices - target, axis=1))] = 1.0
        return weights
    return weights / total


def recover_parents(
    points: FloatArray,
    candidates: FloatArray,
    n_parents: int | None = None,
) -> list[tuple[IntArray, FloatArray]]:
    """Return the parents of each point among the candidates, with their interpolation weights.

    The parents are the convex combination of the candidates that reproduces the point. When the candidates are fewer
    than their dimensions, as for a class of texts in the space of a language model, the combination is unique, so
    SMOTE's two parents are recovered exactly. Otherwise the least-squares solution is a sparse combination that
    reproduces the point, not necessarily the oversampler's parents.

    Args:
        points:
            The synthetic points.

        candidates:
            The real points the parents are drawn from.

        n_parents:
            The number of nearest candidates searched for the parents of each point. If `None`, every candidate, which
            finds parents far from the point too, such as the second parent of a SMOTE point near the first.

    Returns:
        For each point, the indices of its parents in `candidates` and their weights, which sum to one.

    Examples:
        >>> import numpy as np
        >>> from imblearn_extra.classification.text.embedding._parents import recover_parents
        >>> candidates = np.eye(4)
        >>> [(indices.tolist(), weights.round(2).tolist()) for indices, weights in
        ...  recover_parents(np.array([[0.25, 0.75, 0.0, 0.0]]), candidates, 3)]
        [([0, 1], [0.25, 0.75])]
    """
    n_neighbors = candidates.shape[0] if n_parents is None else min(n_parents, candidates.shape[0])
    _, neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(candidates).kneighbors(points)
    parents = []
    for point, indices in zip(points, neighbors, strict=True):
        weights = convex_weights(point, candidates[indices])
        kept = weights > 0
        order = np.argsort(indices[kept])
        parents.append((indices[kept][order], weights[kept][order]))
    return parents
