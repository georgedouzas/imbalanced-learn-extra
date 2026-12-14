"""Measure how many nearest neighbors of a sample belong to another class."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from sklearn.neighbors import NearestNeighbors
from sklearn.utils import _safe_indexing

from ..._types import Array, FeatureArray, FloatArray, IntArray

DANGER_SHARE = 0.5


def share_of_other_classes(nn: NearestNeighbors, X: FeatureArray, y: Array, indices: IntArray) -> FloatArray:
    """Return the share of the nearest neighbors of each selected sample that belong to another class.

    The neighbors are searched among all samples, and the sample itself is not counted as its own neighbor. A sample
    is in danger, as in Borderline-SMOTE, when the share is at least `DANGER_SHARE` and below one.

    Args:
        nn:
            The nearest neighbors estimator, whose `n_neighbors` counts the sample itself.

        X:
            The input data.

        y:
            The class labels.

        indices:
            The indices of the samples whose neighbors are checked.

    Returns:
        The share of the neighbors of each selected sample whose class differs from the class of the sample.

    """
    neighbors = nn.fit(X).kneighbors(_safe_indexing(X, indices), return_distance=False)[:, 1:]
    return (y[neighbors] != y[indices][:, None]).mean(axis=1)
