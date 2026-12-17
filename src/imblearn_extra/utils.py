"""Share small helpers across the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import _safe_indexing

from ._types import Array, EstimatorT, FeatureArray, FloatArray, IntArray

DANGER_SHARE = 0.5
SEED_BOUND = np.iinfo(np.int32).max


def is_conditional(generator: object) -> bool:
    """Return whether a generator samples a given class, by a `y` argument of its `sample` method.

    Args:
        generator:
            An object with a `sample` method.

    Returns:
        Whether `sample` takes `y`.

    Examples:
        >>> from imblearn_extra.utils import is_conditional
        >>> class Conditional:
        ...     def sample(self, n_samples, y):
        ...         return []
        >>> is_conditional(Conditional())
        True
    """
    return 'y' in inspect.signature(generator.sample).parameters  # type: ignore[attr-defined]


def seed_unseeded(estimator: EstimatorT, random_state: np.random.RandomState) -> EstimatorT:
    """Draw a seed for the estimator from the random state when its own `random_state` is `None`.

    Args:
        estimator:
            The estimator to seed in place.

        random_state:
            The random number generator of the owning estimator.

    Returns:
        The estimator.

    Examples:
        >>> import numpy as np
        >>> from imblearn.over_sampling import SMOTE
        >>> from imblearn_extra.utils import seed_unseeded
        >>> seed_unseeded(SMOTE(random_state=3), np.random.RandomState(0)).random_state
        3
    """
    if estimator.get_params(deep=False).get('random_state', 0) is None:
        estimator.set_params(random_state=random_state.randint(SEED_BOUND))
    return estimator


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
        The share of the neighbors of each selected sample whose class differs differs from the class of the sample.

    Examples:
        >>> import numpy as np
        >>> from sklearn.neighbors import NearestNeighbors
        >>> from imblearn_extra.utils import share_of_other_classes
        >>> X, y = np.array([[0.0], [1.0], [1.5], [9.0]]), np.array([0, 0, 1, 1])
        >>> share_of_other_classes(NearestNeighbors(n_neighbors=3), X, y, np.array([0, 2])).tolist()
        [0.5, 1.0]
    """
    neighbors = nn.fit(X).kneighbors(_safe_indexing(X, indices), return_distance=False)[:, 1:]
    return (y[neighbors] != y[indices][:, None]).mean(axis=1)


def stack_samples(X: FeatureArray, blocks: list[FeatureArray]) -> FeatureArray:
    """Stack blocks of samples below the data, keeping the sparse type and format of the data.

    Args:
        X:
            The data.

        blocks:
            The blocks of samples to append.

    Returns:
        The stacked samples, of the type of the data.

    Examples:
        >>> import numpy as np
        >>> from scipy import sparse
        >>> from imblearn_extra.utils import stack_samples
        >>> stack_samples(sparse.csr_matrix([[1, 0]]), [np.array([[0, 2]])]).toarray().tolist()
        [[1, 0], [0, 2]]
    """
    if isinstance(X, np.ndarray):
        return np.vstack([X, *blocks])
    return type(X)(sparse.vstack([X, *(sparse.csr_array(block) for block in blocks)], format=X.format))


def to_dense(X: FeatureArray) -> Array:
    """Return the data as a dense array.

    Args:
        X:
            The dense or sparse data.

    Returns:
        The dense array, the data itself when it is dense.

    Examples:
        >>> from scipy import sparse
        >>> from imblearn_extra.utils import to_dense
        >>> to_dense(sparse.csr_matrix([[1, 0]])).tolist()
        [[1, 0]]
    """
    return X if isinstance(X, np.ndarray) else X.toarray()
