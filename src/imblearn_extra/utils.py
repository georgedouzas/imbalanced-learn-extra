"""Share small helpers across the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect

import numpy as np

from ._types import EstimatorT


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
        estimator.set_params(random_state=random_state.randint(np.iinfo(np.int32).max))
    return estimator
