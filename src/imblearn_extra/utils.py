"""Share small helpers across the package, including the call to a caller-supplied LLM within a budget."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import inspect
from string import Formatter

import numpy as np
from joblib import Memory
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import _safe_indexing

from ._types import LLM, Array, EstimatorT, FeatureArray, FloatArray, IntArray
from .errors import CallBudgetExhaustedError, InvalidOutputError

DANGER_SHARE = 0.5


def _call(llm: LLM, prompt: str, n_samples: int, request: int) -> list[str]:
    """Call the LLM and check its responses. The request number is part of the cache key only."""
    return check_strings(llm, llm(prompt, n_samples))


def check_strings(producer: object, values: object) -> list[str]:
    """Return the values a caller-supplied object produced, or raise when they are not a list of strings.

    Args:
        producer:
            The object that produced the values, named in the error.

        values:
            The values to check.

    Returns:
        The values.

    Raises:
        InvalidOutputError: If the values are not a list of strings.

    Examples:
        >>> from imblearn_extra.utils import check_strings
        >>> check_strings('llm', ['good movie', 'bad film'])
        ['good movie', 'bad film']
    """
    if isinstance(values, list) and all(isinstance(value, str) for value in values):
        return values
    error_msg = f'{producer!r} must return a list of strings. Got an object of type {type(values).__name__} instead.'
    raise InvalidOutputError(error_msg)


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

    Examples:
        >>> import numpy as np
        >>> from sklearn.neighbors import NearestNeighbors
        >>> from imblearn_extra.utils import share_of_other_classes
        >>> X = np.array([[0.0], [1.0], [2.0], [10.0]])
        >>> y = np.array([0, 0, 1, 1])
        >>> share_of_other_classes(NearestNeighbors(n_neighbors=3), X, y, np.array([0, 2])).tolist()
        [0.5, 1.0]
    """
    neighbors = nn.fit(X).kneighbors(_safe_indexing(X, indices), return_distance=False)[:, 1:]
    return (y[neighbors] != y[indices][:, None]).mean(axis=1)


def template_fields(template: str) -> list[str]:
    """Return the named fields of a prompt template, in order of first appearance.

    Args:
        template:
            The prompt template.

    Returns:
        The names of its fields, or an empty list when the template does not parse.

    Examples:
        >>> from imblearn_extra.utils import template_fields
        >>> template_fields('Write {n_samples} texts of {label}, like {examples} and {label}.')
        ['n_samples', 'label', 'examples']
    """
    try:
        fields = [field for _, field, _, _ in Formatter().parse(template) if field]
    except ValueError:
        return []
    return list(dict.fromkeys(fields))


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


def ask_llm(
    llm: LLM,
    prompt: str,
    n_samples: int,
    request: int,
    memory: Memory,
    n_calls: int,
    max_calls: int | None,
) -> tuple[list[str], int]:
    """Return the responses to a prompt, from the cache when it holds them, and the number of LLM calls so far.

    The cache key is the prompt, the number of samples, and the request number, so a run that makes the same requests
    in the same order reads back the same responses without calling the LLM. A cached response costs no call.

    Args:
        llm:
            A callable taking a prompt and a number of samples and returning a list of strings.

        prompt:
            The prompt.

        n_samples:
            The number of samples asked for.

        request:
            The number of the request within the run.

        memory:
            The joblib memory that caches the responses.

        n_calls:
            The number of LLM calls made so far.

        max_calls:
            The largest number of LLM calls. If `None`, there is no limit.

    Returns:
        The responses and the number of LLM calls made so far, including this one.

    Raises:
        CallBudgetExhaustedError: If the response is not cached and the budget is spent.

    Examples:
        >>> from joblib import Memory
        >>> from imblearn_extra.utils import ask_llm
        >>> def llm(prompt, n_samples):
        ...     return ['a dull plot', 'a weak cast'][:n_samples]
        >>> ask_llm(llm, 'Write two reviews of a bad movie.', 2, 0, Memory(location=None, verbose=0), 0, None)
        (['a dull plot', 'a weak cast'], 1)
    """
    call = memory.cache(_call, ignore=['llm'])
    if call.check_call_in_cache(llm, prompt, n_samples, request):
        return call(llm, prompt, n_samples, request), n_calls
    if max_calls is not None and n_calls >= max_calls:
        error_msg = f'The budget of {max_calls} LLM calls is spent. Increase `max_calls` to generate more.'
        raise CallBudgetExhaustedError(error_msg)
    return call(llm, prompt, n_samples, request), n_calls + 1
