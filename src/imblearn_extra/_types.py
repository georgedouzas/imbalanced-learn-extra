"""Define the type aliases shared across the package.

Array-likes accepted before validation end in `Like`, validated arrays in `Array`, and arrays of a single dtype are
named after it.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Sequence
from typing import Any, Protocol, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
from scipy import sparse
from sklearn.base import BaseEstimator

FeatureLike: TypeAlias = npt.ArrayLike | sparse.spmatrix | sparse.sparray
TargetLike: TypeAlias = npt.ArrayLike
RandomStateLike: TypeAlias = np.random.RandomState | int | None
Array: TypeAlias = npt.NDArray[Any]
FeatureArray: TypeAlias = npt.NDArray[Any] | sparse.spmatrix | sparse.sparray
BoolArray: TypeAlias = npt.NDArray[np.bool_]
IntArray: TypeAlias = npt.NDArray[np.integer[Any]]
FloatArray: TypeAlias = npt.NDArray[np.floating[Any]]
ObjectArray: TypeAlias = npt.NDArray[np.object_]
ClusterClass: TypeAlias = tuple[int, int]
IntraDistribution: TypeAlias = dict[ClusterClass, float]
InterDistribution: TypeAlias = dict[tuple[ClusterClass, ClusterClass], float]
Density: TypeAlias = dict[ClusterClass, float]
SamplingStrategy: TypeAlias = dict[int, int] | str | float | Callable[..., dict[int, int]]
EstimatorT = TypeVar('EstimatorT', bound=BaseEstimator)

LLM: TypeAlias = Callable[[str, int], list[str]]
Embedder: TypeAlias = Callable[[Sequence[str]], npt.ArrayLike]
Relevance: TypeAlias = Callable[[FloatArray], npt.ArrayLike]


class Generator(Protocol):
    """A generative model with `fit` and `sample`, which take a class too when the model is conditional."""

    fit: Callable[..., Any]
    sample: Callable[..., Any]


class PromptOptimizer(Protocol):
    """A prompt optimizer, whose `step(prompt, feedback)` returns a new prompt."""

    step: Callable[..., str]


class Decoder(Protocol):
    """A decoder of synthetic embeddings, whose `decode(parents, weights)` returns a text."""

    decode: Callable[..., str]
