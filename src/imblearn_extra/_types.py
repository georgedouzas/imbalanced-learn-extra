"""Define the type aliases, type variables, and protocols shared across the package.

Array-likes accepted before validation end in `Like`, validated arrays in `Array`, and arrays of a single dtype are
named after it. A type variable ends in `T`. A protocol is named after the object it describes, and declares the
methods that the package calls on an object a user passes.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, Self, TypeAlias, TypeVar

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


class GenerativeModel(Protocol):
    """A generative model, whose `sample` also takes the class when the model is conditional."""

    # `sample(n_samples)` or `sample(n_samples, y)`, so its signature is left open.
    sample: Callable[..., Any]

    def fit(self, X: Any, y: Any = ..., /) -> Self:  # noqa: ANN401  # the data of any generative model
        """Fit the model on the samples, and on their classes when it is conditional."""


class PromptOptimizer(Protocol):
    """A prompt optimizer, whose `step` rewrites a prompt from the feedback of a round."""

    def step(self, prompt: str, feedback: Mapping[str, Any], /) -> str:
        """Return the rewritten prompt."""


class Decoder(Protocol):
    """A decoder of synthetic embeddings, whose `decode` writes a text from the texts of its parents."""

    def decode(self, parents: Sequence[str], weights: Sequence[float], /) -> str:
        """Return the decoded text."""
