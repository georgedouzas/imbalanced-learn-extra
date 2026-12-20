"""Define the type aliases, type variables, and protocols shared across the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, Self

import numpy as np
import numpy.typing as npt
from scipy import sparse

type FeatureLike = npt.ArrayLike | sparse.spmatrix | sparse.sparray
type TargetLike = npt.ArrayLike
type RandomStateLike = np.random.RandomState | int | None
type Array = npt.NDArray[Any]
type FeatureArray = npt.NDArray[Any] | sparse.spmatrix | sparse.sparray
type BoolArray = npt.NDArray[np.bool_]
type IntArray = npt.NDArray[np.integer[Any]]
type FloatArray = npt.NDArray[np.floating[Any]]
type ObjectArray = npt.NDArray[np.object_]
type ClusterClassTuple = tuple[int, int]
type IntraDistributionDict = dict[ClusterClassTuple, float]
type InterDistributionDict = dict[tuple[ClusterClassTuple, ClusterClassTuple], float]
type DensityDict = dict[ClusterClassTuple, float]
type SamplingStrategyLike = dict[int, int] | str | float | Callable[..., dict[int, int]]
type LLMCallable = Callable[[str, int], list[str]]
type EmbedderCallable = Callable[[Sequence[str]], npt.ArrayLike]
type RelevanceCallable = Callable[[FloatArray], npt.ArrayLike]


class GenerativeModelProtocol(Protocol):
    """A generative model, whose `sample` also takes the class when the model is conditional."""

    # `sample(n_samples)` or `sample(n_samples, y)`, so its signature is left open.
    sample: Callable[..., Any]

    def fit(self, X: Any, y: Any = ..., /) -> Self:  # noqa: ANN401  # the data of any generative model
        """Fit the model on the samples, and on their classes when it is conditional."""


class PromptOptimizerProtocol(Protocol):
    """A prompt optimizer, whose `step` rewrites a prompt from the feedback of a round."""

    def step(self, prompt: str, feedback: Mapping[str, Any], /) -> str:
        """Return the rewritten prompt."""


class DecoderProtocol(Protocol):
    """A decoder of synthetic embeddings, whose `decode` writes a text from the texts of its parents."""

    def decode(self, parents: Sequence[str], weights: Sequence[float], /) -> str:
        """Return the decoded text."""
