"""Define the type aliases shared across the package."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from typing import Any, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
from scipy import sparse
from sklearn.base import BaseEstimator

InputData = npt.ArrayLike | sparse.spmatrix | sparse.sparray
Targets = npt.ArrayLike
FeatureArray: TypeAlias = npt.NDArray[Any] | sparse.spmatrix | sparse.sparray
TargetArray = npt.NDArray[Any]
Labels = npt.NDArray[np.integer[Any]]
Neighbors = npt.NDArray[np.integer[Any]]
MultiLabel = tuple[int, int]
IntraDistribution = dict[MultiLabel, float]
InterDistribution = dict[tuple[MultiLabel, MultiLabel], float]
Density = dict[MultiLabel, float]
EstimatorT = TypeVar('EstimatorT', bound=BaseEstimator)
LLM = Callable[[str, int], list[str]]
