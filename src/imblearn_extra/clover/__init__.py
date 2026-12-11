"""A general interface for clustering based over-sampling algorithms.

[SOMO oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0957417417302324>
[KMeans-SMOTE oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0020025518304997>
[G-SOMO oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S095741742100662X>

The module provides the implementation of an interface for clustering-based over-sampling. It
has two submodules:

- [`distribution`][imblearn_extra.clover.distribution]: Provides the classes to distrubute the generated samples into
clusters.

    - [`DensityDistributor`][imblearn_extra.clover.distribution.DensityDistributor]: Density based distributor.

- [`over_sampling`][imblearn_extra.clover.over_sampling]: Provides the clustering-based oversampling algorithms.

    - [`ClusterOverSampler`][imblearn_extra.clover.over_sampling.ClusterOverSampler]: Combinations of oversampler and
    clusterer.
    - [`KMeansSMOTE`][imblearn_extra.clover.over_sampling.KMeansSMOTE]: [KMeans-SMOTE oversampling algorithm]
    oversampling algorithm.
    - [`SOMO`][imblearn_extra.clover.over_sampling.SOMO]: [SOMO oversampling algorithm].
    - [`GeometricSOMO`][imblearn_extra.clover.over_sampling.GeometricSOMO]: [G-SOMO oversampling algorithm].
"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy import sparse

__all__: list[str] = []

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
