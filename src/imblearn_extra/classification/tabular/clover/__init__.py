"""Clustering-based oversampling.

[SOMO oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0957417417302324> [KMeans-SMOTE
oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0020025518304997> [G-SOMO oversampling
algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S095741742100662X>

A clustering-based oversampler clusters the input space, distributes the samples to generate across the clusters, and
runs an oversampler inside each cluster.

- [`ClusterOverSampler`][imblearn_extra.classification.tabular.clover.ClusterOverSampler]: combines any oversampler,
clusterer, and distributor.
- [`KMeansSMOTE`][imblearn_extra.classification.tabular.clover.KMeansSMOTE]: [KMeans-SMOTE oversampling algorithm].
- [`SOMO`][imblearn_extra.classification.tabular.clover.SOMO]: [SOMO oversampling algorithm].
- [`GeometricSOMO`][imblearn_extra.classification.tabular.clover.GeometricSOMO]: [G-SOMO oversampling algorithm].
- [`SOM`][imblearn_extra.classification.tabular.clover.SOM]: Self-Organizing Map clusterer.
- [`DensityDistributor`][imblearn_extra.classification.tabular.clover.DensityDistributor]: density-based distributor.
- [`BaseDistributor`][imblearn_extra.classification.tabular.clover.BaseDistributor]: base class for custom distributors.
"""

from ._cluster import (
    ClusterOverSampler,
    clone_modify,
    extract_inter_data,
    extract_intra_data,
    generate_in_cluster,
    modify_nn,
)
from ._density import DensityDistributor
from ._distribution import BaseDistributor
from ._gsomo import GeometricSOMO
from ._kmeans_smote import KMeansSMOTE
from ._som import SOM, generate_labels_mapping
from ._somo import SOMO

__all__: list[str] = [
    'SOM',
    'SOMO',
    'BaseDistributor',
    'ClusterOverSampler',
    'DensityDistributor',
    'GeometricSOMO',
    'KMeansSMOTE',
    'clone_modify',
    'extract_inter_data',
    'extract_intra_data',
    'generate_in_cluster',
    'generate_labels_mapping',
    'modify_nn',
]
