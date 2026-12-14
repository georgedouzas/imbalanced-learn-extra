"""Variations of the SMOTE data generation mechanism.

[G-SMOTE oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0020025519305353>
[Simplicial SMOTE]: <https://arxiv.org/abs/2503.03418>

- [`GeometricSMOTE`][imblearn_extra.classification.tabular.smote.GeometricSMOTE]: [G-SMOTE oversampling algorithm], a
geometrically enhanced drop-in replacement for SMOTE that generates samples in a region around each minority sample.
- [`make_geometric_sample`][imblearn_extra.classification.tabular.smote.make_geometric_sample]: generates one sample in
the geometric region of a center.
- [`SimplicialSMOTE`][imblearn_extra.classification.tabular.smote.SimplicialSMOTE]: [Simplicial SMOTE], which generates
samples inside the simplices of the symmetric k-nearest-neighbor graph of the minority class, not only on its edges.
- [`SimplicialBorderlineSMOTE`][imblearn_extra.classification.tabular.smote.SimplicialBorderlineSMOTE]: the borderline
variant, which draws only the simplices that touch a minority sample in danger.
- [`SimplicialADASYN`][imblearn_extra.classification.tabular.smote.SimplicialADASYN]: the density-weighted variant,
which draws the simplices of difficult minority samples more often.
"""

from __future__ import annotations

from ._geometric_smote import SELECTION_STRATEGIES, GeometricSMOTE, make_geometric_sample
from ._simplicial_smote import SimplicialADASYN, SimplicialBorderlineSMOTE, SimplicialSMOTE

__all__: list[str] = [
    'SELECTION_STRATEGIES',
    'GeometricSMOTE',
    'SimplicialADASYN',
    'SimplicialBorderlineSMOTE',
    'SimplicialSMOTE',
    'make_geometric_sample',
]
