"""Variations of the SMOTE data generation mechanism.

[G-SMOTE oversampling algorithm]: <https://www.sciencedirect.com/science/article/abs/pii/S0020025519305353>

- [`GeometricSMOTE`][imblearn_extra.classification.tabular.smote.GeometricSMOTE]: [G-SMOTE oversampling algorithm], a
geometrically enhanced drop-in replacement for SMOTE that generates samples in a region around each minority sample.
- [`make_geometric_sample`][imblearn_extra.classification.tabular.smote.make_geometric_sample]: generates one sample in
the geometric region of a center.
"""

from __future__ import annotations

from ._geometric_smote import SELECTION_STRATEGIES, GeometricSMOTE, make_geometric_sample

__all__: list[str] = ['SELECTION_STRATEGIES', 'GeometricSMOTE', 'make_geometric_sample']
