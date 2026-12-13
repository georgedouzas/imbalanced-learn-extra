"""Oversampling inside the simplices of the clique complex of the minority neighborhood graph.

[Simplicial SMOTE]: <https://arxiv.org/abs/2503.03418>

- [`SimplicialSMOTE`][imblearn_extra.classification.tabular.simplicial.SimplicialSMOTE]: [Simplicial SMOTE], which
generates samples inside the simplices of the symmetric k-nearest-neighbor graph of the minority class, not only on its
edges.
- [`SimplicialBorderlineSMOTE`][imblearn_extra.classification.tabular.simplicial.SimplicialBorderlineSMOTE]: the
borderline variant, which draws only the simplices that touch a minority sample in danger.
- [`SimplicialADASYN`][imblearn_extra.classification.tabular.simplicial.SimplicialADASYN]: the density-weighted
variant, which draws the simplices of difficult minority samples more often.
"""

from __future__ import annotations

from ._simplicial_smote import SimplicialADASYN, SimplicialBorderlineSMOTE, SimplicialSMOTE

__all__: list[str] = ['SimplicialADASYN', 'SimplicialBorderlineSMOTE', 'SimplicialSMOTE']
