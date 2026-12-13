"""Oversampling algorithms for tabular data.

Each algorithm family is a subpackage with its own surface:

- [`clover`][imblearn_extra.classification.tabular.clover]: clustering-based oversampling, with `ClusterOverSampler`,
`KMeansSMOTE`, `SOMO`, and `GeometricSOMO`.
- [`smote`][imblearn_extra.classification.tabular.smote]: variations of the SMOTE data generation mechanism, with
`GeometricSMOTE`.
- [`simplicial`][imblearn_extra.classification.tabular.simplicial]: oversampling inside the simplices of the minority
neighborhood complex, with `SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN`.
"""
