"""Oversampling algorithms for classification.

Each method is a subpackage with its own surface:

- [`smote`][imblearn_extra.classification.smote]: variations of the SMOTE data generation mechanism, with
`GeometricSMOTE`, `SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN`.
- [`clover`][imblearn_extra.classification.clover]: clustering-based oversampling, with `ClusterOverSampler`,
`KMeansSMOTE`, `SOMO`, and `GeometricSOMO`.
- [`generative`][imblearn_extra.classification.generative]: the methods that generate candidates, check them, and ask
for more until each class is full, with the families `models`, `curation`, `llm`, and `text`.
"""
