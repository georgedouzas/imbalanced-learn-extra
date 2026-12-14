"""Oversampling algorithms for tabular data.

Each algorithm family is a subpackage with its own surface:

- [`clover`][imblearn_extra.classification.tabular.clover]: clustering-based oversampling, with `ClusterOverSampler`,
`KMeansSMOTE`, `SOMO`, and `GeometricSOMO`.
- [`smote`][imblearn_extra.classification.tabular.smote]: variations of the SMOTE data generation mechanism, with
`GeometricSMOTE`, `SimplicialSMOTE`, `SimplicialBorderlineSMOTE`, and `SimplicialADASYN`.
- [`generative`][imblearn_extra.classification.tabular.generative]: oversampling with generative models of the classes,
with `GenerativeOverSampler`, `ConditionalGAN`, `ForestFlow`, and `AdversarialRandomForest`.
- [`curation`][imblearn_extra.classification.tabular.curation]: curation of the synthetic samples of any oversampler,
with `CuratedOverSampler`.
- [`llm`][imblearn_extra.classification.tabular.llm]: oversampling of mixed-type data with an LLM, with
`LLMTabularOverSampler`.
"""
