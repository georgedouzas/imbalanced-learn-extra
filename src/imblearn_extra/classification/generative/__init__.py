"""Oversampling that generates candidates, checks them, and asks for more until each class is full.

Each family is a subpackage with its own surface:

- [`models`][imblearn_extra.classification.generative.models]: oversampling with generative models of the classes, with
`GenerativeOverSampler`, `ConditionalGAN`, `ForestFlow`, and `AdversarialRandomForest`.
- [`curation`][imblearn_extra.classification.generative.curation]: curation of the synthetic samples of any oversampler,
with `CuratedOverSampler`.
- [`llm`][imblearn_extra.classification.generative.llm]: oversampling of mixed-type data with an LLM, with
`LLMTabularOverSampler`, and the calls and prompt optimization that every LLM method uses.
- [`text`][imblearn_extra.classification.generative.text]: oversampling of texts and of their embeddings, with
`TextOverSampler` and `EmbeddingOverSampler`, their generators, and their filters.
"""
