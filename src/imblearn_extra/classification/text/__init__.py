"""Oversampling algorithms for text data.

Each algorithm family is a subpackage with its own surface:

- [`generation`][imblearn_extra.classification.text.generation]: `TextOverSampler`, which appends new texts written by a
pluggable generator and kept by filters, with `PromptGenerator` and the filters `FidelityFilter`, `NoveltyFilter`, and
`SupportFilter`.
- [`embedding`][imblearn_extra.classification.text.embedding]: oversampling in the embedding space of a frozen encoder,
with `EmbeddingOverSampler`, and the experimental `InterpolationGenerator` and `InterpolationPromptDecoder`, which
decode synthetic embeddings to text for `TextOverSampler`.
- [`llm`][imblearn_extra.classification.text.llm]: the calls to a caller-supplied LLM and the optimization of its
prompts, with `TextualGradientOptimizer`, used by the LLM methods of every data type.
"""
