"""Oversampling algorithms for text data.

Each algorithm family is a subpackage with its own surface:

- [`generation`][imblearn_extra.classification.text.generation]: `TextOverSampler`, which appends new texts written by a
pluggable generator and kept by filters, with `PromptGenerator` and the filters `FidelityFilter`, `NoveltyFilter`, and
`SupportFilter`.
"""
