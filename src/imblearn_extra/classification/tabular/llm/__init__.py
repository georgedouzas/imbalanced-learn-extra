"""Oversampling of mixed-type tabular data with an LLM.

[EPIC]: <https://proceedings.neurips.cc/paper_files/paper/2024/hash/37f2f382b1e1f1e887d610e7ea047086-Abstract.html>

- [`LLMTabularOverSampler`][imblearn_extra.classification.tabular.llm.LLMTabularOverSampler]: prompts a
caller-supplied LLM with sets of class-balanced rows written as CSV, with categorical values mapped to unique tokens,
and keeps the generated rows that pass a schema validation, as in [EPIC].
"""

from __future__ import annotations

from ._sampler import LLMTabularOverSampler

__all__: list[str] = ['LLMTabularOverSampler']
