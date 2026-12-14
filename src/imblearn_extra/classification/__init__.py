"""Oversampling algorithms for classification.

Each data type is a subpackage with its own algorithm families:

- [`tabular`][imblearn_extra.classification.tabular]: oversampling of feature matrices, with the families `clover`,
`smote`, `generative`, `curation`, and `llm`.
- [`text`][imblearn_extra.classification.text]: oversampling of texts, with the families `generation` and `embedding`.

The prompt optimizer of the LLM samplers of every data type:

- [`TextualGradientOptimizer`][imblearn_extra.classification.TextualGradientOptimizer]: rewrites a prompt from a
critique of the feedback of a round, written by a caller-supplied LLM.
"""

from ._prompt_optimization import TextualGradientOptimizer

__all__: list[str] = ['TextualGradientOptimizer']
