"""Oversampling of mixed-type tabular data with an LLM, and the LLM code that every LLM method uses.

[EPIC]: <https://proceedings.neurips.cc/paper_files/paper/2024/hash/37f2f382b1e1f1e887d610e7ea047086-Abstract.html>

- [`LLMTabularOverSampler`][imblearn_extra.classification.generative.llm.LLMTabularOverSampler]: prompts a
caller-supplied LLM with sets of class-balanced rows written as CSV, with categorical values mapped to unique tokens,
and keeps the generated rows that pass a schema validation, as in [EPIC].
- [`ask_llm`][imblearn_extra.classification.generative.llm.ask_llm]: returns the responses to a prompt from the cache
or from the LLM, within a budget of calls.
- [`check_strings`][imblearn_extra.classification.generative.llm.check_strings]: checks that a caller-supplied object
returned a list of strings.
- [`check_template`][imblearn_extra.classification.generative.llm.check_template]: checks that a prompt template has
exactly the given fields.
- [`template_fields`][imblearn_extra.classification.generative.llm.template_fields]: returns the named fields of a
prompt template.
- [`TextualGradientOptimizer`][imblearn_extra.classification.generative.llm.TextualGradientOptimizer]: rewrites a
prompt from a critique of the feedback of a round, written by a caller-supplied LLM.
- [`PromptOptimizationMixin`][imblearn_extra.classification.generative.llm.PromptOptimizationMixin]: keeps the best
prompt of an LLM generator of a class and steps its prompt optimizer from it.
"""

from ._base import LLMMixin, PromptOptimizationMixin, ask_llm, check_strings, check_template, template_fields
from ._optimizer import TextualGradientOptimizer
from ._sampler import LLMTabularOverSampler

__all__: list[str] = [
    'LLMMixin',
    'LLMTabularOverSampler',
    'PromptOptimizationMixin',
    'TextualGradientOptimizer',
    'ask_llm',
    'check_strings',
    'check_template',
    'template_fields',
]
