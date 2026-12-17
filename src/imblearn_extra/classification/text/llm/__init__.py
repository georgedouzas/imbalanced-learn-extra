"""Calls to a caller-supplied LLM and the optimization of its prompts, used by every LLM method.

- [`ask_llm`][imblearn_extra.classification.text.llm.ask_llm]: returns the responses to a prompt from the cache or
from the LLM, within a budget of calls.
- [`check_strings`][imblearn_extra.classification.text.llm.check_strings]: checks that a caller-supplied object
returned a list of strings.
- [`check_template`][imblearn_extra.classification.text.llm.check_template]: checks that a prompt template has exactly
the given fields.
- [`template_fields`][imblearn_extra.classification.text.llm.template_fields]: returns the named fields of a prompt
template.
- [`TextualGradientOptimizer`][imblearn_extra.classification.text.llm.TextualGradientOptimizer]: rewrites a prompt from
a critique of the feedback of a round, written by a caller-supplied LLM.
- [`PromptOptimizationMixin`][imblearn_extra.classification.text.llm.PromptOptimizationMixin]: keeps the best prompt of
an LLM generator of a class and steps its prompt optimizer from it.
"""

from ._base import LLMMixin, PromptOptimizationMixin, ask_llm, check_strings, check_template, template_fields
from ._optimizer import TextualGradientOptimizer

__all__: list[str] = [
    'LLMMixin',
    'PromptOptimizationMixin',
    'TextualGradientOptimizer',
    'ask_llm',
    'check_strings',
    'check_template',
    'template_fields',
]
