"""Text oversampling with a pluggable generator and shared filters.

[`TextOverSampler`][imblearn_extra.classification.text.generation.TextOverSampler] asks a generator for new texts of
each class and keeps those that pass every filter.

- [`PromptGenerator`][imblearn_extra.classification.text.generation.PromptGenerator]: writes texts by prompting a
caller-supplied LLM with real examples of the class.
- [`FidelityFilter`][imblearn_extra.classification.text.generation.FidelityFilter]: rejects texts a proxy classifier
assigns to another class.
- [`NoveltyFilter`][imblearn_extra.classification.text.generation.NoveltyFilter]: the default filter, rejects near
duplicates of real or accepted texts.
- [`SupportFilter`][imblearn_extra.classification.text.generation.SupportFilter]: rejects texts outside the spread of
their class.
- [`BaseFilter`][imblearn_extra.classification.text.generation.BaseFilter]: base class for custom filters.
"""

from ._base import BaseFilter
from ._filters import FidelityFilter, NoveltyFilter, SupportFilter
from ._prompt import DEFAULT_TEMPLATE, PromptGenerator
from ._sampler import TextOverSampler

__all__: list[str] = [
    'DEFAULT_TEMPLATE',
    'BaseFilter',
    'FidelityFilter',
    'NoveltyFilter',
    'PromptGenerator',
    'SupportFilter',
    'TextOverSampler',
]
