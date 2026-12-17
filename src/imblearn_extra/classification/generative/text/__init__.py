"""Oversampling of texts and of their embeddings.

[Choudhary et al.]: <https://arxiv.org/abs/2501.06434>

- [`TextOverSampler`][imblearn_extra.classification.generative.text.TextOverSampler]: asks a generator for new texts of
each class and keeps those that pass every filter.
- [`PromptGenerator`][imblearn_extra.classification.generative.text.PromptGenerator]: writes texts by prompting a
caller-supplied LLM with real examples of the class.
- [`FidelityFilter`][imblearn_extra.classification.generative.text.FidelityFilter]: rejects texts a proxy classifier
assigns to another class.
- [`NoveltyFilter`][imblearn_extra.classification.generative.text.NoveltyFilter]: the default filter, rejects near
duplicates of real or accepted texts.
- [`SupportFilter`][imblearn_extra.classification.generative.text.SupportFilter]: rejects texts outside the spread of
their class.
- [`BaseFilter`][imblearn_extra.classification.generative.text.BaseFilter]: base class for custom filters.
- [`EmbeddingOverSampler`][imblearn_extra.classification.generative.text.EmbeddingOverSampler]: embeds texts and
resamples the embeddings with any numeric oversampler, returning embeddings, as in [Choudhary et al.].
- [`InterpolationGenerator`][imblearn_extra.classification.generative.text.InterpolationGenerator]: experimental. A
conditional generator for `TextOverSampler` that oversamples the embeddings of the real texts and decodes each
synthetic point to text, keeping the decodings that embed close to their point.
- [`InterpolationPromptDecoder`][imblearn_extra.classification.generative.text.InterpolationPromptDecoder]: decodes a
synthetic point by asking a caller-supplied LLM to blend the texts of its parents in the proportions of their weights.
"""

from ._base import BaseFilter
from ._embedding import EmbeddingOverSampler
from ._filters import FidelityFilter, NoveltyFilter, SupportFilter
from ._interpolation import InterpolationGenerator, InterpolationPromptDecoder
from ._prompt import DEFAULT_TEMPLATE, PromptGenerator
from ._sampler import TextOverSampler

__all__: list[str] = [
    'DEFAULT_TEMPLATE',
    'BaseFilter',
    'EmbeddingOverSampler',
    'FidelityFilter',
    'InterpolationGenerator',
    'InterpolationPromptDecoder',
    'NoveltyFilter',
    'PromptGenerator',
    'SupportFilter',
    'TextOverSampler',
]
