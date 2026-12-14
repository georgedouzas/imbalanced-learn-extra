"""Text oversampling in the embedding space of a frozen encoder.

[Choudhary et al.]: <https://arxiv.org/abs/2501.06434>

- [`EmbeddingOverSampler`][imblearn_extra.classification.text.embedding.EmbeddingOverSampler]: embeds texts and
resamples the embeddings with any numeric oversampler, returning embeddings, as in [Choudhary et al.].
- [`InterpolationGenerator`][imblearn_extra.classification.text.embedding.InterpolationGenerator]: experimental. A
conditional generator for `TextOverSampler` that oversamples the embeddings of the real texts and decodes each
synthetic point to text, keeping the decodings that embed close to their point.
- [`InterpolationPromptDecoder`][imblearn_extra.classification.text.embedding.InterpolationPromptDecoder]: decodes a
synthetic point by asking a caller-supplied LLM to blend the texts of its parents in the proportions of their weights.
"""

from ._decoder import InterpolationPromptDecoder
from ._generator import InterpolationGenerator
from ._sampler import EmbeddingOverSampler

__all__: list[str] = ['EmbeddingOverSampler', 'InterpolationGenerator', 'InterpolationPromptDecoder']
