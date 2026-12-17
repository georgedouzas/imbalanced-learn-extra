"""Curation of the synthetic samples of any oversampler.

[Curated LLM]: <https://proceedings.mlr.press/v235/seedat24a.html>

- [`CuratedOverSampler`][imblearn_extra.classification.generative.curation.CuratedOverSampler]: wraps an oversampler and
keeps only the synthetic samples that an estimator fitted on the real data assigns to their class confidently and
with low aleatoric uncertainty across checkpoints of its training, as in [Curated LLM].
"""

from __future__ import annotations

from ._sampler import CuratedOverSampler

__all__: list[str] = ['CuratedOverSampler']
