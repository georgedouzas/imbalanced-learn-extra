"""Oversampling with generative models of the classes.

[conditional GAN]: <https://doi.org/10.1016/j.eswa.2017.09.030>
[ForestFlow]: <https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html>
[adversarial random forests]: <https://proceedings.mlr.press/v206/watson23a.html>
[overlap class]: <https://arxiv.org/abs/2412.15657>

- [`GenerativeOverSampler`][imblearn_extra.classification.tabular.generative.GenerativeOverSampler]: draws the
synthetic samples of each class from a generative model, optionally with the [overlap class] and a memorization check.
- [`ConditionalGAN`][imblearn_extra.classification.tabular.generative.ConditionalGAN]: the [conditional GAN] of Douzas
and Bacao, a generator of samples of a given class.
- [`ForestFlow`][imblearn_extra.classification.tabular.generative.ForestFlow]: [ForestFlow], a flow from noise to the
data learned by tree ensembles.
- [`AdversarialRandomForest`][imblearn_extra.classification.tabular.generative.AdversarialRandomForest]: [adversarial
random forests], a generator from the leaves of a forest trained against its own samples.
"""

from __future__ import annotations

from ._generators import AdversarialRandomForest, ConditionalGAN, ForestFlow
from ._sampler import GenerativeOverSampler

__all__: list[str] = ['AdversarialRandomForest', 'ConditionalGAN', 'ForestFlow', 'GenerativeOverSampler']
