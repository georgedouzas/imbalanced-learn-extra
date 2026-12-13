"""Oversampling algorithms for regression.

[`RegressionOverSampler`][imblearn_extra.regression.RegressionOverSampler] converts any oversampler, of any data type,
into a regression oversampler: it cuts the target into rare and normal bins by relevance, resamples the bins as
classes, and gives continuous targets to the synthetic samples.
[`BoxPlotRelevance`][imblearn_extra.regression.BoxPlotRelevance] computes the default relevance and can be fitted once
on the whole target.
"""

from ._relevance import BoxPlotRelevance
from ._sampler import RegressionOverSampler

__all__: list[str] = ['BoxPlotRelevance', 'RegressionOverSampler']
