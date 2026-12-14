## Why

Every oversampler in the library, and every one in imbalanced-learn, accepts all the synthetic samples it generates.
Samples that land in the majority region or on top of label noise make the minority class harder to learn, not
easier. Seedat, Huynh, van Breugel, and van der Schaar (Curated LLM, ICML 2024, PMLR 235:44060–44092,
<https://proceedings.mlr.press/v235/seedat24a.html>) showed that filtering synthetic samples by their training
dynamics, the confidence and the aleatoric uncertainty a model assigns to them across checkpoints, improved every
generator they tested. The method is generator-agnostic, so one meta-sampler makes every existing oversampler more
robust to noise. No package offers it as an imbalanced-learn sampler.

## What Changes

- Add `CuratedOverSampler`, a meta-sampler that wraps any oversampler, generates candidates, scores each synthetic
  sample by the mean confidence in its assigned class and the aleatoric uncertainty across the checkpoints of an
  estimator trained on the real data, and keeps only the samples that pass both thresholds.
- Generate again until the sampling strategy is met or a round limit is reached.
- Expose the scores of the kept and the discarded samples as learned attributes for inspection.

## Capabilities

### New Capabilities

- `synthetic-data-curation`: filtering of the synthetic samples of any oversampler by the training dynamics of an
  estimator fitted on the real data.

### Modified Capabilities

## Impact

- New family `src/imblearn_extra/classification/tabular/curation/` with tests under `tests/classification/tabular/curation/`. Depends on
  `restructure-by-data-type` for the layout.
- No new runtime dependency. The default estimator is scikit-learn's `HistGradientBoostingClassifier`, whose staged
  predictions give the checkpoints.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
