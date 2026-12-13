## Why

Tabular generative models that learn the data distribution can sample minority rows that interpolation cannot reach,
and they handle mixed types and missing values natively. Two recent ones run on a CPU with no deep learning stack:
ForestFlow, or Forest-Diffusion (Jolicoeur-Martineau, Fatras, Kachman, AISTATS 2024, PMLR 238:1288–1296,
<https://proceedings.mlr.press/v238/jolicoeur-martineau24a.html>), and adversarial random forests (Watson, Blesch,
Kapar, Wright, AISTATS 2023, PMLR 206:5357–5375, <https://arxiv.org/abs/2205.09435>). D'souza, M, and Sarawagi (AAAI
2025, <https://arxiv.org/abs/2412.15657>) showed that relabeling the region where the classes overlap as a third class
before fitting a generator improves its minority samples across generators. The generators exist as packages, but none
is usable as an imbalanced-learn sampler, and none applies the overlap class.

## What Changes

- Add `GenerativeOverSampler`, which takes a generator object with `fit(X)` and `sample(n_samples)`, fits a clone per
  minority class, and samples the number of rows the sampling strategy asks for.
- Add the option `overlap_class`, which marks minority and majority samples whose nearest neighbors are mostly of
  another class as an overlap class, fits the generators with that class, and drops the overlap samples from the
  output.
- Add adapters for ForestFlow and adversarial random forests behind the optional extras `forest-diffusion` and `arf`.
- Add a distance-to-closest-record check that rejects synthetic rows closer to a real row than a threshold, against
  memorization.

## Capabilities

### New Capabilities

- `generative-oversampling`: oversampling with class-conditional tabular generative models, with the overlap class and
  a memorization check.

### Modified Capabilities

## Impact

- New family `src/imblearn_extra/classification/tabular/generative/`. Depends on `restructure-by-data-type` for the layout.
- Two optional extras. The default install gains no dependency.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
