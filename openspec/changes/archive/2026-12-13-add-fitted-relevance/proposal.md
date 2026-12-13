## Why

`RegressionOverSampler` computes the relevance from the target it receives. In cross-validation, that is each training
fold, so the rare values move from fold to fold. A fold whose outliers all fell into the test fold has no rare values,
and `fit_resample` raises `ValueError: No target value is rare`. Camacho, Douzas, and Bacao (ESWA 2022,
doi:10.1016/j.eswa.2021.116387) defined the relevance once on the whole dataset, and the benchmark of
`add-regression-oversampling` only ran after a private callable did the same. The user guide tells users to write that
callable themselves.

## What Changes

- Add `BoxPlotRelevance(extremes='both')` to `imblearn_extra.regression`: `fit(y)` learns the control points of
  Ribeiro's box-plot method, the median and the adjacent values, and `transform(y)` returns the relevance of any target
  values with those control points.
- `RegressionOverSampler(relevance=...)` accepts a relevance estimator. An unfitted one is cloned and fitted on the
  target the sampler receives. One wrapped in scikit-learn's `FrozenEstimator` is used as it is, so
  `FrozenEstimator(BoxPlotRelevance().fit(y))` fixes the rare values across folds. The wrapper is needed because
  cross-validation clones the sampler, and cloning drops the fit of any estimator parameter that is not frozen.
- A plain callable stays supported, and `relevance=None` keeps the current default: `BoxPlotRelevance(extremes)` fitted
  on the target the sampler receives.
- Replace the workaround in the user guide with `FrozenEstimator(BoxPlotRelevance().fit(y))`, and show it in
  cross-validation.

## Capabilities

### New Capabilities

### Modified Capabilities

- `regression-oversampling`: the `relevance` parameter accepts a relevance estimator, and `BoxPlotRelevance` is public.

## Impact

- `src/imblearn_extra/regression/_relevance.py`: `BoxPlotRelevance` replaces the private `box_plot_relevance` function.
- `src/imblearn_extra/regression/_sampler.py`: the `relevance` parameter and its constraint.
- `imblearn_extra.regression` exports `BoxPlotRelevance`.
- Not breaking: every value `relevance` accepted in 0.5.0 keeps its meaning.
