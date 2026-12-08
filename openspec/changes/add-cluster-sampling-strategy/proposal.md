## Why

`ClusterOverSampler` has no `sampling_strategy` parameter and reads the strategy of its inner oversampler instead
(`clover/over_sampling/_cluster.py:494-500`). Yet it inherits the `sampling_strategy` constraint of
`BaseOverSampler`. `set_params(sampling_strategy=...)` raises `Invalid parameter 'sampling_strategy'`, so a grid search
over the strategy, which every other imbalanced-learn oversampler supports, fails. imbalanced-learn's
`check_samplers_sampling_strategy_fit_resample` and scikit-learn's `check_param_validation` fail for it.

## What Changes

- Add `sampling_strategy='auto'` to `ClusterOverSampler`, and make it override the strategy of the inner oversampler.
- Warn when the inner oversampler's strategy is not its default and differs from the wrapper's, since it is ignored.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: the wrapper owns the sampling strategy.

## Impact

- `src/imblearn_extra/clover/over_sampling/_cluster.py`. Code that set the strategy on the inner oversampler gets a
  warning and must move it to the wrapper. The changelog explains the migration.
