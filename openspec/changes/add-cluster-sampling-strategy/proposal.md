## Why

`ClusterOverSampler` has no `sampling_strategy` parameter and reads the strategy of its inner oversampler instead
(`clover/over_sampling/_cluster.py:494-500`). Yet it inherits the `sampling_strategy` constraint of
`BaseOverSampler`. `set_params(sampling_strategy=...)` raises `Invalid parameter 'sampling_strategy'`, so a grid search
over the strategy, which every other imbalanced-learn oversampler supports, fails. imbalanced-learn's
`check_samplers_sampling_strategy_fit_resample` and scikit-learn's `check_param_validation` fail for it.

## What Changes

- Add `sampling_strategy=None` to `ClusterOverSampler`. `None` defers to the strategy of the inner oversampler, and any
  other value overrides it.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: the wrapper exposes the sampling strategy and defers to the inner oversampler by default.

## Impact

- `src/imblearn_extra/clover/over_sampling/_cluster.py`. Existing code keeps its behavior, since a strategy set on the
  inner oversampler is still used.
