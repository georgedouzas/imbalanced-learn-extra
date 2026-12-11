## Context

The subclasses `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` already take `sampling_strategy` and pass it to their inner
oversampler. scikit-learn meta-estimators respect the parameters of the estimators they wrap, and nested parameters are
reached as `oversampler__sampling_strategy`.

## Decisions

- `sampling_strategy=None` defers to the inner oversampler, so a value set there is respected as scikit-learn
  meta-estimators do, and no existing code changes behavior.
- A value set on the wrapper overrides the inner one, since it was set explicitly at that level. It
  gives a grid search and the imbalanced-learn checks a top-level `sampling_strategy`, as the subclasses have.
- `sampling_strategy` is the last parameter of `ClusterOverSampler`, so existing positional calls keep working.
- The `None` value is added to the parameter constraints by `comply-with-estimator-checks`, which validates them.
