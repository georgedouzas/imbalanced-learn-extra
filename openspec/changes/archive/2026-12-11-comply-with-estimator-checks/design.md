## Context

imbalanced-learn's `BaseOverSampler._parameter_constraints` covers `sampling_strategy` and `random_state` only. Its own
samplers extend it and use `_fit_context`.

## Decisions

- Constraints extend the base dictionary, following imbalanced-learn's samplers.
- The check harness uses `parametrize_with_checks` from both libraries with `expected_failed_checks`, so a newly
  passing check is noticed.
- The one accepted failure is scikit-learn's `check_clustering` for `SOM`, which needs control of the number of
  clusters that a map does not have.
- Docstrings that used the private random-state text write it out.
- `ClusterOverSampler` drops its `fit_resample` override and inherits the base one, which carries `_fit_context` and
  restores the input container without `ArraysTransformer`. Its `_fit_resample` checks the estimators and recomputes
  `sampling_strategy_` from the inner oversampler, since the base computes it from `sampling_strategy`, which may be
  `None`. Its `sampling_strategy` constraint is the base one plus `None`.
- The subclasses of `ClusterOverSampler` reuse the constraints already declared by `SMOTE`, `GeometricSMOTE`, and
  `DensityDistributor` for the parameters they forward, so each range lives in one place.
- `BaseDistributor` validates with `dtype=None`, since a `ClusterOverSampler` without a clusterer passes categorical
  data through it. `DensityDistributor` computes distances and validates as numeric. Both declare sparse support, which
  the sparse change made true.
- The constraint classes come from `sklearn.utils._param_validation`, which has no public path. They join
  `_fit_context` as the exceptions to the public-API rule, as in imbalanced-learn's own samplers.
- The harness seeds every estimator that has a `random_state`, since imbalanced-learn's checks compare two
  `fit_resample` calls and its own suite seeds its samplers the same way.

## Risks / Trade-offs

- Users passing invalid values get an error where they got silent misbehavior. The changelog lists the new constraints.
