## Why

imbalanced-learn ships `imblearn.over_sampling.KMeansSMOTE`, and this library ships
`imblearn_extra.clover.over_sampling.KMeansSMOTE` with the same name, a copied docstring example, and different
behavior. A comparison on the current versions found:

- On three-class data with proportions 60, 30, and 10 percent, imbalanced-learn's version raises
  `RuntimeError: No clusters found with sufficient samples of class 2`, while this library's balances all three
  classes.
- The density formula differs, and so do the parameter names, `cluster_balance_threshold` and `density_exponent`
  there against `imbalance_ratio_threshold` and `distances_exponent` here.
- imbalanced-learn's version has parameter validation, `n_jobs`, and sparse support, which other changes add here.

Users cannot tell which one to use, and importing both shadows one name.

## What Changes

- Document the differences in the class docstring and the user guide, with the multiclass behavior and the density
  definition of the paper.
- Replace the copied docstring example with one that shows the multiclass case.
- Decide in this change whether to add an alias that avoids the name clash, and record the decision in the design.

## Capabilities

### New Capabilities

### Modified Capabilities

## Impact

- Documentation and the docstring of `KMeansSMOTE`. No behavior change.
- Builds on `fix-clover-sampling-counts`, `fix-clover-random-state`, `comply-with-estimator-checks`, and
  `add-sparse-input-support`, after which this version is at least as robust as imbalanced-learn's.
