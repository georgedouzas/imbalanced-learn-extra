## Why

A distributor's result is a description of the data as a whole, the share of the generated samples per cluster and per
pair of clusters, which `fit` already stores in the fitted attributes `intra_distribution_` and `inter_distribution_`.
`fit_distribute` only calls `fit` and returns those two attributes, a method scikit-learn does not have. Its
estimators that describe the data, such as `EmpiricalCovariance` with `covariance_`, expose the result as fitted
attributes only. `ClusterOverSampler` already calls `fit` and reads the attributes, yet requires `fit_distribute`.

## What Changes

- **BREAKING**: remove `BaseDistributor.fit_distribute`. Call `fit` and read `intra_distribution_` and
  `inter_distribution_`.
- `ClusterOverSampler` requires a distributor with `fit` instead of `fit_distribute`.
- The user guide shows `fit` and the two attributes. No deprecation period.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: the distributor interface is `fit` and the two distribution attributes.

## Impact

- `src/imblearn_extra/tabular/clover/_distribution.py`, `_cluster.py`, `tests/tabular/clover/`, and
  `docs/overview/user_guide.md`.
