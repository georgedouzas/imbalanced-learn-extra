## Why

`SOMO` with default parameters fails on a plain imbalanced binary dataset.
`SOMO(random_state=0).fit_resample(*make_classification(500, weights=[0.9, 0.1], random_state=0))` raises
`ValueError: Intra-distribution and inter-distribution sum of proportions for each class label should be either equal
to 0 or 1. Got {1: 0.7999999999999999}`. When a class has filtered clusters but no pair of adjacent filtered clusters,
`DensityDistributor` gives it an inter-cluster share of 0 and keeps its intra-cluster share at `distribution_ratio`,
so the shares sum to 0.8. Seven imbalanced-learn checks fail for `SOMO` for this reason, including
`check_samplers_fit_resample` and `check_samplers_pandas`.

## What Changes

- Normalize the intra-cluster share of a class to 1 when the class has no inter-cluster pair, and the inter-cluster
  share to 1 when it has no intra-cluster cluster.

## Capabilities

### New Capabilities

- `density-distribution`: the split of each class's synthetic samples between filtered clusters and adjacent cluster
  pairs, by density.

### Modified Capabilities

## Impact

- `src/imblearn_extra/clover/distribution/_density.py`, which `SOMO`, `GeometricSOMO`, and `KMeansSMOTE` use.
