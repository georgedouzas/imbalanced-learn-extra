## Why

The clustering-based samplers, `ClusterOverSampler`, `KMeansSMOTE`, `SOMO`, and `GeometricSOMO`, do not honor the
sampling strategy. An audit against scikit-learn 1.9.1 and imbalanced-learn 0.14.2 found three defects that the test
suite misses.

- A strategy that leaves out a non-majority class raises `KeyError`. On three-class data,
  `KMeansSMOTE(sampling_strategy='minority').fit_resample(X, y)` fails with `KeyError: np.int64(1)` at
  `clover/over_sampling/_cluster.py:138`, because the distributor builds distributions for every non-majority class
  whatever `sampling_strategy_` asks for. imbalanced-learn's `check_samplers_sampling_strategy_fit_resample` fails for
  `KMeansSMOTE` and `GeometricSOMO`.
- The generated counts miss the strategy. Per-cluster `round()` and an offset heuristic at `_cluster.py:130-138` give
  450 instead of 449 for `GeometricSOMO`, 357 instead of 356 for `SOMO`, and 507 instead of 505 for `KMeansSMOTE`.
  `check_samplers_fit_resample` fails for `GeometricSOMO` because a class ends below the majority count.
- Balanced input raises `ValueError: No samples were generated` with the default `raise_error=True`, while
  imbalanced-learn's samplers and `GeometricSMOTE` return the data unchanged.

## What Changes

- Split the samples of each class of `sampling_strategy_` over its clusters and cluster pairs, so classes outside the
  strategy get none.
- Split the count of each class across clusters with the largest-remainder method, so the per-cluster counts sum to the
  requested count exactly.
- Return the input unchanged when the strategy asks for no sample, and raise or warn only when samples were requested
  and no cluster qualified.

## Capabilities

### New Capabilities

- `cluster-oversampling`: generation of synthetic samples within and between clusters, in the counts the sampling
  strategy asks for.

### Modified Capabilities

## Impact

- `src/imblearn_extra/clover/over_sampling/_cluster.py`, `clover/distribution/base.py`, and
  `clover/distribution/_density.py`.
- The output of the clustering-based samplers changes by a few samples per class. The changelog records it.
