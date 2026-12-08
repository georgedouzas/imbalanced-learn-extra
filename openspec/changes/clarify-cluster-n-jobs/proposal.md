## Why

Parallelism in the clustering-based samplers is inconsistent. `KMeansSMOTE`, `SOMO`, and `GeometricSOMO` have no
`n_jobs` parameter, yet `clover/over_sampling/_cluster.py:436-440` probes for one with `hasattr`, and it uses the
`n_jobs` of a `NearestNeighbors` passed as `k_neighbors` as the number of joblib workers across clusters. Only
`ClusterOverSampler` exposes `n_jobs`, and its output does not depend on it, which is correct.

## What Changes

- Add `n_jobs` to `KMeansSMOTE`, `SOMO`, and `GeometricSOMO`, passed to the cluster-level parallelism.
- Remove the `hasattr` probing and stop reusing the neighbors estimator's `n_jobs` for the cluster jobs.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: cluster-level parallelism is set by an explicit `n_jobs` on every clustering-based sampler.

## Impact

- The three subclasses and `_cluster.py`.
