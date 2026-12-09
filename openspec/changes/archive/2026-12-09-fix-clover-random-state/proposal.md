## Why

The clustering-based samplers mishandle randomness in two ways.

- Every cluster draws the same random stream. `clone` copies the integer seed or the `RandomState` of the inner
  oversampler into every cluster job (`clover/over_sampling/_cluster.py:69`, `_kmeans_smote.py:191`, `_somo.py`,
  `_gsomo.py`). Instrumenting the jobs showed the first draw of every cluster of `KMeansSMOTE` is `574235448`. The
  synthetic samples of different clusters are therefore correlated.
- `ClusterOverSampler` ignores its own `random_state`. Two runs of
  `ClusterOverSampler(SMOTE(), KMeans(4), random_state=0)` give different outputs, the fitted `oversampler_` and
  `clusterer_` keep `random_state=None` (`_cluster.py:79`, `:475-491`), and the `RandomOverSampler` fallback at `:504`
  is created without a seed.

## What Changes

- Draw one seed per cluster job from `random_state_` and set it on that job's clone of the oversampler.
- Seed the inner clusterer, oversampler, and fallback from `random_state_` when they have no seed of their own.

## Capabilities

### New Capabilities

### Modified Capabilities

- `cluster-oversampling`: generation becomes reproducible from the sampler's `random_state`, with independent streams
  per cluster.

## Impact

- `src/imblearn_extra/clover/over_sampling/_cluster.py` and the three subclasses. Outputs change for every seed. The
  changelog records it.
