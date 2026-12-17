# Spec Delta

## ADDED Requirements

### Requirement: Ready-made samplers are not wrappers

`KMeansSMOTE`, `SOMO`, and `GeometricSOMO` SHALL expose only the parameters they use, and SHALL NOT be instances of
`ClusterOverSampler`.

#### Scenario: Not an instance of the wrapper

- **WHEN** a user checks `isinstance(KMeansSMOTE(), ClusterOverSampler)`
- **THEN** the result is `False`, and every name in `KMeansSMOTE().get_params()` is a parameter of its constructor

### Requirement: Pipeline as the oversampler

`ClusterOverSampler` SHALL accept an imbalanced-learn `Pipeline` as `oversampler` without a warning. It SHALL cluster
the data as without a pipeline, SHALL generate the samples of each cluster with the last step on the data transformed by
the earlier steps, and SHALL return the original and synthetic samples in the transformed space.

#### Scenario: Samples in the transformed space

- **WHEN** `ClusterOverSampler(make_pipeline(StandardScaler(), SMOTE()), KMeans(3)).fit_resample(X, y)` runs
- **THEN** no warning is raised, the clusters are those of `X`, and the first rows of the output equal the scaled `X`

#### Scenario: The steps of the caller stay unfitted

- **WHEN** the same sampler runs with a `StandardScaler` the caller holds
- **THEN** that `StandardScaler` is not fitted

## MODIFIED Requirements

### Requirement: Reproducible from the sampler's random state

Every clustering-based sampler SHALL return identical output for identical data and `random_state`, seeding
the inner clusterer, oversampler, and fallback oversampler from `random_state_` when they have no seed.

#### Scenario: Unseeded inner estimators

- **WHEN** `ClusterOverSampler(SMOTE(), KMeans(4), random_state=0).fit_resample(X, y)` runs twice
- **THEN** both outputs are identical

## REMOVED Requirements

### Requirement: Pipeline oversampler is deprecated

**Reason**: A pipeline generates samples in a transformed space while the clusters stay in the original one, which
`transformer` cannot do, so it is supported instead of deprecated.
**Migration**: None. The code that passes a pipeline keeps working, without the warning.
