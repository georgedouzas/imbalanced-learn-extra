# Spec Delta

## ADDED Requirements

### Requirement: Ready-made samplers are not wrappers

`KMeansSMOTE`, `SOMO`, and `GeometricSOMO` SHALL expose only the parameters they use, and SHALL NOT be instances of
`ClusterOverSampler`.

#### Scenario: Not an instance of the wrapper

- **WHEN** a user checks `isinstance(KMeansSMOTE(), ClusterOverSampler)`
- **THEN** the result is `False`, and every name in `KMeansSMOTE().get_params()` is a parameter of its constructor

### Requirement: Pipeline oversampler is rejected

`ClusterOverSampler` SHALL raise `UnsupportedEstimatorError` when `oversampler` is a `Pipeline`, and the message SHALL
name the `transformer` parameter.

#### Scenario: Pipeline passed

- **WHEN** `ClusterOverSampler(make_pipeline(StandardScaler(), SMOTE())).fit_resample(X, y)` runs
- **THEN** `UnsupportedEstimatorError` is raised with a message that points to `transformer`

## MODIFIED Requirements

### Requirement: Reproducible from the sampler's random state

Every clustering-based sampler SHALL return identical output for identical data and `random_state`, seeding
the inner clusterer, oversampler, and fallback oversampler from `random_state_` when they have no seed.

#### Scenario: Unseeded inner estimators

- **WHEN** `ClusterOverSampler(SMOTE(), KMeans(4), random_state=0).fit_resample(X, y)` runs twice
- **THEN** both outputs are identical

## REMOVED Requirements

### Requirement: Pipeline oversampler is deprecated

**Reason**: The deprecation started in 0.3.0 and announced the removal for 0.5.0.
**Migration**: Pass the oversampler alone, and the preceding steps as `transformer`.
