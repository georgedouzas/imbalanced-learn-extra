## ADDED Requirements

### Requirement: Reproducible from the sampler's random state

`ClusterOverSampler` and its subclasses SHALL return identical output for identical data and `random_state`, seeding
the inner clusterer, oversampler, and fallback oversampler from `random_state_` when they have no seed.

#### Scenario: Unseeded inner estimators

- **WHEN** `ClusterOverSampler(SMOTE(), KMeans(4), random_state=0).fit_resample(X, y)` runs twice
- **THEN** both outputs are identical

### Requirement: Independent random streams per cluster

Each cluster job SHALL use its own seed drawn from `random_state_`.

#### Scenario: Different clusters draw differently

- **WHEN** `KMeansSMOTE(random_state=0)` generates samples in four clusters
- **THEN** the first random draw differs between the clusters
