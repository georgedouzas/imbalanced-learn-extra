# cluster-oversampling Specification

## Purpose

Oversampling inside clusters and between adjacent clusters by `ClusterOverSampler` and its subclasses `KMeansSMOTE`, `SOMO`, and `GeometricSOMO`: which classes grow, by how many samples, and how the randomness is seeded.

## Requirements

### Requirement: Only the targeted classes are oversampled

The clustering-based samplers SHALL generate samples only for the classes in `sampling_strategy_`, and SHALL accept
every strategy imbalanced-learn accepts, including `'minority'`, `'not majority'`, a float, and a dict.

#### Scenario: Minority strategy on three classes

- **WHEN** `KMeansSMOTE(sampling_strategy='minority', random_state=0).fit_resample(X, y)` runs on three-class data
- **THEN** only the smallest class grows and the other two keep their counts

#### Scenario: Dict strategy naming one class

- **WHEN** the strategy is `{2: 360}` on three-class data
- **THEN** class 2 has 360 samples and the other classes are unchanged

### Requirement: Exact counts

The clustering-based samplers SHALL return, for every targeted class, exactly the number of samples the strategy asks
for, whenever enough clusters qualify.

#### Scenario: Counts match the strategy

- **WHEN** any clustering-based sampler resamples a dataset with `sampling_strategy='auto'`
- **THEN** every class has exactly as many samples as the majority class

### Requirement: Balanced input is a no-op

The clustering-based samplers SHALL return the input unchanged when the strategy asks for no sample, whatever
`raise_error` is.

#### Scenario: Balanced data

- **WHEN** a clustering-based sampler resamples data with 100 samples per class
- **THEN** it returns the same samples and raises nothing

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
