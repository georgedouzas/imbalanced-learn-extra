# cluster-oversampling Specification

## Purpose

Oversampling inside clusters and between adjacent clusters by `ClusterOverSampler`, `KMeansSMOTE`, `SOMO`, and `GeometricSOMO`: which classes grow, by how many samples, and how the randomness is seeded.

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

Every clustering-based sampler SHALL return identical output for identical data and `random_state`, seeding
the inner clusterer, oversampler, and fallback oversampler from `random_state_` when they have no seed.

#### Scenario: Unseeded inner estimators

- **WHEN** `ClusterOverSampler(SMOTE(), KMeans(4), random_state=0).fit_resample(X, y)` runs twice
- **THEN** both outputs are identical

### Requirement: Independent random streams per cluster

Each cluster job SHALL use its own seed drawn from `random_state_`.

#### Scenario: Different clusters draw differently

- **WHEN** `KMeansSMOTE(random_state=0)` generates samples in four clusters
- **THEN** the first random draw differs between the clusters

### Requirement: Explicit cluster-level parallelism

Every clustering-based sampler SHALL accept `n_jobs` and SHALL use it, and nothing else, as the number of parallel
cluster jobs, and its output SHALL not depend on it.

#### Scenario: Same output for any number of jobs

- **WHEN** `KMeansSMOTE(random_state=0, n_jobs=1)` and `KMeansSMOTE(random_state=0, n_jobs=2)` resample the same data
- **THEN** the outputs are identical

### Requirement: The wrapper exposes the sampling strategy

`ClusterOverSampler` SHALL accept a `sampling_strategy` parameter with the values imbalanced-learn accepts and `None`.
With `None` it SHALL use the strategy of its inner oversampler, and with any other value it SHALL use that value
instead.

#### Scenario: Grid search over the strategy

- **WHEN** `GridSearchCV` searches `sampling_strategy` of a pipeline step holding `ClusterOverSampler`
- **THEN** each candidate strategy is applied

#### Scenario: Inner strategy by default

- **WHEN** the inner oversampler has `sampling_strategy=0.5` and the wrapper has `None`
- **THEN** the inner oversampler's strategy is used

#### Scenario: Wrapper strategy overrides

- **WHEN** the inner oversampler has `sampling_strategy=0.5` and the wrapper has `'auto'`
- **THEN** the wrapper's strategy is used

### Requirement: Mixed data through a clustering space

`ClusterOverSampler` SHALL cluster on the output of its `transformer`, or on `X` when it is `None`, and SHALL pass the
original features of each cluster to the oversampler, returning samples in the original feature space.

#### Scenario: SMOTENC inside clusters

- **WHEN** `ClusterOverSampler(SMOTENC([0]), KMeans(), transformer=OneHotEncoder-based ColumnTransformer)` resamples
  mixed data
- **THEN** it returns the original columns with synthetic rows whose category column holds observed categories

### Requirement: Distributor interface

`ClusterOverSampler` SHALL accept as `distributor` an estimator with `fit(X, y, labels, neighbors)` that stores the
distributions in `intra_distribution_` and `inter_distribution_`, SHALL raise `InvalidParameterError` when the
distributor has no `fit`, and `BaseDistributor` SHALL have no `fit_distribute`.

#### Scenario: A distributor is fitted and read

- **WHEN** `DensityDistributor().fit(X, y, labels)` runs
- **THEN** it returns the distributor, with the distributions in `intra_distribution_` and `inter_distribution_`

#### Scenario: A distributor without fit is rejected

- **WHEN** `ClusterOverSampler` runs with a distributor that has no `fit`
- **THEN** it raises `InvalidParameterError` naming `fit`

### Requirement: Oversampling without a clusterer

`ClusterOverSampler(oversampler, clusterer=None)` SHALL treat all samples as one cluster, and SHALL return the original
samples followed by as many synthetic samples per class, in the same class order, as the oversampler alone. The
synthetic samples SHALL be drawn with the seed of each cluster job, so they need not equal those of the oversampler.

#### Scenario: Same counts and order as the oversampler

- **WHEN** `SMOTE(random_state=5)` and `ClusterOverSampler(SMOTE(random_state=5), clusterer=None)` resample the same
  multi-class data
- **THEN** both return the original samples first and identical resampled targets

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
