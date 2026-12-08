## ADDED Requirements

### Requirement: Mixed data through a clustering space

`ClusterOverSampler` SHALL cluster on the output of its `transformer`, or on `X` when it is `None`, and SHALL pass the
original features of each cluster to the oversampler, returning samples in the original feature space.

#### Scenario: SMOTENC inside clusters

- **WHEN** `ClusterOverSampler(SMOTENC([0]), KMeans(), transformer=OneHotEncoder-based ColumnTransformer)` resamples
  mixed data
- **THEN** it returns the original columns with synthetic rows whose category column holds observed categories

### Requirement: Pipeline oversampler is deprecated

`ClusterOverSampler` SHALL emit a `FutureWarning` when `oversampler` is a `Pipeline`, naming the `transformer`
parameter.

#### Scenario: Pipeline passed

- **WHEN** `oversampler=make_pipeline(StandardScaler(), SMOTE())`
- **THEN** a `FutureWarning` points to `transformer`
