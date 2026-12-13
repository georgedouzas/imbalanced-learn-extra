# geometric-smote Specification

## Purpose

Geometric SMOTE oversampling of numeric and mixed data.

## Requirements

### Requirement: Categorical encoding matches SMOTENC

For data with categorical features, `GeometricSMOTE` SHALL scale the one-hot encoded categories by the median standard
deviation of the numeric features divided by the square root of 2, computed on the class being resampled.

#### Scenario: Per-class median

- **WHEN** three-class mixed data is resampled where one class has a null median standard deviation
- **THEN** the other classes use their own median and resampling succeeds

#### Scenario: Agreement with SMOTENC

- **WHEN** `GeometricSMOTE(truncation_factor=1.0, deformation_factor=0.0, selection_strategy='minority')` and
  `SMOTENC` encode the same mixed data
- **THEN** both compute the same scaled one-hot values

### Requirement: Categorical feature selection

`GeometricSMOTE` SHALL accept `categorical_features` as indices, a boolean mask, column names, or `'auto'`, where
`'auto'` selects the columns of pandas `category` dtype.

#### Scenario: Automatic detection

- **WHEN** a DataFrame with one `category` column is resampled with `categorical_features='auto'`
- **THEN** that column is treated as categorical and its synthetic values are observed categories

#### Scenario: Column names

- **WHEN** `categorical_features=['c']` is given with a DataFrame holding column `c`
- **THEN** column `c` is treated as categorical

### Requirement: Configurable encoder

`GeometricSMOTE` SHALL encode the categorical features with `categorical_encoder`, a clone of a `OneHotEncoder` by
default, and SHALL expose the fitted encoder as `categorical_encoder_`.

#### Scenario: Custom encoder

- **WHEN** a `OneHotEncoder(min_frequency=5)` is passed
- **THEN** the fitted `categorical_encoder_` has that setting

### Requirement: All-categorical data is rejected

`GeometricSMOTE` SHALL reject data whose features are all categorical with a `ValueError` that points to imbalanced-learn's
`SMOTEN`.

#### Scenario: Only categorical features

- **WHEN** every column is selected by `categorical_features`
- **THEN** a `ValueError` naming `SMOTEN` is raised before any sample is generated

### Requirement: Recorded parents

`GeometricSMOTE` SHALL expose, after `fit_resample`, `parents_`, the indices in the input of the seed and of the
second instance of every synthetic sample, in output order, and `parent_distances_`, their distances to the sample in
the space where it was generated. Its output SHALL be unchanged.

#### Scenario: Parents of the synthetic samples

- **WHEN** `GeometricSMOTE(random_state=0).fit_resample(X, y)` runs
- **THEN** `parents_` has one row of two input indices per synthetic sample, each seed is of the sample's class, and
  the output equals the output before the change

### Requirement: Synthetic values stay within the data

When `restrict_to_data` is `True`, the default, every continuous feature of a synthetic sample of `GeometricSMOTE`
SHALL equal the value its two parents share, when they share one, and SHALL lie within the range of the feature in the
data passed to `fit_resample`. `parent_distances_` SHALL be measured from the returned sample. When `restrict_to_data`
is `False`, the samples SHALL follow the hypersphere geometry unchanged.

#### Scenario: A value the parents share

- **WHEN** a continuous feature has the same value in the center and the surface point of a synthetic sample
- **THEN** the synthetic sample has that value

#### Scenario: Within the range of the data

- **WHEN** `GeometricSMOTE()` resamples data
- **THEN** every continuous value of every synthetic sample lies between the minimum and the maximum of its feature in
  the data

#### Scenario: The geometry of the paper

- **WHEN** `GeometricSMOTE(restrict_to_data=False, random_state=0)` resamples data
- **THEN** it returns the samples of `GeometricSMOTE(random_state=0)` in version 0.5.0
