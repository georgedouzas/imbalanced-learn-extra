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
