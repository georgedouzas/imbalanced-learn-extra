# estimator-compliance Specification

## Purpose

Keep every estimator compatible with the scikit-learn and imbalanced-learn estimator contracts, through declared parameter constraints and passing both libraries' estimator checks, with each expected failure listed and explained.

## Requirements

### Requirement: Estimator checks in the test suite

The test suite SHALL run scikit-learn's and imbalanced-learn's estimator checks on every public estimator, and SHALL
list every expected failure with its reason.

#### Scenario: A new estimator is covered

- **WHEN** a public estimator is added to the package
- **THEN** the checks run on it without any change to the test module other than its expected failures

### Requirement: Declared parameter constraints

Every public estimator SHALL declare `_parameter_constraints` for all of its parameters and SHALL raise
`InvalidParameterError` at `fit` or `fit_resample` for a value outside them.

#### Scenario: Out-of-range parameter

- **WHEN** `GeometricSMOTE(truncation_factor=5.0).fit_resample(X, y)` runs
- **THEN** it raises `InvalidParameterError` naming `truncation_factor` and its allowed interval

### Requirement: Numeric validation without categorical features

`GeometricSMOTE` SHALL validate its input as numeric when `categorical_features` is `None`, so non-numeric input is
rejected at validation.

#### Scenario: String data without categorical features

- **WHEN** an object array of strings is passed without `categorical_features`
- **THEN** a `ValueError` saying the string could not be converted to float is raised before any sample is generated

#### Scenario: Non-convertible objects without categorical features

- **WHEN** an object array holding a value that is neither a string nor a number is passed without
  `categorical_features`
- **THEN** a `TypeError` is raised before any sample is generated

### Requirement: Public dependency API only

The package SHALL import only public names of scikit-learn and imbalanced-learn, with the private `_fit_context`
decorator and the constraint classes of `sklearn.utils._param_validation` as the exceptions the scikit-learn contract
expects.

#### Scenario: No private imbalanced-learn import

- **WHEN** the source is searched for imports from `imblearn` modules whose name starts with an underscore
- **THEN** none is found
