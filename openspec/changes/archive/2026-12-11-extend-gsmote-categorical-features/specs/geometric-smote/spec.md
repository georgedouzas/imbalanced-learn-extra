## ADDED Requirements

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
