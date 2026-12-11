## Why

`GeometricSMOTE` supports mixed data only through integer indices or a boolean mask in `categorical_features`, while
imbalanced-learn's `SMOTENC` and `SMOTEN` accept more.

- `categorical_features='auto'` with a pandas `category` column fails with `TypeError: iteration over a 0-d array`,
  where `SMOTENC` detects the categorical columns.
- Column names such as `['c']` fail with `categorical indices are out of range`.
- There is no `categorical_encoder` parameter, which `SMOTENC` and `SMOTEN` have had since imbalanced-learn 0.11.
- All-categorical data is rejected, the case `SMOTEN` covers.

The code is at `gsmote/geometric_smote.py:251-286`.

## What Changes

- Accept `categorical_features='auto'`, which takes the pandas `category` columns, and column names.
- Add `categorical_encoder`, defaulting to a `OneHotEncoder`.
- Generate all-categorical data with the value-difference metric of `SMOTEN` for the neighbors and the geometric
  selection of the categories, or reject it with a message pointing to `SMOTEN` if the geometric variant does not hold
  up in the benchmark. The benchmark in the design rejects it.

## Capabilities

### New Capabilities

### Modified Capabilities

- `geometric-smote`: categorical feature selection by detection and by name, a configurable encoder, and
  all-categorical data.

## Impact

- `src/imblearn_extra/gsmote/geometric_smote.py`. Existing index and mask arguments keep working. The fitted `ohe_`
  attribute becomes `categorical_encoder_`.
- pandas joins the test dependencies.
