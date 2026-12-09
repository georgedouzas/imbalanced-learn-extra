## Why

`GeometricSMOTE` handles mixed data with the encoding trick of `SMOTENC`, and copies two parts of it that
imbalanced-learn 0.12.0 fixed (<https://imbalanced-learn.org/stable/whats_new.html>).

- One-hot entries are scaled by `median_std_ / 2` at `gsmote/geometric_smote.py:474`, while the corrected `SMOTENC`
  divides by the square root of 2 (imbalanced-learn #1014), so the categorical distance contributes the intended amount.
- The median standard deviation is computed on the minority class only, at `:462`, while the corrected `SMOTENC`
  computes it for each class being resampled (imbalanced-learn #1015), which also fixes multiclass data with a null
  median.

## What Changes

- Scale the one-hot entries by `median_std / sqrt(2)`.
- Compute the median standard deviation of the numeric features for each class being resampled, inside the per-class
  loop.

## Capabilities

### New Capabilities

- `geometric-smote`: Geometric SMOTE oversampling of numeric and mixed data.

### Modified Capabilities

## Impact

- `src/imblearn_extra/gsmote/geometric_smote.py`. Outputs change for mixed data. The changelog records it.
