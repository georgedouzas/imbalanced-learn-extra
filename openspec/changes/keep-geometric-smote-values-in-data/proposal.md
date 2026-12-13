## Why

Geometric SMOTE draws each synthetic sample inside a hypersphere around a minority sample, so every coordinate gets a
random offset. It never reproduces a value that occurs in the data, even when both parents of the sample share it,
and it places a tenth or more of its values outside the range of their feature, such as negative proportions or
one-hot columns at -0.05 and 1.07. A tree model exploits both: on imbalanced-learn's abalone and us_crime benchmarks,
a gradient-boosting model separates the synthetic samples of `GeometricSMOTE()` from the real minority samples with a
ROC AUC of 1.0, against 0.82 and 0.75 for SMOTE, and a gradient-boosting classifier trained after Geometric SMOTE
predicts the minority class as rarely as one trained with no resampling.

Measured on the same data, after the fact, with the recorded `parents_`:

| Detection ROC AUC (0.5 means indistinguishable) | Geometric SMOTE | Shared values kept, range clipped | SMOTE |
| --- | --- | --- | --- |
| abalone, default parameters | 1.0 | 0.74 | 0.82 |
| us_crime, default parameters | 1.0 | 0.97 | 0.75 |
| us_crime, `deformation_factor=0.9` | 1.0 | 0.53 | 0.75 |

## What Changes

- Add a `restrict_to_data` parameter to `GeometricSMOTE`, `True` by default. When `True`, every continuous feature of
  a synthetic sample keeps the value its two parents share, if they share one, and is clipped to the range of the
  feature in the data the sampler receives.
- `restrict_to_data=False` keeps the geometry of the paper unchanged, and reproduces the output of 0.5.0.
- `parent_distances_` is computed from the restricted sample, so regression targets follow the values returned.
- Document the artifact and the parameter in the user guide, with the remaining detectability in high dimensions and
  the effect of `deformation_factor`.
- **BREAKING**: with the default parameters, `GeometricSMOTE` returns different synthetic samples than in 0.5.0.

## Capabilities

### New Capabilities

### Modified Capabilities

- `geometric-smote`: synthetic values stay within the values of the data unless `restrict_to_data=False`.

## Impact

- `src/imblearn_extra/classification/tabular/smote/_geometric_smote.py`: the parameter, its constraint, and the
  restriction in `_make_geometric_samples`.
- `GeometricSOMO` and `ClusterOverSampler` with `GeometricSMOTE` inherit the new default.
- Tests, the user guide, and the examples that use Geometric SMOTE, whose numbers change.
