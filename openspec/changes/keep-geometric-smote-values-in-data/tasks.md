## 1. Implementation

- [ ] 1.1 Add `restrict_to_data=True` to `GeometricSMOTE` with its constraint and docstring
- [ ] 1.2 In `_make_geometric_samples`, keep the shared values and clip the continuous columns to the range of the data before recording `parent_distances_`

## 2. Tests

- [ ] 2.1 Test shared values, the range, and parent distances of the restricted samples, with and without categorical features and with sparse input
- [ ] 2.2 Test that `restrict_to_data=False` reproduces the 0.5.0 output, with fixed expected samples
- [ ] 2.3 Measure the detection ROC AUC on abalone and us_crime with the implementation and record it in this design

## 3. Documentation

- [ ] 3.1 Explain the artifact, `restrict_to_data`, and `deformation_factor` in the Geometric SMOTE section of the user guide
- [ ] 3.2 Rerun the examples that use Geometric SMOTE and update any text their new numbers contradict
