## 1. Parents

- [ ] 1.1 Record `parents_` and `parent_distances_` in `GeometricSMOTE`, keeping its output unchanged

## 2. Meta-estimator

- [ ] 2.1 Add Ribeiro's box-plot relevance with `extremes`, the 0.8 default threshold, a user relevance callable, and the binning into a normal bin and one rare bin per region
- [ ] 2.2 Add `RegressionOverSampler` in `imblearn_extra.regression` with the sampling strategy of continuous targets, the targets from parents or from `regressor`, the passthrough of class labels, and tags from the wrapped oversampler

## 3. Verification

- [ ] 3.1 Test every scenario, including `SMOTE`, `ADASYN`, `RandomOverSampler`, `GeometricSMOTE`, and `TextOverSampler` through the wrapper, use inside an imbalanced-learn `Pipeline` with a regressor, and the estimator checks
- [ ] 3.2 Reproduce the paper's protocol on three of its datasets (from KEEL and https://paobranco.github.io/DataSets-IR/), with their thresholds and extremes: `RegressionOverSampler(GeometricSMOTE())` against no resampling, random undersampling, `RegressionOverSampler(RandomOverSampler())`, and `RegressionOverSampler(SMOTE())` as SMOTER, two repetitions of stratified 5-fold cross-validation, linear regression, gradient boosting, SVR, and random forest, and the paper's grid of selection strategies, truncation factors, and deformation factors; record the root mean squared error overall and on the rare samples

## 4. Documentation

- [ ] 4.1 Add a user guide section on regression oversampling, with the target rule of each oversampler and the minimum bin size, an example on a skewed regression target, and the paper Camacho, Douzas, Bacao, "Geometric SMOTE for regression", Expert Systems with Applications 193, 116387, 2022, doi:10.1016/j.eswa.2021.116387, in the README's "Citing" section under the Geometric SMOTE publications
