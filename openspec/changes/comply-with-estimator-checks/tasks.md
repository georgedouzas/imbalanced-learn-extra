## 1. Harness

- [x] 1.1 Add the test module running scikit-learn's and imbalanced-learn's `parametrize_with_checks` on every public estimator, with the current failures listed

## 2. Compliance

- [x] 2.1 Declare `_parameter_constraints` for every estimator and remove the manual checks they replace
- [x] 2.2 Wrap the overridden `fit` of `ClusterOverSampler`, `SOM`, and `BaseDistributor` with `_fit_context`
- [x] 2.3 Swap the mixin order of `SOM` and use `validate_data` in `SOM` and `DensityDistributor`
- [x] 2.4 Validate `GeometricSMOTE` input as numeric without categorical features
- [x] 2.5 Remove the private imbalanced-learn imports
- [x] 2.6 Shrink the expected-failure map to the accepted `check_clustering` failure and the failures owned by other open changes, each linked to its issue

## 3. Wrap-up

- [x] 3.1 Name scikit-learn and imbalanced-learn as the ecosystem contract in the constitution's Project Profile
- [x] 3.2 Add a changelog entry listing the new parameter constraints
