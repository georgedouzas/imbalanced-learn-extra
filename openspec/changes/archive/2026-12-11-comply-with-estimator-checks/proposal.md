## Why

The test suite never runs the estimator checks of scikit-learn and imbalanced-learn. Running scikit-learn 1.9.1's
`parametrize_with_checks` and imbalanced-learn 0.14.2's checks on the eight public estimators gives 41 failures, 392
passes, and 8 skips. Beyond the bugs filed separately, they show these compliance gaps:

- No estimator declares `_parameter_constraints`. `check_param_validation` fails for all six samplers, and bad values
  pass silently: `GeometricSMOTE(truncation_factor=5.0)`, `deformation_factor=-3.0`,
  `ClusterOverSampler(raise_error='no')`, and `KMeansSMOTE(kmeans_estimator=0.0)` all run. `ClusterOverSampler`
  overrides `fit` and `fit_resample` without `_fit_context` (`clover/over_sampling/_cluster.py:376`, `:395`).
- `SOM` declares `BaseEstimator` before `ClusterMixin` (`clover/clusterer/_som.py:66`) and validates with `check_array`
  instead of `validate_data`, so `check_mixin_order` and the `n_features_in_` checks fail. `DensityDistributor` fails
  the `n_features_in_` checks and `check_dtype_object`.
- `GeometricSMOTE` accepts string data without `categorical_features` and fails late with
  `could not convert string to float`, so `check_dtype_object` fails (`gsmote/geometric_smote.py:319-326`).
- The package imports private imbalanced-learn names, `imblearn.utils._docstring._random_state_docstring` and
  `imblearn.utils._validation.ArraysTransformer`, which can break in any release.

## What Changes

- Declare `_parameter_constraints` for every estimator with `Interval`, `StrOptions`, and `HasMethods`, remove the
  manual checks they replace, and wrap the overridden `fit` methods with `_fit_context`. `ClusterOverSampler`'s
  `fit_resample` inherits it from the base class once its override is gone.
- Swap the mixin order of `SOM` and validate with `validate_data` in `SOM` and `DensityDistributor`.
- Validate `GeometricSMOTE` input as numeric when `categorical_features` is `None`.
- Remove the private imports, letting `ClusterOverSampler` rely on the base class's `fit_resample`.
- Run both libraries' estimator checks in the test suite with an explicit map of expected failures and their reasons.

## Capabilities

### New Capabilities

- `estimator-compliance`: conformance of every public estimator to the scikit-learn and imbalanced-learn estimator
  contracts, proven by their checks in the test suite.

### Modified Capabilities

## Impact

- Every estimator module. Invalid parameters that used to pass now raise `InvalidParameterError` at `fit`.
- New test module running the checks. The constitution's Project Profile names scikit-learn and imbalanced-learn as the
  ecosystem contract.
