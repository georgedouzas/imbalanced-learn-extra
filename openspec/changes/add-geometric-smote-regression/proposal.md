## Why

Imbalance also affects regression. Rare target values, such as extreme rainfall, high claim amounts, or rare
molecular properties, are underrepresented and poorly predicted. Geometric SMOTE for regression (Camacho, Douzas,
Bacao, Expert Systems with Applications 193, 116387, 2022, doi:10.1016/j.eswa.2021.116387) outperformed SMOTER and
SMOGN on benchmark datasets. The library ships Geometric SMOTE for classification only, and imbalanced-learn has no
regression sampler. `smogn` and `ImbalancedLearningRegression` implement SMOTER and SMOGN but not Geometric SMOTE for
regression, so this method is missing from the Python ecosystem.

## What Changes

- Add `GeometricSMOTERegressor`, a sampler for continuous targets that uses a relevance function over the target to
  find rare samples, generates features with the geometric region of Geometric SMOTE, and interpolates the target.
- Add the relevance function, a piecewise cubic Hermite interpolation over control points derived from the target
  box plot, as in SMOGN, with a user-supplied option.
- Share the geometric sample generation with `GeometricSMOTE`, so the geometry lives in one place.

## Capabilities

### New Capabilities

- `imbalanced-regression-oversampling`: oversampling of rare target regions of a regression problem with geometric
  sample generation and target interpolation.

### Modified Capabilities

## Impact

- New module in `src/imblearn_extra/tabular/gsmote/`, re-exported from `imblearn_extra.tabular.gsmote`, and a refactor
  that moves the geometric generation of `GeometricSMOTE` into a private module both classes use. The behavior of
  `GeometricSMOTE` stays the same, which its tests confirm.
- The sampler bypasses imbalanced-learn's target check, which rejects continuous targets, and keeps the `fit_resample`
  contract so it works in an imbalanced-learn `Pipeline`.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
