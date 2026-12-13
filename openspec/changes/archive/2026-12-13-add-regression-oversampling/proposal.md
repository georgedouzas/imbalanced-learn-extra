## Why

Imbalance also affects regression. Rare target values, such as extreme rainfall, high claim amounts, or rare
molecular properties, are underrepresented and poorly predicted. Geometric SMOTE for regression (Camacho, Douzas,
Bacao, Expert Systems with Applications 193, 116387, 2022, doi:10.1016/j.eswa.2021.116387) outperformed random
undersampling, random oversampling, and SMOTER on 18 benchmark datasets, ranking first on the F1 measure for regression
with every learner. Yet every oversampler of the library, and of imbalanced-learn, accepts class labels only:
imbalanced-learn rejects a continuous target. `smogn` and `ImbalancedLearningRegression` implement SMOTER and SMOGN as
separate tools, outside the scikit-learn and imbalanced-learn interfaces.

Regression oversampling does not need a new algorithm per oversampler. Cutting the target into rare and normal bins by
a relevance function, as the paper and SMOTER do, turns the bins into classes any oversampler can balance, and the
synthetic samples then only need a continuous target. One meta-estimator can therefore convert every oversampler, of
any data type, into a regression oversampler, while the classification samplers stay as they are.

## What Changes

- Add the `regression` task package with `RegressionOverSampler(oversampler)`, a meta-estimator that converts any
  imbalanced-learn oversampler, such as `GeometricSMOTE`, `SMOTE`, `ADASYN`, `RandomOverSampler`, `KMeansSMOTE`, or
  `TextOverSampler`, into a regression oversampler. It works on any data type, so it is exposed from
  `imblearn_extra.regression` directly.
- For a continuous target, it computes the relevance of each target value, cuts the target into bins, a normal bin and
  a rare bin for each extreme, resamples the bins as classes with a clone of the oversampler, and gives each synthetic
  sample a continuous target. Class labels are passed to the oversampler unchanged.
- The relevance function is the automatic method of Ribeiro (2011) used in the paper: relevance 0 at the median and 1
  at and beyond the adjacent values of the box plot, interpolated with a piecewise cubic Hermite function, for the
  extremes chosen with `extremes` (`'both'`, `'upper'`, or `'lower'`). As in the UBL R package, a
  side is extreme only when it has values beyond its adjacent value. Users can pass their own relevance function.
  Samples with relevance at least `relevance_threshold`, 0.8 by default as in the paper, are rare.
- When the fitted oversampler records the two samples each synthetic sample was generated from, in `parents_` and
  `parent_distances_`, the target is the average of their targets weighted by inverse distance, the rule of the paper
  and of SMOTER. Otherwise it is predicted by `regressor`, any scikit-learn regressor fitted on the real samples of
  the bin and clipped to its range, by default `KNeighborsRegressor(n_neighbors=2, weights='distance')`.
- `GeometricSMOTE` records `parents_` and `parent_distances_`, so `RegressionOverSampler(GeometricSMOTE())` is Geometric
  SMOTE for regression as the paper describes it.
- For a continuous target, `sampling_strategy` keeps imbalanced-learn's meaning with the normal bin as the majority:
  `None`, the default, and `'auto'` bring every rare bin to the size of the normal bin, a float sets the size of each
  rare bin as a fraction of it, and a dict sets the size per bin. For class labels, `None` keeps the oversampler's own
  sampling strategy, as in `ClusterOverSampler`.

## Capabilities

### New Capabilities

- `regression-oversampling`: oversampling of rare target regions of a regression problem by any oversampler through
  `RegressionOverSampler`.

### Modified Capabilities

- `geometric-smote`: `GeometricSMOTE` records the two samples and distances each synthetic sample comes from.

## Impact

- New task package `src/imblearn_extra/regression/` with its tests under `tests/regression/`. Depends on
  `split-package-by-task` for the layout.
- `GeometricSMOTE` gains the fitted attributes `parents_` and `parent_distances_`. Its output is unchanged.
- No new runtime dependency: the cubic Hermite step of the relevance is computed with NumPy.
