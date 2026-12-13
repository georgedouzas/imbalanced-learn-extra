## Context

`_relevance.py` has a private `box_plot_relevance(y, extremes)` that computes the control points and the relevance in
one call. `RegressionOverSampler._relevance` calls it on the target it receives, or calls a user `relevance` callable.
The benchmark of `add-regression-oversampling` defined a private `FixedRelevance` class with the control points of the
full target to get through cross-validation.

## Goals / Non-Goals

**Goals:**

- Let users fix the relevance on the whole target in one line, in the scikit-learn style of the library.
- Keep every 0.5.0 use of `relevance` and `extremes` working.

**Non-Goals:**

- Other relevance methods, such as user-given control points. They can be added as estimators later.
- Passing the whole target to the sampler through metadata routing.

## Decisions

- **An estimator with `fit` and `transform`, like `LabelEncoder`.** `fit(y)` sets `median_`, `lower_`, and `upper_`,
  the adjacent values of the extremes in use, with `None` for a side that is not extreme. `transform(y)` applies them.
  A class with a constructor that takes `y` and `__call__`, as the benchmark had, breaks the library's rule that
  components are scikit-learn estimators with parameters, `fit`, and fitted attributes.
- **A fixed relevance is a `FrozenEstimator`.** Cross-validation clones the sampler, and `clone` drops the fit of every
  estimator parameter, so a plain fitted `BoxPlotRelevance` reaches each fold unfitted; this was checked with
  scikit-learn 1.9.1. `sklearn.frozen.FrozenEstimator`, available since scikit-learn 1.6, the library's minimum,
  survives cloning and reports itself fitted. So the sampler clones every relevance estimator, fits the clone on the
  target it receives only when `check_is_fitted` says it is unfitted, and transforms. A frozen one keeps its control
  points; a plain one, fitted or not, is refitted on each fold.
- **No `__sklearn_clone__` override on `BoxPlotRelevance`.** Keeping the fit through cloning would make the class behave
  unlike every other scikit-learn estimator, for example in a grid search over `extremes`.
- **The UBL rule moves to `fit`.** A side is extreme only when the fitted target has values beyond its adjacent value,
  so a fold transformed with the whole-target control points gets the same relevance for the same value.
- **`extremes` stays on the sampler.** It only configures the default. Removing it would break 0.5.0 code a day after
  the release.
- **The "No target value is rare" error stays.** With fixed control points, a training fold lacks rare values only when
  every rare value fell in the test fold, and resampling nothing would hide that.

## Risks / Trade-offs

- [Fitting on the whole target leaks the target's quantiles into the training folds] → Only three quantiles and two
  adjacent values leak, which is what the paper's protocol does. The user guide states it.
