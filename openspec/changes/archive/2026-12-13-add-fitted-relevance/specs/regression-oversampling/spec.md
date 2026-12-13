## MODIFIED Requirements

### Requirement: Relevance-based rare bins

For a continuous target, the wrapper SHALL compute a relevance in [0, 1] for every target value, with the `relevance`
estimator or callable given, or by default with `BoxPlotRelevance(extremes)` fitted on the target it receives, SHALL
mark as rare the samples with relevance at least `relevance_threshold`, 0.8 by default, SHALL put the rare samples of
each extreme in their own bin, and SHALL expose `relevance_` and `bins_`.

#### Scenario: Default relevance marks the tails

- **WHEN** the default relevance is used with `extremes='both'`
- **THEN** the median has relevance 0, the adjacent values of the box plot and beyond have relevance 1, and the samples
  beyond the lower and the upper adjacent values form two rare bins

#### Scenario: One extreme

- **WHEN** the default relevance is used with `extremes='upper'`
- **THEN** every value below the median has relevance 0 and only the upper tail forms a rare bin

#### Scenario: A side without outliers

- **WHEN** the default relevance is used and no target value lies beyond the upper adjacent value
- **THEN** every value above the median has relevance 0

#### Scenario: No rare samples

- **WHEN** no target value reaches `relevance_threshold`
- **THEN** a `ValueError` asks for a lower threshold

## ADDED Requirements

### Requirement: Box-plot relevance estimator

`BoxPlotRelevance(extremes='both')`, exposed from `imblearn_extra.regression`, SHALL learn the median and the adjacent
values of Ribeiro's box-plot method with `fit(y)`, as `median_`, `lower_`, and `upper_`, with `None` for a side that is
not extreme, and SHALL return the relevance of any target values with those control points with `transform(y)`.

#### Scenario: Same relevance as the default

- **WHEN** `BoxPlotRelevance(extremes).fit_transform(y)` runs
- **THEN** it returns the relevance the sampler computes by default for `y` and `extremes`

#### Scenario: New values use the fitted control points

- **WHEN** a `BoxPlotRelevance` fitted on the whole target transforms a subset without outliers
- **THEN** each value gets the relevance it has in the whole target

### Requirement: Fitted relevance

The wrapper SHALL clone a relevance estimator and fit the clone on the target it receives when the clone is unfitted,
so a relevance estimator wrapped in scikit-learn's `FrozenEstimator` keeps the control points it was fitted with.

#### Scenario: Cross-validation with a fixed relevance

- **WHEN** `cross_val_score` runs a `Pipeline` of `RegressionOverSampler(SMOTE(), relevance=FrozenEstimator(BoxPlotRelevance().fit(y)))`
  and a regressor, on a target where a training fold has no values beyond its own adjacent values
- **THEN** every fold is resampled with the rare values of the whole target and no error is raised

#### Scenario: Unfitted relevance estimator

- **WHEN** `relevance=BoxPlotRelevance(extremes='upper')` is unfitted
- **THEN** the sampler resamples as with `relevance=None, extremes='upper'` and leaves the given estimator unfitted
