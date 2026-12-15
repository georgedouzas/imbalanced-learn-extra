# regression-oversampling Specification

## Purpose

Oversample rare target values in regression by wrapping any classification oversampler and giving continuous targets to the synthetic samples.

## Requirements

### Requirement: Regression meta-estimator

`RegressionOverSampler(oversampler)`, exposed from `imblearn_extra.regression`, SHALL resample a continuous target with
a clone of any imbalanced-learn oversampler of any data type, returning the original samples followed by the synthetic
samples and their continuous targets, SHALL work in an imbalanced-learn `Pipeline` with a regressor, and SHALL pass
class labels to the oversampler unchanged, setting `sampling_strategy` on its clone only when it is not `None`.

#### Scenario: Any imbalanced-learn oversampler

- **WHEN** `RegressionOverSampler` wraps `SMOTE()`, `ADASYN()`, or `RandomOverSampler()` and resamples a continuous
  target
- **THEN** each returns the original samples followed by synthetic samples with continuous targets in their bins

#### Scenario: Class labels pass through

- **WHEN** `RegressionOverSampler(SMOTE(random_state=0)).fit_resample(X, y)` runs on class labels
- **THEN** it returns the output of `SMOTE(random_state=0).fit_resample(X, y)`

### Requirement: Continuous targets

The wrapper SHALL treat a one-dimensional target of float dtype with more than two distinct values as continuous, even
when its values are whole numbers, and any other target as class labels.

#### Scenario: Whole-number float target

- **WHEN** the target has float dtype, whole-number values, and more than two distinct values
- **THEN** it is resampled as a continuous target

#### Scenario: Two float values

- **WHEN** the target has float dtype and two distinct values
- **THEN** it is passed to the oversampler as class labels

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

### Requirement: Sampling strategy of continuous targets

For a continuous target, `sampling_strategy` SHALL keep imbalanced-learn's meaning with the normal bin as the majority
class: `None`, the default, and `'auto'` bring every rare bin to the size of the normal bin, a float sets the size of
each rare bin as a fraction of it, and a dict sets the size per bin. `sampling_strategy_` SHALL be keyed by bin.

#### Scenario: Rare bins are brought to the normal size

- **WHEN** `fit_resample` runs with the default `sampling_strategy` on a continuous target
- **THEN** every rare bin has as many samples as the normal bin

#### Scenario: A fraction of the normal bin

- **WHEN** `fit_resample` runs with `sampling_strategy=0.5` on a continuous target
- **THEN** every rare bin has half as many samples as the normal bin

### Requirement: Targets from known parents

When the fitted oversampler exposes `parents_` and `parent_distances_` for its synthetic samples, the wrapper SHALL set
each target to `(d_2 * y_1 + d_1 * y_2) / (d_1 + d_2)`, where `y_1` and `y_2` are the targets of the two parents and
`d_1` and `d_2` their distances to the synthetic sample.

#### Scenario: Geometric SMOTE for regression

- **WHEN** `RegressionOverSampler(GeometricSMOTE())` resamples a continuous target
- **THEN** every synthetic target lies between the targets of its two parents, closer to the target of the closer one

### Requirement: Targets by a regressor

When the oversampler records no parents, the target of a synthetic sample SHALL be predicted by a clone of `regressor`
fitted on the real samples of its bin and clipped to the bin's range. The default SHALL be
`KNeighborsRegressor(n_neighbors=2, weights='distance')`, and a synthetic sample at distance zero from a real sample
SHALL get that sample's target.

#### Scenario: Synthetic targets stay in their bin

- **WHEN** `RegressionOverSampler(SMOTE())` resamples a continuous target
- **THEN** every synthetic target lies within the target range of its bin

#### Scenario: Duplicates keep their targets

- **WHEN** `RegressionOverSampler(RandomOverSampler())` resamples a continuous target
- **THEN** every duplicate has the exact target of its original

#### Scenario: A custom regressor

- **WHEN** the wrapper resamples a continuous target with `regressor=LinearRegression()`
- **THEN** the synthetic targets are the clipped predictions of a linear regression fitted on the real samples of each
  bin

### Requirement: Any data type

The wrapper SHALL pass the input to the oversampler without converting it, so an oversampler of any data type can be
wrapped.

#### Scenario: Text regression oversampling

- **WHEN** `RegressionOverSampler` wraps a `TextOverSampler` with a fake LLM, with a regressor pipeline that embeds the
  texts, and resamples texts with a continuous target
- **THEN** it returns the original texts followed by generated texts with targets in their bins

### Requirement: Estimator compliance

`RegressionOverSampler` SHALL pass the scikit-learn and imbalanced-learn estimator checks.

#### Scenario: Checks pass

- **WHEN** the estimator checks run on `RegressionOverSampler(SMOTE())`
- **THEN** they pass, with only the expected failures listed with their reasons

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
