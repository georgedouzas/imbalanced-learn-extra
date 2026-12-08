## ADDED Requirements

### Requirement: Relevance-based rare region detection

`GeometricSMOTERegressor` SHALL compute a relevance in [0, 1] for every target value, from `relevance` control points
or by default from the box plot of the target, and SHALL treat samples with relevance at least `relevance_threshold`
as rare.

#### Scenario: Default relevance marks the tails

- **WHEN** the target has a long right tail and the default relevance is used
- **THEN** the samples in the tail beyond the upper whisker are rare

### Requirement: Geometric generation with target interpolation

For each synthetic sample the sampler SHALL pick a rare seed and a rare neighbor, generate the features in the
geometric region of Geometric SMOTE with `truncation_factor` and `deformation_factor`, and set the target to the
distance-weighted mean of the seed and neighbor targets.

#### Scenario: Synthetic targets stay between their parents

- **WHEN** `fit_resample(X, y)` runs on a continuous target
- **THEN** every synthetic target lies between the targets of its seed and its neighbor

### Requirement: Shared geometry with classification

`GeometricSMOTE` and `GeometricSMOTERegressor` SHALL generate features with the same private geometric routine, and the
output of `GeometricSMOTE` SHALL be unchanged for a fixed `random_state`.

#### Scenario: Classification output unchanged

- **WHEN** `GeometricSMOTE(random_state=0)` resamples a dataset after the refactor
- **THEN** the output equals the output before the refactor
