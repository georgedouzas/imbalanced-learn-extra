## ADDED Requirements

### Requirement: Synthetic values stay within the data

When `restrict_to_data` is `True`, the default, every continuous feature of a synthetic sample of `GeometricSMOTE`
SHALL equal the value its two parents share, when they share one, and SHALL lie within the range of the feature in the
data passed to `fit_resample`. `parent_distances_` SHALL be measured from the returned sample. When `restrict_to_data`
is `False`, the samples SHALL follow the hypersphere geometry unchanged.

#### Scenario: A value the parents share

- **WHEN** a continuous feature has the same value in the center and the surface point of a synthetic sample
- **THEN** the synthetic sample has that value

#### Scenario: Within the range of the data

- **WHEN** `GeometricSMOTE()` resamples data
- **THEN** every continuous value of every synthetic sample lies between the minimum and the maximum of its feature in
  the data

#### Scenario: The geometry of the paper

- **WHEN** `GeometricSMOTE(restrict_to_data=False, random_state=0)` resamples data
- **THEN** it returns the samples of `GeometricSMOTE(random_state=0)` in version 0.5.0
