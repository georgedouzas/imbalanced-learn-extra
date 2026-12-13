## ADDED Requirements

### Requirement: Recorded parents

`GeometricSMOTE` SHALL expose, after `fit_resample`, `parents_`, the indices in the input of the seed and of the
second instance of every synthetic sample, in output order, and `parent_distances_`, their distances to the sample in
the space where it was generated. Its output SHALL be unchanged.

#### Scenario: Parents of the synthetic samples

- **WHEN** `GeometricSMOTE(random_state=0).fit_resample(X, y)` runs
- **THEN** `parents_` has one row of two input indices per synthetic sample, each seed is of the sample's class, and
  the output equals the output before the change
