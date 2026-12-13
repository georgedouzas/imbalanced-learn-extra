## ADDED Requirements

### Requirement: Oversampling without a clusterer

`ClusterOverSampler(oversampler, clusterer=None)` SHALL treat all samples as one cluster, and SHALL return the original
samples followed by as many synthetic samples per class, in the same class order, as the oversampler alone. The
synthetic samples SHALL be drawn with the seed of each cluster job, so they need not equal those of the oversampler.

#### Scenario: Same counts and order as the oversampler

- **WHEN** `SMOTE(random_state=5)` and `ClusterOverSampler(SMOTE(random_state=5), clusterer=None)` resample the same
  multi-class data
- **THEN** both return the original samples first and identical resampled targets
