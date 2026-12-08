## ADDED Requirements

### Requirement: The wrapper owns the sampling strategy

`ClusterOverSampler` SHALL accept a `sampling_strategy` parameter with the values imbalanced-learn accepts and SHALL use
it instead of the strategy of its inner oversampler.

#### Scenario: Grid search over the strategy

- **WHEN** `GridSearchCV` searches `sampling_strategy` of a pipeline step holding `ClusterOverSampler`
- **THEN** each candidate strategy is applied

#### Scenario: Conflicting inner strategy

- **WHEN** the inner oversampler has `sampling_strategy=0.5` and the wrapper has `'auto'`
- **THEN** the wrapper's strategy is used and a warning says the inner one is ignored
