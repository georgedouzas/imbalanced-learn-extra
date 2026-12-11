## ADDED Requirements

### Requirement: The wrapper exposes the sampling strategy

`ClusterOverSampler` SHALL accept a `sampling_strategy` parameter with the values imbalanced-learn accepts and `None`.
With `None` it SHALL use the strategy of its inner oversampler, and with any other value it SHALL use that value
instead.

#### Scenario: Grid search over the strategy

- **WHEN** `GridSearchCV` searches `sampling_strategy` of a pipeline step holding `ClusterOverSampler`
- **THEN** each candidate strategy is applied

#### Scenario: Inner strategy by default

- **WHEN** the inner oversampler has `sampling_strategy=0.5` and the wrapper has `None`
- **THEN** the inner oversampler's strategy is used

#### Scenario: Wrapper strategy overrides

- **WHEN** the inner oversampler has `sampling_strategy=0.5` and the wrapper has `'auto'`
- **THEN** the wrapper's strategy is used
