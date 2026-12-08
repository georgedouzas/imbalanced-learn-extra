## ADDED Requirements

### Requirement: Per-class generative sampling

`GenerativeOverSampler` SHALL fit a clone of its `generator` on the samples of each class the strategy oversamples and
SHALL append the number of samples the strategy asks for, drawn from that clone.

#### Scenario: Generator protocol

- **WHEN** the generator is any object with `fit(X)` and `sample(n_samples)`
- **THEN** `fit_resample` returns the original samples followed by the generated ones with their class labels

#### Scenario: Missing protocol

- **WHEN** the generator lacks `fit` or `sample`
- **THEN** a named error says which method is missing

### Requirement: Overlap class

When `overlap_class=True`, the sampler SHALL label as overlap every sample whose `k_neighbors` nearest neighbors are
mostly of another class, SHALL fit the generator of each oversampled class on its samples outside the overlap, and
SHALL return no sample of the overlap label.

#### Scenario: Overlap samples are not generated

- **WHEN** two classes overlap in part of the space and `overlap_class=True`
- **THEN** the synthetic samples of the minority class come from its non-overlapping region

### Requirement: Memorization check

The sampler SHALL reject a synthetic sample whose distance to the closest real sample is below
`min_distance_quantile` of the distances between real samples of its class, and SHALL report the rejected count in
`n_rejected_`.

#### Scenario: Copied rows are rejected

- **WHEN** the generator returns a copy of a real sample
- **THEN** that sample is absent from the output and counted in `n_rejected_`
