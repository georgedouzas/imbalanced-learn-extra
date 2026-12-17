# Spec Delta

## ADDED Requirements

### Requirement: No training data on the fitted sampler

After `fit_resample`, `TextOverSampler` SHALL hold its parameters and its documented learned attributes only, and SHALL
NOT keep the texts, labels, or embeddings it was given as attributes of its own.

#### Scenario: Attributes after resampling

- **WHEN** `fit_resample(texts, labels)` completes
- **THEN** no attribute of the sampler that starts with an underscore was added by the call

### Requirement: Round size of refining generators

When a generator that receives feedback has a public `round_size(n_samples)`, the sampler SHALL ask it in each round for
the number of texts that method returns, and otherwise for the number still missing.

#### Scenario: Custom refining generator sets its round size

- **WHEN** a fake generator with `refine` and a `round_size` that returns 2 runs with a `validation_size` and 6 texts
  missing
- **THEN** it is asked for 2 texts in the first round
