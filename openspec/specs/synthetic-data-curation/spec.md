# synthetic-data-curation Specification

## Purpose

Keep only the synthetic samples of any oversampler that an estimator trained on the real data learns confidently and consistently.

## Requirements

### Requirement: Training-dynamics filtering of synthetic samples

`CuratedOverSampler` SHALL fit its `estimator` on the original samples only, compute for each synthetic sample the mean
predicted probability of its assigned class across the estimator checkpoints and the aleatoric uncertainty, the mean of
p(1 − p) across checkpoints, and SHALL keep a synthetic sample only when its confidence is at least
`confidence_threshold` and its uncertainty is at most `uncertainty_threshold`.

#### Scenario: Mislabeled synthetic samples are discarded

- **WHEN** the wrapped oversampler generates minority samples deep inside the majority region
- **THEN** those samples fall below the confidence threshold and are absent from the output

#### Scenario: Original samples are never removed

- **WHEN** `fit_resample` runs
- **THEN** every original sample is present in the output unchanged

### Requirement: Refilling to the sampling strategy

`CuratedOverSampler` SHALL repeat generation and filtering until each class reaches the number of samples its sampling
strategy asks for or `max_rounds` rounds have run, and SHALL warn with the reached counts when the limit stops it.

#### Scenario: Round limit reached

- **WHEN** fewer samples pass the filter than the strategy asks for after `max_rounds` rounds
- **THEN** the sampler returns the samples that passed and emits a warning naming each class and its count

### Requirement: Inspectable curation

`CuratedOverSampler` SHALL expose every candidate, its confidence and uncertainty, and whether it was kept, as learned
attributes.

#### Scenario: Scores are available after resampling

- **WHEN** `fit_resample` completes
- **THEN** `candidates_`, `confidence_`, `uncertainty_`, and `kept_mask_` hold one entry per candidate sample
