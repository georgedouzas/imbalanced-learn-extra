# Spec Delta

## MODIFIED Requirements

### Requirement: Per-class generative sampling

`GenerativeOverSampler` SHALL fit a clone of its `generator` on the samples of each class the strategy oversamples and
SHALL append the number of samples the strategy asks for, drawn from that clone.

#### Scenario: Generator protocol

- **WHEN** the generator is any object with `fit(X)` and `sample(n_samples)`
- **THEN** `fit_resample` returns the original samples followed by the generated ones with their class labels

#### Scenario: Missing protocol

- **WHEN** the generator lacks `fit` or `sample`
- **THEN** `InvalidParameterError` is raised, naming `generator` and the methods it must have

#### Scenario: Conditional generator

- **WHEN** the generator's `sample` takes a `y` argument
- **THEN** the sampler fits it once with `fit(X, y)` and draws the rows of each oversampled class with `sample(n, y)`
