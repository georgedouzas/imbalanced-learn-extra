## MODIFIED Requirements

### Requirement: Pluggable generator

The sampler SHALL obtain candidates only by calling `sample` on clones of `generator`, seeded from the sampler's
`random_state` when their own is `None`, and SHALL raise `InvalidParameterError` naming the missing methods when
`generator` has no `fit` or no `sample`. For a generator whose `sample` takes no `y`, the sampler SHALL fit one clone
per class to oversample on the real texts and labels of its class and call `sample(n_samples)`.

#### Scenario: A custom generator is used

- **WHEN** the sampler runs with a generator object that returns fixed texts
- **THEN** the returned texts are filtered and appended, and the fitted clones are exposed in `generators_` by class

## ADDED Requirements

### Requirement: Conditional generator

For a conditional generator, whose `sample` takes `y`, the sampler SHALL fit one clone on the real texts and labels of
every class and call `sample(n_samples, y=label)` for each class to oversample.

#### Scenario: A conditional generator sees every class

- **WHEN** the sampler runs with a generator whose `sample` takes `y`
- **THEN** one clone is fitted on the texts of every class, and it is asked for the texts of each class to oversample
  with that class as `y`
