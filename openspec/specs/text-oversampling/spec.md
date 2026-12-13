# text-oversampling Specification

## Purpose

TBD - created by archiving change add-text-oversampling. Update Purpose after archive.

## Requirements

### Requirement: Text input and output

`TextOverSampler` SHALL accept `X` as a one-dimensional sequence of strings and `y` as class labels, and SHALL return
the original texts and labels followed by the accepted synthetic texts and their labels.

#### Scenario: Minority class is brought to the strategy

- **WHEN** `fit_resample(texts, labels)` runs with `sampling_strategy='auto'` and a generator that writes valid texts
- **THEN** every class has as many texts as the majority class, and the original texts come first, unchanged

### Requirement: Pluggable generator

The sampler SHALL obtain candidates only by calling `generate(target_class, n_samples)` on a clone of `generator`
fitted on the real texts and labels, seeded from the sampler's `random_state` when its own is `None`, and SHALL raise
`InvalidParameterError` naming the missing methods when `generator` has no `fit` or no `generate`.

#### Scenario: A custom generator is used

- **WHEN** the sampler runs with a generator object that returns fixed texts
- **THEN** the returned texts are filtered and appended, and the fitted clone is exposed as `generator_`

### Requirement: Prompt generator

`PromptGenerator` SHALL build each prompt from `template` and `n_seed_examples` real texts of the target class drawn
with its `random_state`, and SHALL obtain texts only through the `llm` callable the caller passes.

#### Scenario: Seed texts come from the target class

- **WHEN** the sampler runs with a `PromptGenerator` and a recording fake LLM
- **THEN** every recorded prompt holds only texts of the class it asks for

### Requirement: Filtering of generated texts

With the default filters, the sampler SHALL accept a candidate only when its maximum cosine similarity to the real
texts and to the accepted texts is below the duplicate threshold. With `FidelityFilter` among the filters, it SHALL
accept a candidate only when the proxy classifier assigns it the target class with probability at least the fidelity
threshold, and with `SupportFilter`, only when its distance to the real texts of the class is within the support
quantile of their within-class distances. An empty `filters` list SHALL accept every candidate.

#### Scenario: Copies of real texts are rejected

- **WHEN** the generator returns a real text verbatim
- **THEN** the text is rejected by the novelty filter and recorded in `history_` with that reason

#### Scenario: Off-label texts are rejected

- **WHEN** the filters include `FidelityFilter` and the generator returns a text the proxy classifier assigns to
  another class
- **THEN** the text is rejected by the fidelity filter

#### Scenario: Off-label texts are kept by default

- **WHEN** the filters are left to their default and the generator returns a new text the proxy classifier would
  assign to another class
- **THEN** the text is accepted

### Requirement: Refill rounds

The sampler SHALL ask the generator, in each round, for the number of texts still missing per class, SHALL stop after
`max_rounds` rounds, and SHALL then warn with the number of texts obtained per class when the strategy is not met.

#### Scenario: Rounds run out

- **WHEN** the generator writes only rejected texts and `max_rounds=3`
- **THEN** the generator is called three times per class and a warning reports the obtained counts

### Requirement: Credential-free library boundary

The sampler and its generators SHALL reach a model only through the `llm` and `embedder` callables the caller passes,
and SHALL NOT read a credential, choose a model, or import an LLM client themselves.

#### Scenario: Default install has no LLM dependency

- **WHEN** the package is installed without extras
- **THEN** `TextOverSampler` with a `PromptGenerator` imports and runs with caller-supplied callables
