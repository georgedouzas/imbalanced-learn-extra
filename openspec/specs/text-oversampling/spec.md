# text-oversampling Specification

## Purpose

Oversample texts with a pluggable generator, keeping only the new texts that pass filters on their embeddings.

## Requirements

### Requirement: Text input and output

`TextOverSampler` SHALL accept `X` as a one-dimensional sequence of strings and `y` as class labels, and SHALL return
the original texts and labels followed by the accepted synthetic texts and their labels.

#### Scenario: Minority class is brought to the strategy

- **WHEN** `fit_resample(texts, labels)` runs with `sampling_strategy='auto'` and a generator that writes valid texts
- **THEN** every class has as many texts as the majority class, and the original texts come first, unchanged

### Requirement: Pluggable generator

The sampler SHALL obtain candidates only by calling `sample` on clones of `generator`, seeded from the sampler's
`random_state` when their own is `None`, and SHALL raise `InvalidParameterError` naming the missing methods when
`generator` has no `fit` or no `sample`. For a generator whose `sample` takes no `y`, the sampler SHALL fit one clone
per class to oversample on the real texts and labels of its class and call `sample(n_samples)`.

#### Scenario: A custom generator is used

- **WHEN** the sampler runs with a generator object that returns fixed texts
- **THEN** the returned texts are filtered and appended, and the fitted clones are exposed in `generators_` by class

### Requirement: Prompt generator

`PromptGenerator` SHALL build each prompt from `template`, the classes of the labels it was fitted on, and
`n_seed_examples` of the real texts it was fitted on, drawn with its `random_state`, and SHALL obtain texts only
through the `llm` callable the caller passes.

#### Scenario: Seed texts come from the target class

- **WHEN** the sampler runs with a `PromptGenerator` and a recording fake LLM
- **THEN** every recorded prompt holds only texts of the class it asks for

### Requirement: Filtering of generated texts

The sampler SHALL fit clones of the filters, one set per class to oversample, on the embeddings of the real texts and a
target marking the texts of the class, SHALL accept a candidate only when `predict` of every filter returns 1 for it,
and SHALL pass each accepted embedding to `partial_fit` of the filters that have it. An empty `filters` list SHALL
accept every candidate.

#### Scenario: Off-label texts are rejected

- **WHEN** the filters include `FidelityFilter` and the generator returns a text the proxy classifier assigns to
  another class
- **THEN** the text is rejected with `'FidelityFilter'` as its reason

#### Scenario: Off-label texts are kept by default

- **WHEN** the filters are left to their default and the generator returns a new text the proxy classifier would
  assign to another class
- **THEN** the text is accepted

### Requirement: Default novelty filter

The default `NoveltyFilter` SHALL reject a candidate whose maximum cosine similarity to the real texts and to the
accepted texts reaches the duplicate threshold.

#### Scenario: Copies of real texts are rejected

- **WHEN** the generator returns a real text verbatim
- **THEN** the text is rejected and recorded in `history_` with `'NoveltyFilter'` as its reason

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

### Requirement: Held-out validation split

When `validation_size` is set, `TextOverSampler` SHALL split the real texts of each minority class, with
`random_state`, into texts the generator is fitted on and validation texts that never reach the generator.

#### Scenario: Validation texts never reach the model

- **WHEN** the sampler runs with `validation_size=0.3`, a `PromptGenerator`, and a recording fake LLM
- **THEN** no recorded prompt contains a validation text

### Requirement: Feedback to refining generators

After each round, when the generator has a public `refine(feedback)` method, as `PromptGenerator` has, the sampler SHALL
call `refine` of the fitted generator of each class with the feedback of that class. The feedback SHALL hold the recall
of the class on its held-out texts by the proxy classifier retrained on the real and accepted texts, the held-out texts
it missed, the rejected candidates with the filter that rejected each, and the acceptance and diversity of the round.

#### Scenario: Rejections reach the generator

- **WHEN** a refining fake generator writes a real text verbatim in the first round
- **THEN** the feedback of that round lists the text with the novelty filter as its reason

#### Scenario: Generators without refine get no feedback

- **WHEN** the generator has no `refine` method, as a custom generator
- **THEN** the sampler runs without building the validation loss

### Requirement: Conditional generator

For a conditional generator, whose `sample` takes `y`, the sampler SHALL fit one clone on the real texts and labels of
every class and call `sample(n_samples, y=label)` for each class to oversample.

#### Scenario: A conditional generator sees every class

- **WHEN** the sampler runs with a generator whose `sample` takes `y`
- **THEN** one clone is fitted on the texts of every class, and it is asked for the texts of each class to oversample
  with that class as `y`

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
