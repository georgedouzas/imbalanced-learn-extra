## ADDED Requirements

### Requirement: Held-out validation split

When `validation_size` is set, `TextOverSampler` SHALL split the real texts of each minority class, with
`random_state`, into texts the generator is fitted on and validation texts that never reach the generator.

#### Scenario: Validation texts never reach the model

- **WHEN** the sampler runs with `validation_size=0.3`, a `PromptGenerator`, and a recording fake LLM
- **THEN** no recorded prompt contains a validation text

### Requirement: Feedback to refining generators

After each round, when the generator has a private `_refine` method, the sampler SHALL call the fitted generator of each class
with a feedback report of that class holding the minority recall on the validation split of the proxy classifier retrained on real and accepted texts,
the misclassified validation texts, the rejected candidates with the filter that rejected each, and the acceptance and
diversity statistics of the round.

#### Scenario: Rejections reach the generator

- **WHEN** a refining fake generator writes a real text verbatim in the first round
- **THEN** the feedback of that round lists the text with the novelty filter as its reason

#### Scenario: Generators without _refine get no feedback

- **WHEN** the generator has no `_refine` method, as a custom generator
- **THEN** the sampler runs without building the validation loss
