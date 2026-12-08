## ADDED Requirements

### Requirement: Text input and output

`LLMTextOverSampler` SHALL accept `X` as a one-dimensional sequence of strings and `y` as class labels, and SHALL return
the original texts and labels followed by the accepted synthetic texts and their labels.

#### Scenario: Minority class is brought to the strategy

- **WHEN** `fit_resample(texts, labels)` runs with `sampling_strategy='auto'` and a generator that writes valid texts
- **THEN** every class has as many texts as the majority class, and the original texts come first, unchanged

### Requirement: Held-out validation split

The sampler SHALL split the real texts of each minority class, with `random_state`, into seed texts the generator may
see and validation texts that never appear in a prompt.

#### Scenario: Validation texts never reach the model

- **WHEN** the sampler runs with a recording fake generator
- **THEN** no recorded prompt contains a validation text

### Requirement: Filtering of generated texts

The sampler SHALL accept a generated text only when the proxy classifier assigns it the target class with probability
at least `fidelity_threshold`, its maximum cosine similarity to the real texts and to the accepted texts is below
`duplicate_threshold`, and its distance to the real texts of the class is within the `support_quantile` of their
within-class distances.

#### Scenario: Copies of real texts are rejected

- **WHEN** the generator returns a seed text verbatim
- **THEN** the text is rejected by the novelty filter and recorded in `history_` with that reason

#### Scenario: Off-label texts are rejected

- **WHEN** the generator returns a text the proxy classifier assigns to another class
- **THEN** the text is rejected by the fidelity filter

### Requirement: Prompt optimization against the real data

When a `prompt_optimizer` is given, the sampler SHALL run at most `n_iterations` optimization steps, SHALL score each
prompt by the minority recall on the validation split of the proxy classifier retrained on real and accepted texts,
and SHALL generate the final samples with the prompt that scored best, exposing every prompt and score in `history_`
and the chosen prompts in `prompts_`.

#### Scenario: Best prompt is kept, not the last one

- **WHEN** the score of the last optimization step is lower than the score of an earlier step
- **THEN** `prompts_` holds the earlier prompt

### Requirement: Credential-free library boundary

The sampler SHALL reach a model only through the `generator` and `embedder` callables the caller passes, and SHALL NOT
read a credential, choose a model, or import an LLM client itself.

#### Scenario: Default install has no LLM dependency

- **WHEN** the package is installed without extras
- **THEN** `LLMTextOverSampler` imports and runs with caller-supplied callables
