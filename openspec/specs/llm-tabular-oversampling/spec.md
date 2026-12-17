# llm-tabular-oversampling Specification

## Purpose

Oversample tables by asking a caller-supplied LLM for new rows, written and read back as CSV, as in EPIC.

## Requirements

### Requirement: EPIC prompt construction

`LLMTabularOverSampler` SHALL build each prompt from `n_sets` sets, each holding the CSV header, with the class as the
first column, followed by `n_examples_per_class` rows of every class grouped by class, with no row twice in a prompt,
and SHALL end the prompt with the header alone.

#### Scenario: Balanced grouped examples

- **WHEN** a prompt is built for a binary problem with `n_sets=2` and `n_examples_per_class=3`
- **THEN** it holds two sets of three rows of each class, grouped by class, each set after the header, and ends with
  the header

### Requirement: Unique categorical tokens

The sampler SHALL write each value of a categorical column, the class included, as a distinct three-character token of
uppercase letters and digits, the same token for the same value in every prompt, and SHALL map generated tokens back
to the values.

#### Scenario: Tokens map back

- **WHEN** the LLM returns a row that uses the tokens of the prompt
- **THEN** the kept row holds the original categorical values and class

### Requirement: Schema validation of generated rows

The sampler SHALL parse every generated row and SHALL keep it only when it has every column, each numeric value parses
and lies within the observed range widened by `range_tolerance`, each integer value is integral, and each categorical
value is the token of a category seen in the training data.

#### Scenario: Malformed rows are dropped

- **WHEN** the LLM returns a row with a missing column, a non-numeric value in a numeric column, or an unseen
  category
- **THEN** the row is dropped and recorded in `history_` with the reason

### Requirement: Output types follow the input

The sampler SHALL return the input type with the dtypes of the input, the original rows first.

#### Scenario: Dtypes are preserved

- **WHEN** the input is a DataFrame with integer, float, and categorical columns
- **THEN** the output is a DataFrame with the same dtype for every column

### Requirement: Prompt optimization against held-out rows

With a `prompt_optimizer` and a `validation_size`, the sampler SHALL hold out real rows of each oversampled class from
every prompt, score the prompt of each round by the recall of a proxy classifier on them, keep the best-scoring
prompt, and ask the optimizer for a new prompt for at most `n_iterations` rounds.

#### Scenario: Held-out rows never reach the model

- **WHEN** the sampler runs with a `validation_size`
- **THEN** no prompt holds a held-out row, and `history_` scores the prompt of each round

### Requirement: Warning on an unmet strategy

When the rounds or the call budget run out before the sampling strategy is met, `LLMTabularOverSampler` SHALL return the
rows it kept and SHALL warn with the number of rows reached and asked for per class.

#### Scenario: Rounds run out

- **WHEN** the LLM returns only malformed rows for a class that needs 10 rows and `max_rounds=2`
- **THEN** the original rows are returned, and a warning reports 0 of 10 rows for that class
