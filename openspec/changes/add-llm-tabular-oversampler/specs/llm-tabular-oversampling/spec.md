## ADDED Requirements

### Requirement: EPIC prompt construction

`LLMTabularOverSampler` SHALL build each prompt from `n_examples_per_class` rows of every class in groups by class,
written as CSV with a fixed column order, with each column name replaced by a unique token, and SHALL ask for rows of
the target minority class only.

#### Scenario: Balanced grouped examples

- **WHEN** a prompt is built for a binary problem with `n_examples_per_class=10`
- **THEN** it holds ten rows of each class, grouped by class, in the same column order

### Requirement: Schema validation of generated rows

The sampler SHALL parse every generated row and SHALL keep it only when it has every column, each numeric value parses
and lies within the observed range widened by `range_tolerance`, and each categorical value is a category seen in the
training data.

#### Scenario: Malformed rows are dropped

- **WHEN** the generator returns a row with a missing column, a non-numeric value in a numeric column, or an unseen
  category
- **THEN** the row is dropped and recorded in `history_` with the reason

### Requirement: Output types follow the input

The sampler SHALL return a DataFrame with the dtypes of the input DataFrame, the original rows first.

#### Scenario: Dtypes are preserved

- **WHEN** the input has integer, float, and categorical columns
- **THEN** the output has the same dtype for every column
