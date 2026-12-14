## MODIFIED Requirements

### Requirement: Textual gradient optimizer

`TextualGradientOptimizer`, public in `imblearn_extra.classification`, SHALL take a caller-supplied `llm`, SHALL ask it
for a critique of the prompt from the feedback, the textual gradient, and SHALL ask it for a rewritten prompt from the
critique that keeps the placeholders found in the prompt, returning the rewritten prompt from `step`.

#### Scenario: Critique then rewrite

- **WHEN** `step` runs with a recording fake LLM
- **THEN** the first call holds the prompt and the feedback, the second holds the prompt and the critique, and the
  returned prompt is the response of the second call

## ADDED Requirements

### Requirement: Feedback shared by data types

The feedback of a round SHALL hold the recall of the class on held-out real data, the misclassified held-out examples
and the rejected candidates rendered as strings by their data type, the reason each candidate was rejected, and the
acceptance and diversity statistics, and the optimizer SHALL read it the same way for texts and for rows.

#### Scenario: Tabular rejections carry their reason

- **WHEN** the tabular sampler drops a generated row as out of range and sends feedback
- **THEN** the feedback written for the optimizer lists the row as CSV with the reason it was dropped

### Requirement: Shared refinement of the best prompt

The text and tabular LLM generators SHALL share one refinement: after each round with feedback, score the prompt that
wrote it, keep the best-scoring prompt so far as `prompt_`, ask the optimizer for a new prompt from it for at most
`n_iterations` rounds, and record a returned prompt without the fields of the data type in `history_` with a score of
`None` and discard it.

#### Scenario: Tabular sampler records a discarded prompt

- **WHEN** the tabular sampler's optimizer returns a template without the field `{examples}`
- **THEN** `history_` holds that template with a score of `None`, and the next round is written by the best prompt
