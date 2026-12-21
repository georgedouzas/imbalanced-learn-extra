# Spec Delta

## MODIFIED Requirements

### Requirement: Textual gradient optimizer

`TextualGradientOptimizer`, public in `imblearn_extra.classification.generative.llm`, SHALL take a caller-supplied
`llm`, SHALL ask it for a critique of the prompt from the feedback, the textual gradient, and SHALL ask it for a
rewritten prompt from the critique that keeps the placeholders found in the prompt, returning the rewritten prompt
from `step`.

#### Scenario: Critique then rewrite

- **WHEN** `step` runs with a recording fake LLM
- **THEN** the first call holds the prompt and the feedback, the second holds the prompt and the critique, and the
  returned prompt is the response of the second call

## ADDED Requirements

### Requirement: Optimizer call budget and cache

Like the other LLM components, `TextualGradientOptimizer` SHALL take `max_calls`, the largest number of LLM calls, and
`memory`, which caches the responses, both `None` by default, and SHALL count its calls in `n_calls_`. When the calls of
an optimizer are spent, the generator or sampler that steps it SHALL keep its best prompt and go on generating.

#### Scenario: Call budget

- **WHEN** `step` runs twice with `max_calls=2`
- **THEN** the second `step` raises `CallBudgetExhaustedError`, and `n_calls_` is 2

#### Scenario: Budget spent while generating

- **WHEN** `TextOverSampler` runs with an optimizer whose `max_calls` is spent before the steps end
- **THEN** the sampling strategy is met with the best prompt so far

#### Scenario: Cached responses

- **WHEN** two optimizers with the same `memory` step from the same prompt and feedback
- **THEN** the second makes no LLM call and returns the same prompt
