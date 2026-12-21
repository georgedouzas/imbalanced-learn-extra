# prompt-optimization Specification

## Purpose

Improve the prompt of an LLM generator of a class from the feedback of each round on held-out real data.

## Requirements

### Requirement: Prompt optimization against the real data

When `PromptGenerator` has a `prompt_optimizer`, its public `refine(feedback)` SHALL ask the optimizer for a new prompt
for its class from the feedback, starting from the best-scoring prompt so far, SHALL run at most `n_iterations` steps, and SHALL
write later rounds with the best-scoring prompt, exposing every prompt and score in `history_` and the chosen prompt in
`prompt_`.

#### Scenario: Best prompt is kept, not the last one

- **WHEN** the score of the last optimization step is lower than the score of an earlier step
- **THEN** `prompt_` holds the earlier prompt and later rounds use it

#### Scenario: Optimization stops after its steps

- **WHEN** `n_iterations=2` and the sampler runs five rounds
- **THEN** the optimizer is called twice for each class and the prompt stays fixed afterwards

### Requirement: Optimizer interface

A prompt optimizer SHALL be an object with `step(prompt, feedback)` returning a new prompt, and `PromptGenerator` and
`LLMTabularOverSampler` SHALL raise `InvalidParameterError` naming `step` when `prompt_optimizer` does not have it.

#### Scenario: Custom optimizer

- **WHEN** a fake optimizer that appends a fixed instruction to the prompt is passed
- **THEN** the next round's prompts carry that instruction

#### Scenario: Optimizer without step

- **WHEN** `prompt_optimizer` is an object without `step`
- **THEN** `InvalidParameterError` names `prompt_optimizer` and `step`

### Requirement: Textual gradient optimizer

`TextualGradientOptimizer`, public in `imblearn_extra.classification.generative.llm`, SHALL take a caller-supplied
`llm`, SHALL ask it for a critique of the prompt from the feedback, the textual gradient, and SHALL ask it for a
rewritten prompt from the critique that keeps the placeholders found in the prompt, returning the rewritten prompt
from `step`.

#### Scenario: Critique then rewrite

- **WHEN** `step` runs with a recording fake LLM
- **THEN** the first call holds the prompt and the feedback, the second holds the prompt and the critique, and the
  returned prompt is the response of the second call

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

### Requirement: Templates are checked before the first call

Every component with a `template` SHALL raise `InvalidTemplateError`, a `ValueError`, before it calls the LLM, when the
fields of the template are not exactly the ones the component fills in, and the message SHALL name those fields.

#### Scenario: Unknown field in a text template

- **WHEN** `PromptGenerator(llm, template='Write {wrong}').fit(texts, labels)` runs
- **THEN** `InvalidTemplateError` names `label`, `examples`, and `n_samples`, and the LLM is not called

#### Scenario: Template without fields

- **WHEN** `LLMTabularOverSampler(llm, template='Write rows').fit_resample(X, y)` runs
- **THEN** `InvalidTemplateError` names `examples`, and the LLM is not called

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
