# prompt-optimization Specification

## Purpose

TBD - created by archiving change add-prompt-optimization. Update Purpose after archive.

## Requirements

### Requirement: Prompt optimization against the real data

When `PromptGenerator` has a `prompt_optimizer`, its private `_refine` SHALL ask the optimizer for a new prompt for its class
from the feedback, starting from the best-scoring prompt so far, SHALL run at most `n_iterations` steps, and SHALL
write later rounds with the best-scoring prompt, exposing every prompt and score in `history_` and the chosen prompt in
`prompt_`.

#### Scenario: Best prompt is kept, not the last one

- **WHEN** the score of the last optimization step is lower than the score of an earlier step
- **THEN** `prompt_` holds the earlier prompt and later rounds use it

#### Scenario: Optimization stops after its steps

- **WHEN** `n_iterations=2` and the sampler runs five rounds
- **THEN** the optimizer is called twice for each class and the prompt stays fixed afterwards

### Requirement: Optimizer interface

A prompt optimizer SHALL be an object with `step(prompt, feedback)` returning a new prompt, and `PromptGenerator` SHALL
raise a named error naming the missing method when `prompt_optimizer` has no `step`.

#### Scenario: Custom optimizer

- **WHEN** a fake optimizer that appends a fixed instruction to the prompt is passed
- **THEN** the next round's prompts carry that instruction

### Requirement: Textual gradient optimizer

`TextualGradientOptimizer` SHALL take a caller-supplied `llm`, SHALL ask it for a critique of the prompt from the
feedback, the textual gradient, and SHALL ask it for a rewritten prompt from the critique that keeps the template
fields, returning the rewritten prompt from `step`.

#### Scenario: Critique then rewrite

- **WHEN** `step` runs with a recording fake LLM
- **THEN** the first call holds the prompt and the feedback, the second holds the prompt and the critique, and the
  returned prompt is the response of the second call
