## ADDED Requirements

### Requirement: Prompt optimization against the real data

When `PromptGenerator` has a `prompt_optimizer`, its `refine` SHALL ask the optimizer for a new prompt per class from
the feedback, starting from the best-scoring prompt of the class so far, SHALL run at most `n_iterations` steps per
class, and SHALL write later rounds with the best-scoring prompt, exposing every prompt and score in `history_` and the
chosen prompts in `prompts_`.

#### Scenario: Best prompt is kept, not the last one

- **WHEN** the score of the last optimization step is lower than the score of an earlier step
- **THEN** `prompts_` holds the earlier prompt and later rounds use it

#### Scenario: Optimization stops after its steps

- **WHEN** `n_iterations=2` and the sampler runs five rounds
- **THEN** the optimizer is called twice per class and the prompt stays fixed afterwards

### Requirement: Optimizer interface

A prompt optimizer SHALL be an object with `step(prompt, feedback)` returning a new prompt, and `PromptGenerator` SHALL
raise a named error naming the missing method when `prompt_optimizer` has no `step`.

#### Scenario: Custom optimizer

- **WHEN** a fake optimizer that appends a fixed instruction to the prompt is passed
- **THEN** the next round's prompts carry that instruction

### Requirement: TextGrad adapter

`TextGradPromptOptimizer` SHALL take a TextGrad engine the caller builds, SHALL turn the feedback into a textual loss,
and SHALL import TextGrad lazily, raising a named error that names the `textgrad` extra when it is not installed.

#### Scenario: Missing extra

- **WHEN** `TextGradPromptOptimizer` is used without the `textgrad` extra installed
- **THEN** a named error tells the caller to install `imbalanced-learn-extra[textgrad]`
