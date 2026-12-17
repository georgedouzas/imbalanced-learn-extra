# Spec Delta

## ADDED Requirements

### Requirement: Templates are checked before the first call

Every component with a `template` SHALL raise `InvalidTemplateError`, a `ValueError`, before it calls the LLM, when the
fields of the template are not exactly the ones the component fills in, and the message SHALL name those fields.

#### Scenario: Unknown field in a text template

- **WHEN** `PromptGenerator(llm, template='Write {wrong}').fit(texts, labels)` runs
- **THEN** `InvalidTemplateError` names `label`, `examples`, and `n_samples`, and the LLM is not called

#### Scenario: Template without fields

- **WHEN** `LLMTabularOverSampler(llm, template='Write rows').fit_resample(X, y)` runs
- **THEN** `InvalidTemplateError` names `examples`, and the LLM is not called

## MODIFIED Requirements

### Requirement: Optimizer interface

A prompt optimizer SHALL be an object with `step(prompt, feedback)` returning a new prompt, and `PromptGenerator` and
`LLMTabularOverSampler` SHALL raise `InvalidParameterError` naming `step` when `prompt_optimizer` does not have it.

#### Scenario: Custom optimizer

- **WHEN** a fake optimizer that appends a fixed instruction to the prompt is passed
- **THEN** the next round's prompts carry that instruction

#### Scenario: Optimizer without step

- **WHEN** `prompt_optimizer` is an object without `step`
- **THEN** `InvalidParameterError` names `prompt_optimizer` and `step`
