## Context

`_prompt_optimization.py` was added at the top level by `add-prompt-optimization` and reused by
`add-llm-tabular-oversampler` and `add-embedding-oversampler`. Its users are all under `classification`: the text
prompt generator, the text decoder of the embedding family, and the tabular LLM sampler.

## Goals / Non-Goals

**Goals:**

- Place each piece by what it depends on: task-agnostic helpers at the top level, the classification optimizer in
  `classification`, and what knows about texts or rows in their data type.

**Non-Goals:**

- Changing how prompts are optimized or scored.
- A regression optimizer. Its feedback would differ, such as the error on rare target values.

## Decisions

- `template_fields` reads the placeholders of any template, and the decoder of the embedding family uses it for a
  template that is not optimized, so it joins `ask_llm` and `check_strings` in `utils.py`.
- The optimizer core goes to `classification`, not to `text`, since the tabular sampler uses it too and a tabular
  module must not import from `text`.
- The constitution forbids a data type from importing another, so what text and tabular share lives one level up, in
  `classification`. `PromptGenerator` and `LLMTabularOverSampler` had copies of the same refinement, which had
  already drifted: the tabular copy dropped a malformed optimizer prompt silently. `PromptOptimizationMixin` is that
  refinement once, a base class without a leading underscore and not re-exported, in the same self-contained module as
  the optimizer. Its one hook, `_check_template`, is the only part that knows the fields of a data type.
- The feedback dict keeps its keys: `recall`, `misclassified`, `rejected`, `n_candidates`, `n_accepted`, and
  `diversity`. Each data type renders its own examples as strings, a text as itself and a row as CSV, and its own
  reasons, a filter name for text and a validation reason for rows. `format_feedback` only lays them out.
- Each data type gets a private `_optimization` module with its template check and its feedback builder, so the
  sampler and the generator keep only the flow of the rounds.

## Risks / Trade-offs

- Code on `development` importing the optimizer from `imblearn_extra` breaks. It is unreleased, so the user guide and
  the example are the only callers to update.
