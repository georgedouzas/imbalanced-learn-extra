## Context

The shared runtime in the top-level `utils.py`, added by `add-text-oversampling`, holds the LLM protocol, the budget, and
the `memory` caching. `add-prompt-optimization` adds the prompt optimizer interface and the TextGrad adapter in the top-level
`_prompt_optimization.py`. EPIC's prompt rules are balanced classes, grouping by class, CSV, consistent formatting, and
unique variable tokens.

## Goals / Non-Goals

**Goals:**

- A faithful EPIC implementation behind the imbalanced-learn contract, for mixed-type pandas data.

**Non-Goals:**

- Fine-tuned generators such as GReaT or LITO.
- NumPy input without column names, since the method depends on columns. NumPy input is rejected with a named error.

## Decisions

- Numeric values are written with a fixed precision derived from the data, so the model sees a consistent format.
- Rows that fail validation are dropped, not repaired, since repair would invent values the model did not write.
- The optional curation of `add-curated-oversampler` can wrap this sampler, so no extra filter is built in.

## Risks / Trade-offs

- Rows are sent to the caller's model provider. The user guide states this privacy cost once.
- The context window bounds the number of examples. The sampler raises a named error with the prompt size when the
  caller's `max_prompt_chars` is exceeded.
