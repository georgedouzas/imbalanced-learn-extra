## Why

Interpolation-based oversamplers can only place new rows between existing minority rows, so with a handful of
minority rows they cannot add information. An LLM prompted with rows written as text can generate plausible minority
rows from its prior knowledge of the domain. EPIC (Kim, Kim, Choo, NeurIPS 2024,
<https://proceedings.neurips.cc/paper_files/paper/2024/hash/37f2f382b1e1f1e887d610e7ea047086-Abstract.html>) showed
that balanced, grouped few-shot prompts with a consistent CSV format and unique variable tokens reach state-of-the-art
minority-class performance on imbalanced tabular benchmarks with no fine-tuning. Fine-tuned alternatives such as LITO
(ICLR 2024) and GReaT need a GPU per dataset, which does not fit this library.

## What Changes

- Add `LLMTabularOverSampler`, which writes rows of a pandas DataFrame as CSV, builds class-balanced, grouped few-shot
  prompts with variable names mapped to unique tokens, asks the caller's generator for minority rows, and parses and
  validates them against the column types and the observed ranges and categories.
- Reuse the shared LLM runtime of `add-llm-text-oversampler` for the generator protocol, the call budget, and the
  cache.
- Accept an optional `prompt_optimizer`, reusing the optimization loop of the text sampler with the minority recall of
  a proxy classifier on a held-out split as the loss. This extension of EPIC is new.

## Capabilities

### New Capabilities

- `llm-tabular-oversampling`: oversampling of mixed-type tabular data with in-context LLM generation, with schema
  validation of the generated rows.

### Modified Capabilities

## Impact

- New module in a new subpackage `src/imblearn_extra/tabular/`.
- Depends on the change `add-llm-text-oversampler` for the shared runtime in `core`.
- pandas becomes a runtime dependency of this sampler only, declared in an optional extra `pandas` if it is not
  already a dependency of the library by then.
- Registers its estimators in the estimator-check harness that `comply-with-estimator-checks` adds, so they pass
  the scikit-learn and imbalanced-learn checks from the start.
