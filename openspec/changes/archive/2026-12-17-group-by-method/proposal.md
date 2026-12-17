# Proposal

## Why

The classification package groups its families by data type, but the data types share nothing. `tabular` has no base of
its own, `tabular` imports the LLM code from `text`, and `classification/_base.py` holds a base that `smote` and
`clover` never use. Families grouped by how they generate samples share their bases, as in scikit-learn.

## What Changes

- **BREAKING** `classification.tabular.smote` and `classification.tabular.clover` become `classification.smote` and
  `classification.clover`.
- **BREAKING** A new group `classification.generative` holds the methods that generate candidates, check them, and ask
  again until each class is full, with the families `models`, `curation`, `llm`, and `text`.
  - `classification.tabular.generative` becomes `classification.generative.models`.
  - `classification.tabular.curation` becomes `classification.generative.curation`.
  - `classification.tabular.llm` and `classification.text.llm` become `classification.generative.llm`.
  - `classification.text.generation` and `classification.text.embedding` become `classification.generative.text`.
- **BREAKING** The data-type packages `classification.tabular` and `classification.text` are removed. The old paths fail
  without a deprecation period.
- `BaseIterativeOverSampler` moves to `classification/generative/_base.py`, and `classification/_base.py` is removed.
- The constitution allows a `_base` module beside subpackages only when every one of them uses it.

No sampler, generator, or filter changes its behavior, its parameters, or its output.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `package-layout`: the public names are grouped by task and method, and the paths of 0.6.0 are removed.
- `prompt-optimization`: `TextualGradientOptimizer` is public in `classification.generative.llm`.
- `simplicial-oversampling`: the simplicial samplers are public in `classification.smote`.

## Impact

- Every import of a classification name changes. The user guide maps each old path to its new one.
- The modules, tests, examples, user guide, API pages, and constitution move to the new paths.
- No dependency changes.
