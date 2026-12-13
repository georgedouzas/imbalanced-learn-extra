## Context

The filters were designed after the LLM data augmentation literature, where a classifier trained on the real data
checks the label of generated texts. That literature works with far more real texts than an oversampler sees for a
minority class. The benchmark in `openspec/changes/archive/2026-12-12-add-text-oversampling/benchmark/results.md`
measured the default filters lowering the scores on both data sets.

## Goals / Non-Goals

**Goals:**

- A default that does not reject the candidates that help most.

**Non-Goals:**

- Removing or changing `FidelityFilter` and `SupportFilter`.
- New filters.

## Decisions

- **Novelty alone as the default.** It rejects only near duplicates, which are random oversampling paid for with LLM
  calls, and it judges a candidate by its similarity to the real and accepted texts, not by a model of the class fitted
  on a handful of texts. The alternative, no default filter, would accept verbatim copies the LLM returns.
- **Keep `filters=None` as the parameter default.** sklearn parameters hold immutable defaults, and `None` resolving in
  `fit` already follows that pattern; only its resolution changes.

## Risks / Trade-offs

- [Users relying on the old default get different resamples] → The docstring and the user guide state the change and
  how to pass the three filters back.
- [An unreliable LLM writes off-label texts that are now kept] → The user guide names `FidelityFilter` for that case.
