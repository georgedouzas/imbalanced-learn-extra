## Context

The paper's reference code is in R. The geometric generation of `GeometricSMOTE` is a private method today, mixed with
the classification-specific seed selection.

## Goals / Non-Goals

**Goals:**

- A faithful port of the paper's algorithm with the selection strategies it defines.

**Non-Goals:**

- Undersampling of common target regions, which SMOGN combines with oversampling. It can follow as a separate sampler.

## Decisions

- The relevance function follows SMOGN's automatic method, so results compare with the common baseline.
- `sampling_strategy` is a float ratio of synthetic samples to rare samples, since class counts do not exist.
- A snapshot test pins the `GeometricSMOTE` output before the refactor.

## Risks / Trade-offs

- Bypassing the target check of imbalanced-learn means the sampler must validate `y` itself, against a declared
  schema, as the constitution requires.
