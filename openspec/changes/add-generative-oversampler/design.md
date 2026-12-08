## Context

`ClusterOverSampler` already wraps an oversampler and a clusterer through protocols. A generator wrapper follows the
same pattern, so any generator package becomes usable through a thin adapter.

## Goals / Non-Goals

**Goals:**

- A generator-agnostic sampler with two CPU adapters.

**Non-Goals:**

- GPU deep generators such as TabDDPM or TabSyn. synthcity already offers them, and an adapter can be added later on
  the same protocol. A TabPFN-based generator is a possible later adapter as well.

## Decisions

- One generator clone per class, instead of one conditional generator, since the adapters are unconditional. An
  adapter that supports conditioning can override this.
- The overlap rule reuses the danger definition of Borderline-SMOTE, so the library has one definition of a sample
  surrounded by another class.
- The memorization threshold is relative to the class, since absolute distances depend on scaling.

## Risks / Trade-offs

- With fewer than about 30 samples a generator memorizes or collapses. The sampler warns below `min_class_size`.
- ForestFlow cost grows with features times noise levels. The documentation gives the cost.
- The TabDDPM authors found SMOTE competitive on several datasets, so the documentation presents this sampler for mixed
  types and small-data regimes rather than as a default.
