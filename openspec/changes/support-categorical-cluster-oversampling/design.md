## Context

Clustering needs numeric data, while `SMOTENC` and `GeometricSMOTE` handle categories themselves.

## Decisions

- Separate the clustering space from the generation space, since they have different needs. This replaces the pipeline
  trick, which mixed them.
- The tags of the inner oversampler decide the validation dtype, so the wrapper never accepts strings its oversampler
  cannot handle.

## Risks / Trade-offs

- Users of the pipeline trick must migrate within a deprecation cycle of two minor releases.
