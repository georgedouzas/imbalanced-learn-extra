## Context

The proportions are validated in `clover/distribution/base.py:85-90`, which is correct. The defect is in how
`_density.py` builds them.

## Decisions

- Normalize in the distributor where the proportions are built, not in the validator, so the validator keeps catching
  real errors.

## Risks / Trade-offs

- Outputs change for data that used to work only by chance. The changelog states it.
