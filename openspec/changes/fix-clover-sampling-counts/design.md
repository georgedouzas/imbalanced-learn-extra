## Context

`ClusterOverSampler._fit_resample` asks the distributor for intra-cluster and inter-cluster proportions per class, then
turns proportions into counts per cluster with `round()` and corrects the total with an offset.

## Goals / Non-Goals

**Goals:**

- Correct counts for every strategy imbalanced-learn supports.

**Non-Goals:**

- Changing how the distributor weights clusters.

## Decisions

- The distributor's `fit` takes the target classes, so the proportions it computes are for those classes only. This
  keeps the class filter in one place.
- Largest-remainder apportionment replaces rounding and the offset, since it is exact and deterministic.
- The no-op check happens before clustering, so balanced data costs nothing.

## Risks / Trade-offs

- Outputs change slightly for existing users. The changelog states it.
