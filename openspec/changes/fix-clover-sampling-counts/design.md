## Context

`ClusterOverSampler._fit_resample` asks the distributor for intra-cluster and inter-cluster proportions per class, then
turns proportions into counts per cluster with `round()` and corrects the total with an offset.

## Goals / Non-Goals

**Goals:**

- Correct counts for every strategy imbalanced-learn supports.

**Non-Goals:**

- Changing how the distributor weights clusters.

## Decisions

- `ClusterOverSampler` splits the samples of each class of `sampling_strategy_` over that class's clusters and cluster
  pairs, so a class outside the strategy gets no sample. This keeps the class filter in one place and leaves the
  public `fit` of the distributors, which users may subclass, unchanged.
- The intra-cluster and inter-cluster samples of a class are apportioned together, so their sum is exact. The helpers
  `extract_intra_data` and `extract_inter_data` take the resulting counts instead of proportions.
- Largest-remainder apportionment replaces rounding and the offset, since it is exact and deterministic.
- The no-op check happens before clustering, so balanced data costs nothing.

## Risks / Trade-offs

- Outputs change slightly for existing users. The changelog states it.
