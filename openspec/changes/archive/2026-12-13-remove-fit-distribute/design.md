## Context

`ClusterOverSampler._fit` calls `distributor_.fit(X, y, labels=..., neighbors=...)` and reads `intra_distribution_`
and `inter_distribution_`; only its parameter constraint names `fit_distribute`.

## Goals / Non-Goals

**Goals:**

- Distributors with `fit` and fitted attributes only.

**Non-Goals:**

- Changing how the distributions are computed, or the extra `labels` and `neighbors` arguments of `fit`, which
  scikit-learn allows as it does `sample_weight`.

## Decisions

- **Fitted attributes, no method.** The distributions describe the data as a whole, not each sample, so there is no
  `predict` or `transform` to map them to. scikit-learn exposes such results as attributes, as `covariance_` of
  `EmpiricalCovariance` or `labels_` of `AgglomerativeClustering`.

## Risks / Trade-offs

- [Callers of `fit_distribute` break] → The user guide shows the replacement, one `fit` call and two attributes.
