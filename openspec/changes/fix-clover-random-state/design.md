## Context

Cluster jobs run through joblib `Parallel` with clones of the oversampler.

## Decisions

- Seeds are drawn as `random_state_.randint(np.iinfo(np.int32).max, size=n_jobs)` before dispatch, so results do not
  depend on `n_jobs` or the joblib backend.
- A user-set seed on an inner estimator is used as the source of the per-cluster seeds, so a seeded oversampler stays
  reproducible.

## Risks / Trade-offs

- Every existing seed gives a new output. The changelog states it.
