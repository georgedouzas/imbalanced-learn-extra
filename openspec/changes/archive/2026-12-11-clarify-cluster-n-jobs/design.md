## Decisions

- `n_jobs` defaults to `None`, following scikit-learn, so joblib's context decides.
- The neighbors estimator keeps its own `n_jobs` for its own queries.
