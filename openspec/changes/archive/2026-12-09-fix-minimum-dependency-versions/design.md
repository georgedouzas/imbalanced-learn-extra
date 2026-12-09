## Context

uv resolves the lowest allowed versions with `--resolution lowest-direct`.

## Decisions

- Raise the bounds rather than import `validate_data` through a compatibility layer, since scikit-learn 1.6 is a year
  old and imbalanced-learn 0.13 already requires it.
- The job runs on the lowest supported Python, where the oldest wheels exist.
