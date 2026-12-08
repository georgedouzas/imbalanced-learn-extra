## Context

imbalanced-learn's `BaseOverSampler._parameter_constraints` covers `sampling_strategy` and `random_state` only. Its own
samplers extend it and use `_fit_context`.

## Decisions

- Constraints extend the base dictionary, following imbalanced-learn's samplers.
- The check harness uses `parametrize_with_checks` from both libraries with `expected_failed_checks`, so a newly
  passing check is noticed.
- The one accepted failure is scikit-learn's `check_clustering` for `SOM`, which needs control of the number of
  clusters that a map does not have.
- Docstrings that used the private random-state text write it out.

## Risks / Trade-offs

- Users passing invalid values get an error where they got silent misbehavior. The changelog lists the new constraints.
