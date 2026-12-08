## Context

imbalanced-learn resolves columns with `sklearn.utils._indexing._get_column_indices` inside `SMOTENC`. The constitution
forbids private imports, so the resolution uses the public `ColumnTransformer` selection logic or a small local helper.

## Decisions

- Follow the parameter names and semantics of `SMOTENC`, so users can switch between them.
- All-categorical support is decided by a benchmark against `SMOTEN`, recorded in the pull request.
