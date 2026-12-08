## Context

MiniSom works on dense arrays only. imbalanced-learn's `SMOTE` builds sparse output with `scipy.sparse` and keeps the
input type.

## Decisions

- `SOM` rejects sparse input rather than densifying it, since a silent densification can exhaust memory on text data.
- The output type follows the input type, so a `csr_matrix` stays a matrix and a `csr_array` stays an array.

## Risks / Trade-offs

- Geometric generation on sparse data needs the norms of sparse rows. The implementation keeps the per-sample
  computation sparse and is tested against the dense result.
