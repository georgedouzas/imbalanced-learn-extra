## Context

MiniSom works on dense arrays only. imbalanced-learn's `SMOTE` builds sparse output with `scipy.sparse` and keeps the
input type.

## Decisions

- `SOM` rejects sparse input rather than densifying it, since a silent densification can exhaust memory on text data.
- The output type follows the input type, so a `csr_matrix` stays a matrix and a `csr_array` stays an array.
- The floors rise to `scipy>=1.11.0`, the first release with `scipy.sparse.sparray`, and `scikit-learn>=1.6.1`, the
  first release that tags `KMeans` as accepting sparse input.
- A sparse result of the inner oversampler is converted to CSR before its new rows are sliced, since imbalanced-learn
  0.13 returns COO from `BorderlineSMOTE` and `SVMSMOTE`.
- `ClusterOverSampler` declares sparse support only when its oversampler and clusterer declare it, through a private
  `_accepts_sparse` that the subclasses override, and raises a `TypeError` naming the sampler for sparse input it
  cannot handle.

## Risks / Trade-offs

- Geometric generation on sparse data needs the norms of sparse rows. The implementation keeps the input sparse,
  densifies only the rows each sample uses, and is tested against the dense result.
- A geometric sample is a random point of a hypersphere, so every generated row is dense. Sparse output stays memory
  safe only while the number of generated samples is moderate.
- The one-hot encoder needs dense input, so the categorical columns are densified before encoding, as `SMOTENC` does.
