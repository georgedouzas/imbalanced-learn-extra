## Why

Every sampler inherits the tag `input_tags.sparse=True` from imbalanced-learn's `BaseSampler`, but none handles sparse
input correctly.

- `GeometricSMOTE` densifies sparse input and returns a dense array (`gsmote/geometric_smote.py:328-329`).
- `ClusterOverSampler` and `KMeansSMOTE` raise `TypeError: sparse array length is ambiguous` at
  `clover/over_sampling/_cluster.py:520`, from `len(X)`.
- `SOMO` and `GeometricSOMO` raise `Sparse data was passed, but dense data is required` at
  `clover/clusterer/_som.py:215`.

This holds for `csr_matrix`, `csr_array`, and `csc_array`, while imbalanced-learn's `SMOTE` returns the input's sparse
type. imbalanced-learn's `check_samplers_sparse` and `check_samplers_pandas_sparse` fail for five samplers.
scikit-learn 1.9 added `set_config(sparse_interface="sparray")` and plans to make sparse arrays the default
(scikit-learn #31177), so sparse input from scikit-learn transformers such as `TfidfVectorizer` will become more common.

## What Changes

- Return the input's sparse format from `GeometricSMOTE`, and from the clustering-based samplers when the inner
  oversampler supports sparse data.
- Use `X.shape[0]`, `_safe_indexing`, and `scipy.sparse.vstack` in the clustering-based samplers.
- Make `SOM` reject sparse input explicitly and set the sparse tag of `SOM`, `SOMO`, and `GeometricSOMO` to false.
- Override `__sklearn_tags__` where needed, so every tag tells the truth.

## Capabilities

### New Capabilities

- `sparse-input`: acceptance and preservation of SciPy sparse matrices and arrays by the samplers that declare it.

### Modified Capabilities

## Impact

- `gsmote/geometric_smote.py`, `clover/over_sampling/_cluster.py`, `clover/clusterer/_som.py`, and the SOM-based
  samplers.
- `pyproject.toml` and the lock file, for the `scipy>=1.11.0` and `scikit-learn>=1.6.1` floors.
