## 1. GeometricSMOTE

- [x] 1.1 Add tests that the output keeps the input's sparse type and equals the dense result, and see them fail
- [x] 1.2 Generate on sparse data without densifying and return the input type

## 2. Clustering-based samplers

- [x] 2.1 Replace `len(X)` and boolean indexing with `X.shape[0]` and positional indexing, and stack with `scipy.sparse.vstack`
- [x] 2.2 Make `SOM` reject sparse input and set the sparse tag of the SOM-based samplers to false

## 3. Wrap-up

- [x] 3.1 Run imbalanced-learn's sparse checks on every sampler
- [x] 3.2 Add a changelog entry
