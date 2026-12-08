## 1. GeometricSMOTE

- [ ] 1.1 Add tests that the output keeps the input's sparse type and equals the dense result, and see them fail
- [ ] 1.2 Generate on sparse data without densifying and return the input type

## 2. Clustering-based samplers

- [ ] 2.1 Replace `len(X)` and direct indexing with `X.shape[0]` and `_safe_indexing`, and stack with `scipy.sparse.vstack`
- [ ] 2.2 Make `SOM` reject sparse input and set the sparse tag of the SOM-based samplers to false

## 3. Wrap-up

- [ ] 3.1 Run imbalanced-learn's sparse checks on every sampler
- [ ] 3.2 Add a changelog entry
