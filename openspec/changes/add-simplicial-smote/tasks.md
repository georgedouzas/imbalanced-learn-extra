## 1. Simplex sampler

- [ ] 1.1 Add the private module `src/imblearn_extra/classification/tabular/simplicial/_complex.py` that builds the symmetric k-nearest-neighbor graph and enumerates maximal cliques up to `max_dim + 1` vertices
- [ ] 1.2 Add the private simplex sampler that draws simplices and Dirichlet weights from a `random_state`
- [ ] 1.3 Test clique enumeration against a brute-force search on small random graphs

## 2. Oversamplers

- [ ] 2.1 Add `SimplicialSMOTE` subclassing `BaseOverSampler`, with `k_neighbors`, `max_dim`, `sampling_strategy`, and `random_state`
- [ ] 2.2 Add `SimplicialBorderlineSMOTE` and `SimplicialADASYN` on the shared sampler
- [ ] 2.3 Re-export the three classes from `imblearn_extra.classification.tabular.simplicial` with docstrings and doctest examples

## 3. Verification

- [ ] 3.1 Run the scikit-learn and imbalanced-learn estimator checks on the three classes
- [ ] 3.2 Test the scenarios of the spec, including use inside `ClusterOverSampler`
- [ ] 3.3 Compare against the reference implementation on three of the paper's datasets and record the result in the pull request

## 4. Documentation

- [ ] 4.1 Add an example under `docs/examples/` comparing SMOTE, Geometric SMOTE, and Simplicial SMOTE on a 2D dataset and on a benchmark
- [ ] 4.2 Add the paper to the README citations and a changelog entry
