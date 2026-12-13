## 1. Simplex sampler

- [x] 1.1 Add the private module `src/imblearn_extra/classification/tabular/simplicial/_complex.py` that builds the symmetric k-nearest-neighbor graph and enumerates the maximal simplices of its `max_dim`-skeleton
- [x] 1.2 Add the private simplex sampler that draws simplices and Dirichlet weights from a `random_state`
- [x] 1.3 Test clique enumeration against a brute-force search on small random graphs

## 2. Oversamplers

- [x] 2.1 Add `SimplicialSMOTE` subclassing `BaseOverSampler`, with `k_neighbors`, `max_dim`, `sampling_strategy`, and `random_state`
- [x] 2.2 Add `SimplicialBorderlineSMOTE` and `SimplicialADASYN` on the shared sampler
- [x] 2.3 Re-export the three classes from `imblearn_extra.classification.tabular.simplicial` with docstrings and doctest examples

## 3. Verification

- [x] 3.1 Run the scikit-learn and imbalanced-learn estimator checks on the three classes
- [x] 3.2 Test the scenarios of the spec, including use inside `ClusterOverSampler`
- [x] 3.3 Verify the complex against brute-force clique search and the samples against their simplices, since the reference repository the paper links is empty

## 4. Documentation

- [x] 4.1 Add an example under `docs/examples/` comparing SMOTE, Geometric SMOTE, and Simplicial SMOTE on a 2D dataset and on a benchmark
- [x] 4.2 Add the paper to the README citations and a user guide section; the changelog is generated from the commit at release
