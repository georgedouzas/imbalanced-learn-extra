## 1. Training dynamics

- [x] 1.1 Add the private module `src/imblearn_extra/classification/tabular/curation/_dynamics.py` that collects per-checkpoint class probabilities from `staged_predict_proba` or `partial_fit`
- [x] 1.2 Compute confidence and aleatoric uncertainty and test them against hand-computed values

## 2. Meta-sampler

- [x] 2.1 Add `CuratedOverSampler` with `oversampler`, `estimator`, `confidence_threshold`, `uncertainty_threshold`, `max_rounds`, and `random_state`
- [x] 2.2 Implement the refill loop and the warning when `max_rounds` stops it
- [x] 2.3 Add the named errors for an unsupported estimator and for a sampler that does not append, in the top-level `errors.py`

## 3. Verification

- [x] 3.1 Run the estimator checks and test every scenario of the spec
- [x] 3.2 Test it wrapping `GeometricSMOTE`, `KMeansSMOTE`, and imbalanced-learn's `SMOTE`

## 4. Documentation

- [x] 4.1 Add an example with label noise showing the kept and discarded samples and the effect on a k-NN classifier
- [x] 4.2 Add the paper to the citations and a changelog entry
