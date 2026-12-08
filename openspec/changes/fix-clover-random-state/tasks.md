## 1. Fix

- [ ] 1.1 Add regression tests for reproducibility with unseeded inner estimators and for distinct per-cluster streams, and see them fail
- [ ] 1.2 Draw per-cluster seeds and set them on each clone
- [ ] 1.3 Seed the inner clusterer, oversampler, and `RandomOverSampler` fallback from `random_state_`

## 2. Wrap-up

- [ ] 2.1 Test that the output does not depend on `n_jobs`
- [ ] 2.2 Add a changelog entry
