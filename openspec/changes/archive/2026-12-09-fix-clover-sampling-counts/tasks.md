## 1. Fixes

- [x] 1.1 Add regression tests for the `'minority'`, dict, and float strategies on three-class data, for exact counts, and for balanced input, and see them fail
- [x] 1.2 Split the samples of each class of `sampling_strategy_` across its clusters and cluster pairs, so classes outside the strategy get none
- [x] 1.3 Replace the per-cluster rounding and offset with largest-remainder apportionment
- [x] 1.4 Return early when the strategy asks for no sample

## 2. Wrap-up

- [x] 2.1 Run imbalanced-learn's `check_samplers_sampling_strategy_fit_resample` and `check_samplers_fit_resample` on the four samplers
- [x] 2.2 Add a changelog entry
