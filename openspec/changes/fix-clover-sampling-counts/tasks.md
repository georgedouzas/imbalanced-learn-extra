## 1. Fixes

- [ ] 1.1 Add regression tests for the `'minority'`, dict, and float strategies on three-class data, for exact counts, and for balanced input, and see them fail
- [ ] 1.2 Pass the target classes of `sampling_strategy_` to `distributor.fit` and filter the distributions to them
- [ ] 1.3 Replace the per-cluster rounding and offset with largest-remainder apportionment
- [ ] 1.4 Return early when the strategy asks for no sample

## 2. Wrap-up

- [ ] 2.1 Run imbalanced-learn's `check_samplers_sampling_strategy_fit_resample` and `check_samplers_fit_resample` on the four samplers
- [ ] 2.2 Add a changelog entry
