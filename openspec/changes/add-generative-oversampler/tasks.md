## 1. Sampler

- [ ] 1.1 Add the generator protocol check and `GenerativeOverSampler` with `generator`, `sampling_strategy`, `overlap_class`, `k_neighbors`, `min_distance_quantile`, and `random_state`
- [ ] 1.2 Implement the overlap labeling on the shared danger definition
- [ ] 1.3 Implement the memorization check and `n_rejected_`

## 2. Adapters

- [ ] 2.1 Add the ForestFlow adapter behind the `forest-diffusion` extra
- [ ] 2.2 Add the adversarial random forest adapter behind the `arf` extra

## 3. Verification

- [ ] 3.1 Test every scenario with a fake Gaussian generator
- [ ] 3.2 Test both adapters in an optional CI job that installs the extras
- [ ] 3.3 Benchmark against SMOTENC on three mixed-type datasets, with and without the overlap class, and record the results

## 4. Documentation

- [ ] 4.1 Add an example and a changelog entry
