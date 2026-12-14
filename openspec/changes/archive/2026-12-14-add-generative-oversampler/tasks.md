## 1. Sampler

- [x] 1.1 Add the generator protocol check and `GenerativeOverSampler` with `generator`, `sampling_strategy`, `overlap_class`, `k_neighbors`, `min_distance_quantile`, and `random_state`
- [x] 1.2 Implement the overlap labeling on the shared danger definition
- [x] 1.3 Implement the memorization check and `n_rejected_`

## 2. Adapters

- [x] 2.1 Add `ForestFlow`, a native flow-matching forest generator after Jolicoeur-Martineau et al. (2024)
- [x] 2.2 Add `AdversarialRandomForest`, a native adversarial random forest generator after Watson et al. (2023)
- [x] 2.3 Add `ConditionalGAN` in NumPy, with one-hot conditioning, min-max scaling, and Adam, following Douzas and Bacao (2018)
- [x] 2.4 Detect a conditional generator by the `y` argument of `sample`, fit it once, and sample it per class

## 3. Verification

- [x] 3.1 Test every scenario with a fake Gaussian generator
- [x] 3.2 Test both forest generators: reproducible, within the data range, and near the class they were fitted on
- [x] 3.3 Check the gradients of `ConditionalGAN` against finite differences, and that a trained one samples each class near its mean
- [x] 3.4 Benchmark against SMOTENC on three mixed-type datasets, with and without the overlap class, and record the results

## 4. Documentation

- [x] 4.1 Add an example and a changelog entry
- [x] 4.2 Cite the cGAN paper in the README and the user guide
